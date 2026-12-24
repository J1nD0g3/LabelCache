# C3: label-keyed prefix cache for vLLM v0.33.0

`label_key.diff` adds a policy key to vLLM's block hash, so a request reuses a cached block only under a key it was
given. With reader keys (v2) a request looks up blocks under its own key (its role, from the database)
and a block it computes is also cached, as an alias of the same KV block, under the key of every other reader of
its prefix. A lookup by a role that is not a reader is an ordinary miss: it takes the same code path as a cold miss.
Requests in the v1 format (no reader list) behave exactly as before.

## API

`POST /v1/completions` accepts `prefix_labels: [[token_offset, key, [reader keys]], ...]` (v2) or
`[[token_offset, key], ...]` (v1). From each offset on, the request looks up and caches blocks under `key`; v2 also
caches each block it computes under every reader key that is listed in every entry from offset 0 to the block's last
token (so each reader's chain of keys exists for the whole prefix). The DB sends its own role's key and the other roles
of the prefix label (C1), or a per-user key and no readers where C1 keys the prompt to one user. Offsets must start
at 0 and increase. Keys are opaque: the DB derives them as `HMAC(secret, epoch, role)` (`src/pacache/policy/labels.py`,
`reader_id`); v1 used `HMAC(secret, epoch, sorted(reader set))`.

The field is accepted only when the `X-DB-Token` header equals the server's `VLLM_DB_TOKEN`; otherwise the server returns 403.
`vllm_xargs` cannot set labels: the key is dropped from it, and the hasher accepts only `[offset, key]` pairs and `[offset, key, [reader keys]]` triples.

## Hash

For a labeled request, the block hash chain runs over the unlabeled block hashes (tokens and the usual extra keys), and
each block's key is `SHA-256("prefix_label" || chain hash || key)` (`reader_block_hash`), where `key` is the request's
own key in effect at the block's last token; a label change inside a block therefore gives the block the later key.
The request looks up only these keys. `BlockPool.cache_full_blocks` inserts each block the request computed also under
`reader_block_hash(chain hash, reader)` for every reader in effect from offset 0 to the block's last token; vLLM 0.33
already keeps several hashes per block (`cached_block_hashes_by_block`) and removes all of them when the block is
evicted or the cache is reset. Aliases are hashed only for computed blocks, so a hit costs the same as with one key.
Aliases go in through `BlockHashToBlockMap.insert_alias`, which stores a one-entry dict for an absent key, so caching
a block costs about the same whether or not a reader already holds it (E36).

E08b ran the reader-key version before `insert_alias` (aliases through vLLM's `insert`), which differs only in that
insertion step; the P2 timing runs (E34) use the final insertion.
Requests without labels hash exactly as in stock vLLM. Unlike `cache_salt` (first block only), the key is part of
every block's hash.

## Label-scoped refresh

With reader aliases, one KV block serves several keys, so a hit by one role moves a block that a lower role also holds
to the back of vLLM's LRU free queue. Under up labels this leaks a higher role's ad-hoc choice through which of the
lower role's blocks survive (E38 in the simulator, E40 on vLLM). The patch therefore refreshes a block on a hit only if
every principal that holds a key to it is in the requesting prefix's label (its own key and reader keys in effect at
the block's last token). Otherwise the block keeps its place in the free queue while it is in use: `touch` holds it in
place instead of removing it, `popleft_n` skips blocks that are in use, and freeing it leaves it where it was. If a
later hit in the same use would refresh it, it moves to the back when freed. `VLLM_PREFIX_REFRESH=all` restores
refresh on every hit (the pre-fix behavior, used only to measure the channel).

## Copy-on-up-hit

Holding a block in place stops the refresh channel but not two others: a block in use cannot be evicted (pinning,
E42), and a hit allocates one block fewer than a miss (allocation, E38). The patch serves an
*up-hit*, a hit on a block that also carries a key outside the requester's prefix label (a lower role computed it),
from a private copy. `BlockPool.is_uphit` finds such blocks; the request reserves one new block per up-hit
(`get_num_blocks_to_allocate`), and `allocate_new_blocks` copies each through vLLM's copy-on-write path
(`_apply_cow`, applied by the worker before the forward pass), moves the requester's label keys from the source to
the copy (`move_reader_keys`), and caches the copy under them. The source keeps its place in the free queue and is
held only for the step that copies it. An up-hit therefore saves the prefill but allocates as a miss does.
`VLLM_PREFIX_UPHIT=hold` restores the earlier behavior (label-scoped refresh only), to measure the channels.

Holding the source for the copy step still leaks: the requester's own allocation, and any
other allocation in that step, skips the held source where a miss would evict it, so a flood that puts the source at
the head of the free queue learns whether the hit happened (E49). The source is therefore released *before* the
requester allocates (`free_blocks` at the top of `allocate_new_blocks`) and is not retained for the copy, so every
allocation evicts exactly what a miss would. A source that the requester's own allocation evicts is used in place:
its keys are already gone, so it is cached anew as the requester's block and no copy runs. Otherwise only the copy's
destination is retained. The worker runs the copies before the forward pass and zeroes a source that was reallocated
in the same step only after the copies have read it (both model runners, `gpu_model_runner.py` and
`gpu/model_runner.py`; vLLM zeroes new blocks only for Mamba layers or mixed-precision KV, so Llama-3 in bf16 never
zeroes); the copy kernel gathers every source before it writes any destination, so a source reused as another copy's
destination is read first. One difference remains: with chunked prefill an up-hit allocates the copies of all its
hit blocks with its first chunk, while a miss allocates block by block as its chunks run, so for a prompt prefilled
in several chunks the up-hit holds that memory earlier. Like the prefill an up-hit saves, this is a
difference in when work happens, which the paper leaves to compute contention. An up-hit source
does not count against free capacity at admission, and an up-hit on a partially hit last block takes the same path.
`VLLM_PREFIX_UPHIT=copy_pinned` restores that behavior. `tests/test_uphit_eviction.py` checks, on the block
manager alone, that after an up-hit the lower role finds exactly what it would after a miss (18 flood and allocation
cases), and that copy_pinned does not.

## Files

| File | Change |
| --- | --- |
| `entrypoints/openai/completion/protocol.py` | `prefix_labels` field, passed to `SamplingParams.extra_args` |
| `entrypoints/openai/completion/api_router.py` | `X-DB-Token` check (403) and offset validation (400) |
| `v1/core/kv_cache_utils.py` | per-block key, reader alias chains (v2); `popleft_n` skips in-use blocks |
| `v1/core/block_pool.py` | insert each computed block under its reader aliases (v2); label-scoped refresh; `is_uphit`, `move_reader_keys` |
| `v1/core/kv_cache_manager.py` | set the requesting request for `touch` and up-hit checks around `allocate_slots` |
| `v1/core/single_type_kv_cache_manager.py` | copy-on-up-hit: reserve, release the source, copy or reuse in place, re-key |
| `v1/worker/gpu_model_runner.py`, `v1/worker/gpu/model_runner.py` | zero a reallocated copy source only after the copies |

## Use

```bash
# from the root of this repository, with vllm==0.33.0 installed in .venv
CLONE=$HOME/vllm-labelcache
git clone --depth 1 --branch v0.33.0 https://github.com/vllm-project/vllm.git $CLONE
git -C $CLONE apply $PWD/patches/vllm/label_key.diff
cp -rn .venv/lib/python3*/site-packages/vllm/. $CLONE/vllm/   # reuse compiled kernels; no CUDA build
export VLLM_DB_TOKEN=<any string> LABEL_SECRET=<any string>   # the same for the server and its clients
VLLM_SRC=$CLONE bash scripts/serve.sh <gpu> <port>             # patched server; unset VLLM_SRC for stock
python -m pacache.client.c3_check --url http://localhost:<port>
```

The patched tree is put first on `PYTHONPATH`, so the installed wheel stays untouched and serves as the unpatched baseline.
