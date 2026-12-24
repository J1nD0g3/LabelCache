"""C3 copy-on-up-hit: a higher role's hit on a lower role's blocks must leave the cache as a miss
would, for the lower role's later lookups. Run from the vLLM tree: pytest --noconftest <this file>."""
import pytest

from tests.v1.core.test_prefix_caching import make_kv_cache_config, make_kv_cache_manager
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash, sign_prefix_labels
from vllm.v1.request import Request

B = 16


def req(rid, tokens, own, readers):
    labels = [[0, own, list(readers)]]
    sp = SamplingParams(max_tokens=1, extra_args={"prefix_labels": labels, "prefix_labels_mac": sign_prefix_labels(labels)})
    sp.update_from_generation_config({}, eos_token_id=100)
    return Request(request_id=rid, prompt_token_ids=tokens, mm_features=None, sampling_params=sp, pooling_params=None,
                   block_hasher=get_request_block_hasher(B, sha256))


def run(m, r):
    blocks, n, _ = m.get_computed_blocks(r)
    out = m.allocate_slots(r, len(r.prompt_token_ids) - n, n, blocks)
    assert out is not None
    return n


def toks(seed, n_blocks):
    return [1000 * seed + i for i in range(n_blocks * B)] + [7]


def scenario(mode, monkeypatch, victim_hits, num_blocks=12, flood=6, victim_blocks=4, after=0):
    """L computes P; a flood makes P's blocks the LRU head; H (up label) asks for P (an up-hit) or for Q (a miss);
    `after` more blocks are then allocated by another request; L probes P. Returns what L can still hit."""
    monkeypatch.setenv("VLLM_DB_TOKEN", "t")
    monkeypatch.setenv("VLLM_PREFIX_UPHIT", mode)
    init_none_hash(sha256)
    m = make_kv_cache_manager(make_kv_cache_config(B, num_blocks), max_model_len=8192, enable_caching=True,
                              hash_block_size=B)
    p = toks(1, 4)
    a = req("L", p, "L", ["H"])
    run(m, a)
    m.free(a)
    f = req("F", toks(2, flood - 1), "F", [])
    run(m, f)
    m.free(f)
    v = req("H", p[:victim_blocks * B] + [9] if victim_hits else toks(3, victim_blocks), "H", [])
    hit = run(m, v)
    assert (hit > 0) == victim_hits
    if after:
        x = req("X", toks(4, after - 1), "X", [])
        run(m, x)
    m.take_kv_cache_block_copies()
    probe = req("L2", p, "L", ["H"])
    return m.get_computed_blocks(probe)[1], m.block_pool.get_num_free_blocks()


@pytest.mark.parametrize("victim_blocks", [1, 2, 4])
@pytest.mark.parametrize("after", [0, 1, 3])
@pytest.mark.parametrize("flood", [4, 6])
def test_uphit_evicts_as_miss(monkeypatch, victim_blocks, after, flood):
    hit = scenario("copy", monkeypatch, True, flood=flood, victim_blocks=victim_blocks, after=after)
    miss = scenario("copy", monkeypatch, False, flood=flood, victim_blocks=victim_blocks, after=after)
    assert hit == miss


def test_pinned_source_leaks(monkeypatch):
    # copy_pinned: the source is held through the requester's allocation, so it survives where a miss evicts it.
    hit = scenario("copy_pinned", monkeypatch, True)
    miss = scenario("copy_pinned", monkeypatch, False)
    assert hit[0] > miss[0]


def test_copy_without_pressure(monkeypatch):
    monkeypatch.setenv("VLLM_DB_TOKEN", "t")
    monkeypatch.setenv("VLLM_PREFIX_UPHIT", "copy")
    init_none_hash(sha256)
    m = make_kv_cache_manager(make_kv_cache_config(B, 40), max_model_len=8192, enable_caching=True, hash_block_size=B)
    p = toks(1, 4)
    a = req("L", p, "L", ["H"])
    run(m, a)
    src = [b.block_id for b in m.coordinator.single_type_managers[0].req_to_blocks["L"][:4]]
    m.free(a)
    v = req("H", p, "H", [])
    assert run(m, v) == 4 * B
    dst = [b.block_id for b in m.coordinator.single_type_managers[0].req_to_blocks["H"][:4]]
    copies, retained = m.take_kv_cache_block_copies()
    assert [(c.src_block_id, c.dst_block_id) for c in copies] == list(zip(src, dst))
    assert {b.block_id for b in retained} == set(dst)  # sources are not retained
    assert all(m.block_pool.blocks[i].ref_cnt == 0 for i in src)
    assert m.get_computed_blocks(req("L2", p, "L", ["H"]))[1] == 4 * B  # L still hits its blocks
