import argparse
import json
import statistics
import time
from types import SimpleNamespace

import vllm
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash


def fake_request(n_tokens: int, labels):
    extra = {"prefix_labels": labels}
    if labels:
        try:  # patched tree: sign as the authenticated route does, so the bench takes the accepted path
            from vllm.v1.core.kv_cache_utils import sign_prefix_labels
            extra["prefix_labels_mac"] = sign_prefix_labels(labels)
        except ImportError:
            pass
    sp = SimpleNamespace(extra_args=extra) if labels else None
    return SimpleNamespace(block_hashes=[], num_tokens=n_tokens, mm_features=[], lora_request=None,
                           cache_salt=None, prompt_embeds=None, sampling_params=sp,
                           all_token_ids=list(range(1000, 1000 + n_tokens)))


def bench(n_tokens: int, labels, reps: int) -> float:
    fn = get_hash_fn_by_name("sha256")
    init_none_hash(fn)
    hasher = get_request_block_hasher(16, fn)
    times = []
    for _ in range(reps):
        r = fake_request(n_tokens, labels)
        t0 = time.perf_counter()
        r.block_hashes.extend(hasher(r))
        times.append((time.perf_counter() - t0) / (n_tokens // 16))
    return statistics.median(times) * 1e6


if __name__ == "__main__":
    import os
    os.environ.setdefault("VLLM_DB_TOKEN", "bench-token")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    labels = [[0, "a" * 24], [300, "b" * 24], [900, "c" * 24]]
    out = {"vllm_file": vllm.__file__, "tokens": a.tokens,
           "us_per_block_unlabeled": bench(a.tokens, None, a.reps),
           "us_per_block_labeled": bench(a.tokens, labels, a.reps)}
    print(json.dumps(out))
