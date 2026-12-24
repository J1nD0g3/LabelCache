"""E35: hashing cost per block with C3 v2 reader keys: the request's own chain plus one alias chain per reader."""
import argparse
import json
import os
import statistics
import time

from pacache.client.runlog import Run


def main(cfg_path: str):
    import yaml
    cfg = yaml.safe_load(open(cfg_path))
    os.environ.setdefault("VLLM_DB_TOKEN", "bench-token")
    from pacache.client.hash_bench import bench
    import vllm
    run = Run(cfg["exp"], cfg)
    out = {"vllm_file": vllm.__file__}
    for n in cfg["tokens"]:
        out[f"unlabeled_{n}"] = bench(n, None, cfg["reps"])
        out[f"own_key_{n}"] = bench(n, [[0, "a" * 24]], cfg["reps"])
        for k in cfg["readers"]:
            out[f"readers{k}_{n}"] = bench(n, [[0, "a" * 24, [f"{j:024d}" for j in range(k)]]], cfg["reps"])
            # Aliases are hashed only for blocks a request computes (BlockPool.cache_full_blocks): k reader keys.
            from vllm.v1.core.kv_cache_utils import reader_block_hash
            th, keys, times = b"\x01" * 32, [f"{j:024d}" for j in range(k)], []
            for _ in range(cfg["reps"]):
                t0 = time.perf_counter()
                for _b in range(n // 16):
                    for q in keys:
                        reader_block_hash(th, q)
                times.append((time.perf_counter() - t0) / (n // 16))
            out[f"alias_hash_readers{k}_{n}"] = statistics.median(times) * 1e6
    print(json.dumps(out, indent=1))
    run.summary(out)
    run.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
