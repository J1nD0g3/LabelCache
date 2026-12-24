"""E36: time to insert a computed block's reader aliases (BlockHashToBlockMap.insert_alias) when the readers' keys are
absent, already hold another block (inserted as an own key), or already hold several; and, for comparison, vLLM's
plain insert, whose work differs between the first two."""
import argparse
import json
import statistics
import time


def main(cfg_path: str):
    import yaml
    from pacache.client.runlog import Run
    from vllm.v1.core.block_pool import BlockHashToBlockMap
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    cfg = yaml.safe_load(open(cfg_path))
    run = Run(cfg["exp"], cfg)
    n = cfg["aliases"]
    out = {}
    for method in ("insert_alias", "insert"):
        for state in ("absent", "one_block", "two_blocks"):
            times = []
            for _ in range(cfg["reps"]):
                m = BlockHashToBlockMap()
                for k in range(n):
                    if state != "absent":
                        m.insert(k, KVCacheBlock(block_id=100000 + k))
                    if state == "two_blocks":
                        m.insert(k, KVCacheBlock(block_id=200000 + k))
                blocks = [KVCacheBlock(block_id=k) for k in range(n)]
                f = getattr(m, method)
                t0 = time.perf_counter()
                for k in range(n):
                    f(k, blocks[k])
                times.append(time.perf_counter() - t0)
            out[f"{method}_{state}_us"] = statistics.median(times) * 1e6
    print(json.dumps(out, indent=1))
    run.summary(out)
    run.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
