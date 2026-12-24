"""E18: the capacity channel on vLLM. The attacker fills a small KV cache with its own 4-block prompts, a doctor's
query computes n new prompts under a label the attacker cannot produce, and the attacker re-sends its prompts newest
first (prompts of `blocks` blocks each). Label keys stop every hit on the doctor's blocks, but each of the doctor's new blocks evicts one of the
attacker's, so the attacker's misses (seen as cached_tokens and as time) count what the doctor computed."""
import argparse
import asyncio
import os
import statistics

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.policy.labels import label_id
from pacache.workload.tokens import BLOCK, prompt_ids


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    metrics = await c.metrics_text()
    env = env_info(metrics, cfg["gpu"])
    run.write_env(env)
    cap = env.get("num_gpu_blocks") or cfg["capacity_blocks"]
    h = {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}
    att_lab, doc_lab = [[0, label_id(["user:attacker"])]], [[0, label_id(["Doctor"])]]
    nb = cfg["blocks"]
    per = nb * BLOCK + 1  # nb cacheable blocks per prompt
    n_att = cap // nb
    # Threshold between a hit and a miss of one prompt, from a calibration prompt sent twice.
    await c.reset_prefix_cache()
    miss_t, hit_t = [], []
    for k in range(10):
        ids = prompt_ids(per, 990_000 + k)
        miss_t.append((await c.complete(ids, extra={"prefix_labels": att_lab}, headers=h))["ttft_client_ms"])
        hit_t.append((await c.complete(ids, extra={"prefix_labels": att_lab}, headers=h))["ttft_client_ms"])
    thr = (statistics.median(miss_t) + statistics.median(hit_t)) / 2
    results = []
    for trial in range(cfg["trials"]):
        for n in cfg["victim_prompts"]:
            await c.reset_prefix_cache()
            seed = 10_000_000 * (trial + 1) + 100_000 * n
            att = [prompt_ids(per, seed + i) for i in range(n_att)]
            for ids in att:
                await c.complete(ids, extra={"prefix_labels": att_lab}, headers=h)
            for j in range(n):  # the doctor's query: n prompts the attacker cannot produce
                await c.complete(prompt_ids(per, seed + 50_000 + j), extra={"prefix_labels": doc_lab}, headers=h)
            missed, times = 0, []
            for ids in reversed(att):  # newest first, so a miss refills over older blocks, not the next probe's
                r = await c.complete(ids, extra={"prefix_labels": att_lab}, headers=h)
                missed += r["cached_tokens"] < nb * BLOCK
                times.append(r["ttft_client_ms"])
            row = {"trial": trial, "victim_prompts": n, "victim_blocks": nb * n, "threshold_ms": thr, "attacker_prompts": n_att,
                   "capacity_blocks": cap, "missed_by_cache": missed, "missed_by_time": sum(t > thr for t in times),
                   "probe_ttft_median_ms": statistics.median(times)}
            results.append(row)
            print(row, flush=True)
            run.summary({"results": results})
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
