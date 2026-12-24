"""E25: end-to-end LLM-in-SQL with the database in the loop. Queries arrive as a Poisson process; on arrival the
database runs C1 on the query's SQL (DuckDB, one connection, so labeling queues like a real database), then sends
one prompt per row with the template's own output length. Every policy pays the same C1 cost; only the cache key
differs."""
import argparse
import asyncio
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from pacache.client.llmsql import pct
from pacache.client.replay import request_args
from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.policy.workloads import c1_label, c1_queries
from pacache.sim.run_sim import to_requests


async def run_setting(c, cfg, w, setting, policy, rate, rep, run):
    gen = {**cfg["base_gen"], **w.get("gen", {}), **setting, "layout": "label_nopad"}
    if policy == "ours_up":  # C3 reader keys with C1's up labels (the default)
        gen["activity"] = "up"
    db, wl, table, queries, _ = c1_queries(w["name"], gen)
    send_policy = {"ours_up": "ours_alias"}.get(policy, policy)
    max_tok = cfg["max_tokens"]
    await c.reset_prefix_cache()
    pool = ThreadPoolExecutor(max_workers=1)  # one database connection
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(cfg["concurrency"])
    rng = random.Random(cfg.get("seed", 0) + rep)
    jct, c1_ms, log = [], [], []

    async def one_query(delay, q):
        await asyncio.sleep(delay)
        t0 = time.perf_counter()
        recs = await loop.run_in_executor(pool, c1_label, db, wl, table, *q)
        c1_ms.append(1000 * (time.perf_counter() - t0))

        async def one(r, rq):
            async with sem:
                out = await c.complete(rq.tokens, max_tokens=max_tok.get(r["template"], max_tok["default"]),
                                       **request_args(send_policy, r, rq))
            out.pop("text", None)
            log.append({"query_id": r["query_id"], "template": r["template"], **out})

        await asyncio.gather(*(one(r, rq) for r, rq in zip(recs, to_requests(recs))))
        jct.append(time.perf_counter() - t0)

    t, tasks = 0.0, []
    for q in queries:
        tasks.append(one_query(t, q))
        t += rng.expovariate(rate)
    start = time.perf_counter()
    await asyncio.gather(*tasks)
    makespan = time.perf_counter() - start
    pool.shutdown()
    prompt = sum(x["prompt_tokens"] for x in log)
    cached = sum(x["cached_tokens"] for x in log)
    row = {"workload": w["name"], **setting, "server_tag": cfg.get("server_tag", "patched"), "policy": policy, "rate": rate, "rep": rep, "queries": len(queries),
           "requests": len(log), "makespan_s": makespan, "jct_mean_s": statistics.mean(jct),
           "jct_p50_s": pct(jct, 0.5), "jct_p95_s": pct(jct, 0.95), "c1_ms_mean": statistics.mean(c1_ms),
           "c1_ms_p95": pct(c1_ms, 0.95), "saved_frac": cached / prompt if prompt else 0.0,
           "prompt_tokens": prompt, "completion_tokens": sum(x.get("completion_tokens", 0) for x in log)}
    for x in log:
        run.log({"workload": w["name"], "policy": policy, "rate": rate, "rep": rep, **setting, **x})
    return row


async def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"], timeout=3600.0)
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    for i in range(cfg.get("warmup", 20)):
        await c.complete([128000] + list(range(3000 + i, 3200 + i)))
    results = []
    for w in cfg["workloads"]:
        for setting in w.get("settings", [{}]):
            for rate in cfg["rates"]:
                for rep in range(cfg["repeats"]):
                    for policy in cfg["policies"]:  # policies interleaved, so drift hits all alike
                        row = await run_setting(c, cfg, w, setting, policy, rate, rep, run)
                        results.append(row)
                        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
                              flush=True)
                        run.summary({"results": results})
    run.summary({"results": results, "done": True})
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
