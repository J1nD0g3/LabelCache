import argparse
import asyncio
import json
import pathlib
import random
import statistics
import time
from collections import OrderedDict

from pacache.client.replay import request_args
from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate
from pacache.workload.make_trace import load_workload

# Import lazily loaded modules up front so a long run is not affected by later file moves.
import pacache.layout.layout  # noqa: E402,F401
import pacache.workload.hospital, pacache.workload.hr, pacache.workload.liu  # noqa: E402,E401,F401


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def group_queries(trace, reqs) -> list[tuple[str, list]]:
    """Rows of each query in trace order; one LLM(...) call per row, as a DuckDB UDF would issue them."""
    out = OrderedDict()
    for r, q in zip(trace, reqs):
        out.setdefault(r["query_id"], []).append((r, q))
    return list(out.items())


async def run_query(c, rows, policy, max_tokens, sem, log) -> float:
    t0 = time.perf_counter()

    async def one(r, q):
        async with sem:
            out = await c.complete(q.tokens, max_tokens=max_tokens, **request_args(policy, r, q))
        out.pop("text", None)
        log.append({"user": r["user"], "role": r["role"], "query_id": r["query_id"], "row_id": r["row_id"], **out})

    await asyncio.gather(*(one(r, q) for r, q in rows))
    return time.perf_counter() - t0


async def execute(c, queries, policy, mode, max_tokens, concurrency, rate, seed) -> tuple[dict, list]:
    """single: queries run one after another; multi: queries arrive as a Poisson process and overlap."""
    await c.reset_prefix_cache()
    log, jct = [], []
    t0 = time.perf_counter()
    if mode == "single":
        sem = asyncio.Semaphore(concurrency)
        for _, rows in queries:
            jct.append(await run_query(c, rows, policy, max_tokens, sem, log))
    else:
        rng = random.Random(seed)
        sem = asyncio.Semaphore(concurrency)

        async def arrive(delay, rows):
            await asyncio.sleep(delay)
            jct.append(await run_query(c, rows, policy, max_tokens, sem, log))

        t, tasks = 0.0, []
        for _, rows in queries:
            tasks.append(arrive(t, rows))
            t += rng.expovariate(rate)
        await asyncio.gather(*tasks)
    makespan = time.perf_counter() - t0
    prompt = sum(x["prompt_tokens"] for x in log)
    cached = sum(x["cached_tokens"] for x in log)
    return {"makespan_s": makespan, "queries": len(queries), "requests": len(log),
            "jct_mean_s": statistics.mean(jct), "jct_p50_s": pct(jct, 0.5), "jct_p95_s": pct(jct, 0.95),
            "rows_per_s": len(log) / makespan, "prompt_tokens": prompt, "cached_tokens": cached,
            "saved_frac": cached / prompt if prompt else 0.0,
            "ttft_p50_ms": pct([x["ttft_client_ms"] for x in log], 0.5),
            "ttft_p95_ms": pct([x["ttft_client_ms"] for x in log], 0.95)}, log


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"], timeout=1800.0)
    env = env_info(await c.metrics_text(), cfg["gpu"])
    env["server_tag"] = cfg.get("server_tag", "")
    env["server_extra_flags"] = cfg.get("server_extra", "")
    run.write_env(env)
    for i in range(cfg.get("warmup", 20)):
        await c.complete([128000] + list(range(3000 + i, 3200 + i)))
    results = []
    skeys = sorted({k for w in cfg["workloads"] for st in w.get("settings", [{}]) for k in st})
    gkey = lambda wn, st, rate, rep: (wn, tuple(st.get(k) for k in skeys), rate, rep)
    kept = {}
    if cfg.get("resume_from"):  # rows of complete (rate, repeat) groups of a stopped run are kept, not rerun
        groups = {}
        for r in json.loads((pathlib.Path(cfg["resume_from"]) / "summary.json").read_text())["results"]:
            groups.setdefault(gkey(r["workload"], r, r["rate"], r["rep"]), []).append(r)
        kept = {(g, r["policy"], r["layout"], r["activity"]): {**r, "from_run": pathlib.Path(cfg["resume_from"]).name}
                for g, rs in groups.items() if len(rs) == len(cfg["policies"]) for r in rs}
        print(f"resume: keeping {len(kept)} rows", flush=True)
    for w in cfg["workloads"]:
        wl = load_workload(w["name"], {})
        for setting in w.get("settings", [{}]):
            gen = {**cfg.get("base_gen", {}), **w.get("gen", {}), **setting}
            built = {}
            # A policy entry is [policy, layout] or [policy, layout, activity] (up labels: C3 v2 runs).
            pols = [(p[0], p[1], p[2] if len(p) > 2 else "open") for p in cfg["policies"]]
            for pol, layout, act in pols:
                if (layout, act) not in built:
                    trace = generate(wl, **{**gen, "layout": layout, "activity": act})
                    built[(layout, act)] = group_queries(trace, to_requests(trace))
            cells = [(rt, rp, pol, layout, act) for rt in cfg.get("rates", [cfg.get("rate", 1.0)])
                     for rp in range(cfg.get("repeats", 1)) for pol, layout, act in pols]
            if not cfg.get("interleave", False):  # older runs: one policy after another
                cells.sort(key=lambda c: [p for p, _, _ in pols].index(c[2]))
            for rate, rep, pol, layout, act in cells:
                prev = kept.get((gkey(w["name"], setting, rate if cfg["mode"] == "multi" else None, rep), pol, layout, act))
                if prev:
                    results.append(prev)
                    continue
                queries = built[(layout, act)]
                s, log = await execute(c, queries, pol, cfg["mode"], cfg.get("max_tokens", 16),
                                       cfg.get("concurrency", 64), rate, cfg.get("seed", 0) + rep)
                for x in log:
                    run.log({"workload": w["name"], "policy": pol, "layout": layout, "activity": act, "rep": rep, "rate": rate,
                             **setting, **x})
                row = {"workload": w["name"], **setting, "policy": pol, "layout": layout, "activity": act, "rep": rep,
                       "rate": rate if cfg["mode"] == "multi" else None,
                       "server_tag": cfg.get("server_tag", ""), "mode": cfg["mode"], **s}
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
