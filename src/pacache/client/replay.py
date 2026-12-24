import argparse
import asyncio
import json
import os
import statistics

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.sim.prefix_cache import simulate
from pacache.policy.labels import label_id, prefix_labels_for_ids, reader_entries
from pacache.sim.run_sim import load_or_make, to_requests

SIM_POLICY = {"ours": "label_key", "ours_alias": "label_alias"}


def request_args(policy: str, r: dict, q) -> dict:
    """vLLM request options that implement each cache policy."""
    if policy == "isolation":
        return {"cache_salt": r["user"]}
    if policy == "role_salt":
        return {"cache_salt": "role:" + r["role"]}
    if policy == "readerset_salt":
        whole = set.intersection(*(set(s["label"]) for s in r["spans"]))
        return {"cache_salt": label_id(sorted(whole))}
    if policy == "boundary_salt":
        labels = [[0, label_id(["public"])]]
        if q.instr_end < len(q.tokens):
            labels.append([q.instr_end, label_id(["user:" + r["user"]])])
        return {"extra": {"prefix_labels": labels}, "headers": {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}}
    if policy == "ours_alias":  # C3 v2: own principal's key, aliases for the other readers
        labels = reader_entries(q.span_ends, q.span_labels, r["role"], r["user"], len(q.tokens))
        return {"extra": {"prefix_labels": labels}, "headers": {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}}
    if policy == "ours":
        labels = prefix_labels_for_ids(len(q.tokens), q.span_ends, q.span_labels)
        return {"extra": {"prefix_labels": labels}, "headers": {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}}
    return {}


async def replay(c: VLLMClient, trace, reqs, policy: str, run: Run, rep: int = 0) -> tuple[list[int], list[float]]:
    await c.reset_prefix_cache()
    cached, ttft = [], []
    for r, q in zip(trace, reqs):
        out = await c.complete(q.tokens, **request_args(policy, r, q))
        out.pop("text", None)
        run.log({"policy": policy, "rep": rep, "user": r["user"], "role": r["role"], "query_id": r["query_id"],
                 "row_id": r["row_id"], **out})
        cached.append(out["cached_tokens"])
        ttft.append(out["ttft_client_ms"])
    return cached, ttft


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    env = env_info(await c.metrics_text(), cfg["gpu"])
    run.write_env(env)
    block = cfg.get("block", 16)
    # The simulator counts capacity in 16-token units; vLLM reports blocks of the server's block size.
    capacity = cfg.get("capacity_blocks") or env["num_gpu_blocks"] * block // 16
    results = []
    for w in cfg["workloads"]:
        trace = load_or_make(w)
        reqs = to_requests(trace)
        for pol in cfg["policies"]:
            sim_pol = cfg.get("sim_policy", {}).get(pol, SIM_POLICY.get(pol, pol))  # e.g. the server's refresh rule
            sim = simulate(reqs, sim_pol, capacity, keep_per_request=True, block=block)
            sim_per = [x["cached_tokens"] for x in sim["per_request"]]
            for rep in range(cfg.get("repeats", 1)):
                real, ttft = await replay(c, trace, reqs, pol, run, rep)
                total_real, total_sim = sum(real), sim["cached_tokens"]
                row = {"workload": w["name"], "layout": w["gen"].get("layout", "original"), "policy": pol,
                       "sim_policy": sim_pol,
                       "rep": rep, "requests": len(reqs), "prompt_tokens": sim["prompt_tokens"],
                       "capacity_blocks": capacity, "vllm_cached_tokens": total_real, "sim_cached_tokens": total_sim,
                       "vllm_saved_frac": total_real / sim["prompt_tokens"],
                       "rel_diff": (total_sim - total_real) / total_real if total_real else None,
                       "requests_mismatched": sum(a != b for a, b in zip(real, sim_per)),
                       "ttft_sum_s": sum(ttft) / 1e3, "ttft_median_ms": statistics.median(ttft)}
                row["within_3pct"] = row["rel_diff"] is not None and abs(row["rel_diff"]) <= 0.03
                results.append(row)
                print(json.dumps(row), flush=True)
                run.summary({"results": results})
    run.summary({"results": results, "all_within_3pct": all(r["within_3pct"] for r in results), "done": True})
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
