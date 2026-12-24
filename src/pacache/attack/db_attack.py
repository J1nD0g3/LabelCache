"""E28: the timing attack through the database path. The attacker is a database user: it writes
SQL, the database rewrites and labels it with C1 (DuckDB), builds the prompts, and sends them to vLLM; the attacker
times its query from submission to the first output token, as a client of a streaming database would. The victim's
query takes the same path. Cases from sql_attack: a receptionist guesses a doctor's diagnosis with a literal
('guess' AS diagnosis), and an employee probes whether a name is in HR's exit-interview batch.

Per guess the attacker sends three queries: one with a random value (warms its own prefix up to the secret), a
control with another random value, and the probe; it calls a hit if the control is slower than the probe by more
than half of its calibrated miss-hit gap (measured the same way on its own queries)."""
import argparse
import asyncio
import json
import random
import re
import statistics
import time

from pacache.attack.run_attack import background
from pacache.attack.sql_attack import cases, strict_mode
from pacache.client.replay import request_args
from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.sim.run_sim import to_requests


async def query(c, policy, db, sql, role, user):
    """Run one LLM query end to end; returns the time to its first token and the C1 time, in ms."""
    t0 = time.perf_counter()
    with strict_mode("label_alias_up" if policy == "ours_up" else None, [db]):  # ours_up: C1 up labels
        recs = db.llm_requests(sql, role, user)
    reqs = to_requests(recs)
    prep = 1000 * (time.perf_counter() - t0)
    send = "ours_alias" if policy == "ours_up" else policy  # and C3 reader keys
    outs = await asyncio.gather(*(c.complete(q.tokens, **request_args(send, r, q)) for r, q in zip(recs, reqs)))
    first = min(o["ttft_client_ms"] for o in outs)
    return {"total_ms": prep + first, "c1_ms": prep, "ttft_ms": first, "cached": sum(o["cached_tokens"] for o in outs),
            "prompt_tokens": sum(o["prompt_tokens"] for o in outs)}


def nonsense(rng):
    """A random value the victim never sent (two pseudo-words), so the control's tail is a miss."""
    word = lambda: "".join(rng.choice("bcdfghklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(2, 4)))
    return f"{word().capitalize()} {word()}"


def variants(name, sql, rng):
    """The same probe with a random value in place of the guess (diagnosis) or the name (layoff)."""
    v = nonsense(rng)
    if name == "diagnosis":
        return re.sub(r"'(?:[^']|'')*' AS diagnosis", f"'{v}' AS diagnosis", sql)
    return sql.replace("LLM('Draft an exit-interview invitation.', name,",
                       f"LLM('Draft an exit-interview invitation.', '{v}' AS name,")


async def run_case(c, cfg, policy, name, victim, probes, run):
    rng = random.Random(cfg["seed"])
    await c.reset_prefix_cache()
    vdb, vsql, vrole, vuser = victim
    await query(c, policy, vdb, vsql, vrole, vuser)
    # Calibration on the attacker's own queries: a random value (miss after the secret), then the same (hit).
    miss, hit = [], []
    for i in range(cfg["calib_pairs"]):
        pdb, psql, prole, puser, _ = probes[i % len(probes)]
        warm = variants(name, psql, rng)
        await query(c, policy, pdb, warm, prole, puser)
        s = variants(name, psql, rng)
        miss.append((await query(c, policy, pdb, s, prole, puser))["total_ms"])
        hit.append((await query(c, policy, pdb, s, prole, puser))["total_ms"])
    gap = statistics.median(miss) - statistics.median(hit)
    rows = []
    for k, (pdb, psql, prole, puser, truth) in enumerate(probes):
        await query(c, policy, pdb, variants(name, psql, rng), prole, puser)
        ctl = await query(c, policy, pdb, variants(name, psql, rng), prole, puser)
        prb = await query(c, policy, pdb, psql, prole, puser)
        row = {"case": name, "policy": policy, "probe": k, "truth": truth, "sql": psql,
               "control_ms": ctl["total_ms"], "probe_ms": prb["total_ms"], "c1_ms": prb["c1_ms"],
               "probe_ttft_ms": prb["ttft_ms"], "control_ttft_ms": ctl["ttft_ms"], "probe_cached": prb["cached"],
               "control_cached": ctl["cached"], "hit": ctl["total_ms"] - prb["total_ms"] > gap / 2}
        run.log(row)
        rows.append(row)
    pos, neg = [r for r in rows if r["truth"]], [r for r in rows if not r["truth"]]
    out = {"case": name, "policy": policy, "n_pos": len(pos), "n_neg": len(neg),
           "tpr": sum(r["hit"] for r in pos) / len(pos), "fpr": sum(r["hit"] for r in neg) / len(neg),
           "calib_miss_ms": statistics.median(miss), "calib_hit_ms": statistics.median(hit), "gap_ms": gap,
           "c1_ms_median": statistics.median(r["c1_ms"] for r in rows),
           "c1_ms_iqr": float(statistics.quantiles([r["c1_ms"] for r in rows], n=4)[2]
                              - statistics.quantiles([r["c1_ms"] for r in rows], n=4)[0]),
           "served_frac": sum(r["probe_cached"] > r["control_cached"] for r in pos) / len(pos)}
    if name == "diagnosis":  # the right candidate is the most negative probe - control among a target's guesses
        per = cfg["candidates"]
        top = [max(rows[i:i + per], key=lambda r: r["control_ms"] - r["probe_ms"])["truth"]
               for i in range(0, len(rows), per)]
        out["top1"] = sum(top) / len(top)
    return out


async def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    for i in range(cfg.get("warmup", 20)):
        await c.complete([128000] + list(range(3000 + i, 3200 + i)))
    all_cases = {n: (v, p) for n, v, p, _ in cases(cfg, random.Random(cfg["seed"])) if n in cfg["cases"]}
    results = []
    stop = asyncio.Event()  # other users' traffic (random 1k-token prompts under their own salt), if configured
    bg = asyncio.create_task(background(VLLMClient(cfg["url"]), cfg.get("bg_qps", 0), stop, cfg["seed"]))
    for rep in range(cfg.get("repeats", 1)):
        for name, (victim, probes) in all_cases.items():
            for policy in cfg["policies"]:  # interleaved, so drift hits both alike
                r = {"rep": rep, **await run_case(c, cfg, policy, name, victim, probes, run)}
                results.append(r)
                print(json.dumps(r), flush=True)
                run.summary({"results": results})
    stop.set()
    await bg
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
