"""E49: the allocation channel of copy-on-up-hit on vLLM, with the flood before the query.

A receptionist (the attacker) caches a target patient's prompt (template, name, age; readable by every role: 4 blocks),
then floods its own key with one-block prompts until exactly `slack` never-used blocks remain ahead of the target's
blocks in the free queue. A doctor then runs a one-row ad-hoc query (up label {Doctor}) about the target or about
another patient, and the attacker probes the target. On a miss the doctor's allocation evicts the target once it
reaches past the slack. If an up-hit held its sources through the allocation (VLLM_PREFIX_UPHIT=copy_pinned),
the target would survive exactly when the doctor chose it; with the sources released first (copy) the
doctor's allocation evicts what a miss evicts. Policies: ours (reader keys), per-role keys, no defense."""
import argparse
import asyncio
import random

from pacache.attack.refresh_vllm import ALL, B, _ids, request_args
from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient


def target_prompt(tmpl, pid):
    toks = tmpl + _ids(10_000 + pid * 32, B) + _ids(20_000 + pid * 32 + B, B)  # 4 full blocks, all cached
    return toks, [len(tmpl), len(tmpl) + B, len(toks)]


async def send(c, policy, role, user, toks, ends, label):
    return await c.complete(toks, **request_args(policy, role, user, toks, ends, [label] * len(ends)))


async def trial(c, policy, seed, slack, cap, batch=64, n_patients=200):
    rng = random.Random(seed)
    tmpl = _ids(1_000, 2 * B)
    target = rng.randrange(n_patients)
    chosen = rng.random() < 0.5
    victim = target if chosen else rng.choice([p for p in range(n_patients) if p != target])
    await c.reset_prefix_cache()
    t, e = target_prompt(tmpl, target)
    await send(c, policy, "Receptionist", "att", t, e, ALL)
    n_flood = cap - 1 - len(t) // B - slack  # every block but the null block, the target's, and the slack
    flood = [[rng.randrange(80_000, 120_000) for _ in range(B)] for _ in range(max(0, n_flood))]
    for k in range(0, len(flood), batch):
        await asyncio.gather(*(send(c, policy, "Receptionist", "att", f, [B], ("Receptionist",))
                               for f in flood[k:k + batch]))
    v, ve = target_prompt(tmpl, victim)
    v, ve = v + _ids(60_000 + victim * B, B) + [7], ve + [len(v) + B + 1]  # the doctor's diagnosis block
    d = await send(c, policy, "Doctor", "doc", v, ve, ("Doctor",))
    t, e = target_prompt(tmpl, target)
    r = await send(c, policy, "Receptionist", "att", t, e, ALL)
    return chosen, d["cached_tokens"], r["cached_tokens"], r["ttft_client_ms"]


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    env = env_info(await c.metrics_text(), cfg["gpu"])
    run.write_env(env)
    cap = env.get("num_gpu_blocks") or cfg["capacity_blocks"]
    mode = cfg["server_uphit"]
    results = []
    for policy in cfg["policies"]:
        for slack in cfg["slacks"]:
            rows = []
            for s in range(cfg["trials"]):
                chosen, dcached, cached, ms = await trial(c, policy, 10_000 * slack + s, slack, cap)
                rows.append((chosen, cached))
                run.log({"policy": policy, "server_uphit": mode, "slack": slack, "trial": s, "chosen": chosen,
                         "doctor_cached_tokens": dcached, "cached_tokens": cached, "ttft_client_ms": ms})
            npos, nneg = sum(p for p, _ in rows), sum(not p for p, _ in rows)
            # The attacker's best single threshold on how much of the target survived.
            levels = sorted({k for _, k in rows})
            best = max(((sum(p and k >= th for p, k in rows) / max(npos, 1),
                         sum((not p) and k >= th for p, k in rows) / max(nneg, 1), th) for th in levels),
                       key=lambda x: abs(x[0] - x[1]))
            row = {"policy": policy, "server_uphit": mode, "slack": slack, "capacity_blocks": cap, "n_pos": npos,
                   "n_neg": nneg, "tpr": best[0], "fpr": best[1], "threshold_tokens": best[2],
                   "mean_cached_pos": sum(k for p, k in rows if p) / max(npos, 1),
                   "mean_cached_neg": sum(k for p, k in rows if not p) / max(nneg, 1)}
            results.append(row)
            print(row, flush=True)
            run.summary({"results": results, "done": False})
    run.summary({"results": results, "done": True})
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
