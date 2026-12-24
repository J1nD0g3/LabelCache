"""E40: the LRU refresh channel of reader keys on vLLM, before and after the label-scoped refresh (E38 on the engine).

A receptionist (the attacker) caches a target patient's prompt (template, name, age; readable by every role), other
receptionists cache 40 other patients, and a doctor runs an ad-hoc query over 20 patients it chose (up labels: the
doctor's prompts are labeled {Doctor}). The doctor's prompts hit the receptionists' name and age blocks through
reader aliases. The attacker then floods its own key until about `slack` of the newest blocks survive and probes the
target again: under refresh-on-every-hit, the target survives only if the doctor chose it. Policies: ours (reader
keys) on a server with VLLM_PREFIX_REFRESH=all (refresh on every hit) or the default (label-scoped refresh), per-role
keys (cache_salt), and no defense. A hit is read from cached_tokens (the key-level outcome) and from time."""
import argparse
import asyncio
import os
import random
import statistics

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.policy.labels import reader_entries

B = 16
ALL = ("Doctor", "Nurse", "Receptionist")


def _ids(base, n):
    return [base + i for i in range(n)]


def prompt(tmpl, pid, role, chosen_dx=None):
    """Token ids and span ends; a doctor's prompt adds a diagnosis block after the name and age."""
    name, age = _ids(10_000 + pid * 32, B), _ids(20_000 + pid * 32 + B, B)
    toks = tmpl + name + age
    ends = [len(tmpl), len(tmpl) + B, len(toks)]
    if chosen_dx is not None:
        toks = toks + _ids(60_000 + chosen_dx * B, B)
        ends.append(len(toks))
    toks = toks + [7]
    ends[-1] = len(toks)
    return toks, ends


def request_args(policy, role, user, toks, ends, labels):
    if policy == "no_defense":
        return {}
    if policy == "role_salt":
        return {"cache_salt": "role:" + role}
    h = {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}
    return {"extra": {"prefix_labels": reader_entries(ends, labels, role, user, len(toks))}, "headers": h}


async def send(c, policy, role, user, toks, ends, label):
    return await c.complete(toks, **request_args(policy, role, user, toks, ends, [label] * len(ends)))


async def trial(c, policy, seed, slack, cap, n_patients=200, n_others=40, n_chosen=20):
    rng = random.Random(seed)
    tmpl = _ids(1_000, 2 * B)
    target = rng.randrange(n_patients)
    chosen = sorted(rng.sample(range(n_patients), n_chosen))
    others = rng.sample([p for p in range(n_patients) if p != target], n_others)
    await c.reset_prefix_cache()
    t, e = prompt(tmpl, target, "Receptionist")
    await send(c, policy, "Receptionist", "att", t, e, ALL)
    for p in others:  # other receptionists
        t, e = prompt(tmpl, p, "Receptionist")
        await send(c, policy, "Receptionist", "rec2", t, e, ALL)
    for p in chosen:  # the doctor's ad-hoc query over the patients it chose: up labels
        t, e = prompt(tmpl, p, "Doctor", chosen_dx=p)
        await send(c, policy, "Doctor", "doc", t, e, ("Doctor",))
    for k in range(max(0, (cap - slack) // 8)):  # flood the attacker's own key with 8-block prompts
        toks = [rng.randrange(80_000, 120_000) for _ in range(8 * B + 1)]
        await send(c, policy, "Receptionist", "att", toks, [len(toks)], ("Receptionist",))
    t, e = prompt(tmpl, target, "Receptionist")
    r = await send(c, policy, "Receptionist", "att", t, e, ALL)
    return target in chosen, r["cached_tokens"] >= len(tmpl) + 2 * B, r["ttft_client_ms"], r["cached_tokens"]


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    env = env_info(await c.metrics_text(), cfg["gpu"])
    run.write_env(env)
    cap = env.get("num_gpu_blocks") or cfg["capacity_blocks"]
    results = []
    for policy in cfg["policies"]:
        for slack in cfg["slacks"]:
            rows = []
            for s in range(cfg["trials"]):
                pos, hit, ms, cached = await trial(c, policy, 1_000 * slack + s, slack, cap)
                rows.append((pos, hit, ms))
                run.log({"policy": policy, "server_refresh": cfg["server_refresh"], "slack": slack, "trial": s,
                         "chosen": pos, "hit": hit, "cached_tokens": cached, "ttft_client_ms": ms})
            npos, nneg = sum(p for p, _, _ in rows), sum(not p for p, _, _ in rows)
            # Timing: call a hit if the probe is faster than the midpoint of the hit and miss medians.
            hit_ms = [m for _, h, m in rows if h] or [0.0]
            miss_ms = [m for _, h, m in rows if not h] or [0.0]
            thr = (statistics.median(hit_ms) + statistics.median(miss_ms)) / 2
            row = {"policy": policy, "server_refresh": cfg["server_refresh"], "slack": slack, "capacity_blocks": cap,
                   "n_pos": npos, "n_neg": nneg,
                   "tpr": sum(p and h for p, h, _ in rows) / max(npos, 1),
                   "fpr": sum((not p) and h for p, h, _ in rows) / max(nneg, 1),
                   "tpr_time": sum(p and m < thr for p, _, m in rows) / max(npos, 1),
                   "fpr_time": sum((not p) and m < thr for p, _, m in rows) / max(nneg, 1)}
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
