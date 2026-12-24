"""E42: the in-use pinning channel of reader keys on vLLM.

A receptionist (the attacker) caches a target patient's prompt (template, name, age; readable by every role). A doctor
runs an ad-hoc query over 20 patients it chose (up labels) and generates long answers, so its requests hold their
blocks for seconds. While they run, the attacker floods its own key past the target's place in the free queue, waits
for the doctor to finish, and probes the target. A block in use cannot be evicted, so under reader keys the target
survives exactly when the doctor's prompt hit it, whatever the refresh rule. Policies as in E40, on the final patch."""
import argparse
import asyncio
import random
import statistics

from pacache.attack.refresh_vllm import ALL, B, prompt, request_args
from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient


async def send(c, policy, role, user, toks, ends, label, max_tokens=1):
    a = request_args(policy, role, user, toks, ends, [label] * len(ends))
    a["extra"] = {**a.get("extra", {}), "ignore_eos": True}
    return await c.complete(toks, max_tokens=max_tokens, **a)


async def trial(c, policy, seed, slack, cap, decode, batch=16, n_patients=200, n_chosen=20):
    rng = random.Random(seed)
    tmpl = list(range(1_000, 1_000 + 2 * B))
    target = rng.randrange(n_patients)
    chosen = sorted(rng.sample(range(n_patients), n_chosen))
    await c.reset_prefix_cache()
    t, e = prompt(tmpl, target, "Receptionist")
    await send(c, policy, "Receptionist", "att", t, e, ALL)
    doctor = [asyncio.create_task(send(c, policy, "Doctor", "doc", *prompt(tmpl, p, "Doctor", chosen_dx=p),
                                       ("Doctor",), max_tokens=decode)) for p in chosen]
    await asyncio.sleep(0.5)  # the doctor's prompts are prefilled and decoding
    flood = [[rng.randrange(80_000, 120_000) for _ in range(8 * B + 1)] for _ in range(max(0, (cap - slack) // 8))]
    for k in range(0, len(flood), batch):
        await asyncio.gather(*(send(c, policy, "Receptionist", "att", f, [len(f)], ("Receptionist",))
                               for f in flood[k:k + batch]))
    overlap = not all(d.done() for d in doctor)  # the flood ended while the doctor was still running
    await asyncio.gather(*doctor)
    t, e = prompt(tmpl, target, "Receptionist")
    r = await send(c, policy, "Receptionist", "att", t, e, ALL)
    return target in chosen, r["cached_tokens"] >= len(tmpl) + 2 * B, r["ttft_client_ms"], r["cached_tokens"], overlap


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
                pos, hit, ms, cached, overlap = await trial(c, policy, 1_000 * slack + s, slack, cap, cfg["decode_tokens"])
                rows.append((pos, hit, ms, overlap))
                run.log({"policy": policy, "server_refresh": cfg["server_refresh"], "slack": slack, "trial": s,
                         "chosen": pos, "hit": hit, "cached_tokens": cached, "ttft_client_ms": ms, "overlap": overlap})
            npos, nneg = sum(p for p, *_ in rows), sum(not p for p, *_ in rows)
            hit_ms = [m for _, h, m, _ in rows if h] or [0.0]
            miss_ms = [m for _, h, m, _ in rows if not h] or [0.0]
            thr = (statistics.median(hit_ms) + statistics.median(miss_ms)) / 2
            row = {"policy": policy, "server_refresh": cfg["server_refresh"], "slack": slack, "capacity_blocks": cap,
                   "n_pos": npos, "n_neg": nneg, "overlap_frac": sum(o for *_, o in rows) / len(rows),
                   "tpr": sum(p and h for p, h, _, _ in rows) / max(npos, 1),
                   "fpr": sum((not p) and h for p, h, _, _ in rows) / max(nneg, 1),
                   "tpr_time": sum(p and m < thr for p, _, m, _ in rows) / max(npos, 1),
                   "fpr_time": sum((not p) and m < thr for p, _, m, _ in rows) / max(nneg, 1)}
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
