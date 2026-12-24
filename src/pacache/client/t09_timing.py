import argparse
import asyncio
import json
import os
import random

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.workload.tokens import prompt_ids


async def main(cfg_path: str):
    """Denied lookup (same tokens cached under another label) vs ordinary miss vs allowed hit."""
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    h = {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}
    labeled = cfg.get("labeled", True)
    salt = cfg.get("salt", False)
    k = cfg.get("readers", 0)  # C3 v2: each label also caches its blocks under k reader keys of its own

    def entry(off, label):
        return [off, label, [f"{label}-r{j}" for j in range(k)]] if k else [off, label]

    async def send(p, label, split=None, cl=None):
        cl = cl or c
        if salt:
            return await cl.complete(p, cache_salt=f"user-{label}")
        if not labeled:
            return await cl.complete(p)
        # split: an allowed shared prefix under label S, then the measured label from the split on
        lab = [entry(0, label)] if split is None else [entry(0, "S"), entry(split, label)]
        return await cl.complete(p, extra={"prefix_labels": lab}, headers=h)

    for i in range(cfg["warmup"]):
        await send(prompt_ids(512, 700_000 + i), "W")
    stop, bg_task = asyncio.Event(), None
    if cfg.get("bg_qps"):
        # Other users' traffic (unique 1k-token prompts) while we measure; prompts are unique, so no reset needed.
        from pacache.attack.run_attack import background
        bg = VLLMClient(cfg["url"])
        bg_task = asyncio.create_task(background(bg, cfg["bg_qps"], stop, cfg["seed"]))
    rng = random.Random(cfg["seed"])
    kinds = ("cold", "denied", "allowed") if labeled or salt else ("cold", "allowed")
    if k:
        kinds += ("alias",)  # reused through a reader alias: the request's key is one of A's readers
        # A miss whose block one of the requester's readers already holds (its alias insert merges)
        kinds += ("held",)
    kinds = tuple(cfg.get("kinds", kinds))
    # With fresh_client, the first request of a trial goes through its own connection and the measured
    # request sends a fresh copy of the token list, so no arm reuses client state from the request before it.
    # client_modes interleaves shared and fresh connections in one run, at the same n per arm.
    modes = cfg.get("client_modes", ["fresh" if cfg.get("fresh_client") else "shared"])
    trials = [(L, kind, m) for L in cfg["lengths"] for kind in kinds for m in modes for _ in range(cfg["reps"])]
    # The shape of a real probe, a hit on an allowed prefix and then a denied block, against the
    # same allowed prefix followed by a block never computed.
    trials += [(L, kind, modes[0]) for L in cfg.get("tail_lengths", []) for kind in ("cold_tail", "denied_tail")
               for _ in range(cfg["reps"])]
    rng.shuffle(trials)
    fresh_c = VLLMClient(cfg["url"]) if "fresh" in modes else c
    for i, (L, kind, mode) in enumerate(trials):
        first_c = fresh_c if mode == "fresh" else c
        p = prompt_ids(L, 5_000_000 + 100_000 * cfg["seed"] + i)
        if not cfg.get("bg_qps"):
            await c.reset_prefix_cache()
        if kind.endswith("_tail"):
            split = L // 2 // 16 * 16
            first = p if kind == "denied_tail" else p[:split] + prompt_ids(L, 9_000_000 + 100_000 * cfg["seed"] + i)[split:]
            await send(first, "A", split)
            json.dumps({"prompt": p})
            r = await send(p, "B", split)
            r.pop("text", None)
            run.log({"L": L, "kind": kind, **r})
            continue
        # Every kind runs one same-length prefill first, so only the cached content differs.
        # cold_same sends p and clears the cache before timing p (same tokens just seen, nothing
        # cached); cold_reset is cold with the same extra clear, the control for clearing right before the timing.
        await send(p if kind not in ("cold", "cold_reset") else prompt_ids(L, 9_000_000 + 100_000 * cfg["seed"] + i),
                   "B-r0" if kind == "held" else "A", cl=first_c)
        if kind in ("cold_same", "cold_reset"):
            await c.reset_prefix_cache()
        if mode == "fresh":
            p = json.loads(json.dumps(p))  # new int objects, not the ones the first request serialized
        if cfg.get("prewarm_client"):
            # Touch the measured prompt on the client in every condition, so client CPU caches are equally warm.
            json.dumps({"prompt": p})
        r = await send(p, {"allowed": "A", "alias": "A-r0"}.get(kind, "B"))
        r.pop("text", None)
        run.log({"L": L, "kind": kind, **({"client": mode} if len(modes) > 1 else {}), **r})
    if bg_task:
        stop.set()
        await bg_task
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
