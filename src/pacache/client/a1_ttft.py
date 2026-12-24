import argparse
import asyncio
import random

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.workload.tokens import BOS, prompt_ids, random_ids


def variant(p: list[int], f: float, seed: int) -> list[int]:
    """Same length as p; first round(f*len) tokens shared, the rest fresh."""
    k = round(f * len(p))
    if k >= len(p):
        return list(p)
    tail = random_ids(len(p) - max(k, 1), seed)
    return ([BOS] if k == 0 else p[:k]) + tail


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    for i in range(cfg["warmup"]):
        await c.complete(prompt_ids(256, 900_000 + i))
    rng = random.Random(cfg["seed"])
    trials = [(L, f) for L in cfg["lengths"] for f in cfg["shared_fractions"]]
    n = 0
    for rep_set in range(cfg["repeats"]):
        for rep in range(cfg["reps"]):
            rng.shuffle(trials)
            for L, f in trials:
                seed = 10_000_000 * (rep_set + 1) + 1000 * rep + L + int(100 * f)
                p = prompt_ids(L, seed)
                q = variant(p, f, seed + 7)
                await c.reset_prefix_cache()
                miss = await c.complete(p)
                probe = await c.complete(q)
                base = {"repeat": rep_set, "rep": rep, "L": L, "f": f, "user": "u0", "role": None,
                        "policy": "no_defense", "label_spans": None}
                for kind, r in (("miss", miss), ("probe", probe)):
                    r.pop("text", None)
                    run.log({**base, "kind": kind, **r})
                n += 1
        print(f"repeat {rep_set} done, {n} trials", flush=True)
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
