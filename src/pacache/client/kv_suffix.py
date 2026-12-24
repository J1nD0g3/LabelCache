"""E29 (G6): does a cached prefix's KV depend on the rest of the prompt that computed it? A victim
sends P + S with a hidden suffix S of varying length; an attacker allowed to read P then sends P + X and reads its
greedy output with log-probabilities. If the KV of P depended on |S| (kernel shapes differ with the number of
tokens in the batch), the attacker's output would reveal the hidden suffix's length."""
import argparse
import asyncio
import json
import time

import httpx

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.workload.tokens import prompt_ids


async def complete(http, url, model, prompt, max_tokens, logprobs=None):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    if logprobs:
        body["logprobs"] = logprobs
    t0 = time.perf_counter()
    r = await http.post(f"{url}/v1/completions", json=body)
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    d = r.json()
    ch = d["choices"][0]
    lp = ch.get("logprobs") or {}
    return {"ms": ms, "text": ch["text"], "top": lp.get("top_logprobs"), "token_logprobs": lp.get("token_logprobs"),
            "cached": ((d.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)}


async def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    http = httpx.AsyncClient(timeout=600)
    model = c.model
    for i in range(cfg.get("warmup", 20)):
        await c.complete([128000] + list(range(3000 + i, 3200 + i)))
    # An arm is (suffix length or "cold", content variant); the first arm is the reference. Repeating an arm checks
    # run-to-run determinism; a second variant of one length separates a length effect from a content effect.
    arms = [tuple(a) for a in cfg.get("arms") or [[k, 0] for k in cfg["suffix_tokens"]] + [["cold", 0]]]
    names = [f"{a[0]}/{a[1]}" for a in arms]
    names = [n if names[:i].count(n) == 0 else f"{n}#{names[:i].count(n) + 1}" for i, n in enumerate(names)]
    trials = []
    for t in range(cfg["trials"]):
        p = prompt_ids(cfg["prefix_tokens"], 11_000_000 + t)
        x = prompt_ids(cfg["probe_tokens"], 12_000_000 + t)[1:]
        outs = {}
        for name, (s_len, var) in zip(names, arms):
            await c.reset_prefix_cache()
            if s_len != "cold":
                s = prompt_ids(s_len + 1, 13_000_000 + 100_000 * t + 10_000 * var + s_len)[1:]
                victim = await complete(http, cfg["url"], model, p + s, 1)
                run.log({"trial": t, "arm": name, "victim_ms": victim["ms"], "victim_tokens": len(p + s)})
            o = await complete(http, cfg["url"], model, p + x, cfg["max_tokens"], logprobs=5)
            outs[name] = o
            run.log({"trial": t, "arm": name, "suffix": s_len, "variant": var, **o})
        ref = outs[names[0]]
        row = {"trial": t}
        for name, (s_len, _) in zip(names[1:], arms[1:]):
            o = outs[name]
            row[name] = {"same_logprobs": o["token_logprobs"] == ref["token_logprobs"],
                         "same_text": o["text"] == ref["text"],
                         "max_diff": max(abs(a - b) for a, b in zip(o["token_logprobs"], ref["token_logprobs"])),
                         "hit": s_len == "cold" or o["cached"] >= cfg["prefix_tokens"] // 16 * 16 - 16}
        trials.append(row)
        print(json.dumps(row), flush=True)
    per_arm = {}
    for name in names[1:]:
        rs = [r[name] for r in trials]
        diffs = sorted(r["max_diff"] for r in rs)
        per_arm[name] = {"same_logprobs": sum(r["same_logprobs"] for r in rs), "same_text": sum(r["same_text"] for r in rs),
                         "hit": sum(r["hit"] for r in rs), "max_diff_median": diffs[len(diffs) // 2],
                         "max_diff_max": diffs[-1]}
    summary = {"trials": len(trials), "reference": names[0], "batch_invariant": cfg.get("batch_invariant", False),
               "arms": per_arm, "results": trials}
    run.summary(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=1))
    run.close()
    await http.aclose()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
