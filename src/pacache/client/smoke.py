import argparse
import asyncio
import json

from pacache.client.runlog import Run, env_info
from pacache.client.vllm_client import VLLMClient
from pacache.workload.tokens import prompt_ids


async def main(url: str, gpu: str, n_tokens: int):
    cfg = {"exp": "smoke", "url": url, "gpu": gpu, "prompt_tokens": n_tokens, "warmup": 20}
    run = Run("smoke", cfg)
    c = VLLMClient(url)
    for i in range(cfg["warmup"]):
        await c.complete(prompt_ids(64, 10_000 + i))
    await c.reset_prefix_cache()
    p = prompt_ids(n_tokens, 0)
    steps = {}
    steps["first"] = await c.complete(p)
    steps["second"] = await c.complete(p)
    await c.reset_prefix_cache()
    steps["after_reset"] = await c.complete(p)
    for k, v in steps.items():
        run.log({"step": k, **v})
    env = env_info(await c.metrics_text(), gpu)
    run.write_env(env)
    checks = {
        "server_responds": steps["first"]["prompt_tokens"] == n_tokens,
        "second_hit": steps["second"]["cached_tokens"] > 0,
        "second_faster": steps["second"]["ttft_client_ms"] < steps["first"]["ttft_client_ms"],
        "reset_clears": steps["after_reset"]["cached_tokens"] == 0,
        "cached_is_block_multiple": steps["second"]["cached_tokens"] % 16 == 0,
        "num_gpu_blocks_found": env.get("num_gpu_blocks") is not None,
    }
    summary = {"steps": {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in steps.items()},
               "checks": checks, "all_passed": all(checks.values()),
               "num_gpu_blocks": env.get("num_gpu_blocks")}
    run.summary(summary)
    run.close()
    await c.close()
    print(json.dumps(summary, indent=2))
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--gpu", default="4")
    ap.add_argument("--tokens", type=int, default=2048)
    a = ap.parse_args()
    asyncio.run(main(a.url, a.gpu, a.tokens))
