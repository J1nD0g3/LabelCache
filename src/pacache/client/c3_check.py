import argparse
import asyncio
import json
import os

import httpx

from pacache.client.runlog import Run, env_info
from pacache.client.vllm_client import MODEL, VLLMClient
from pacache.workload.tokens import prompt_ids


def db_headers() -> dict:
    return {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]}


async def main(url: str, gpu: str):
    run = Run("c3_check", {"url": url, "gpu": gpu})
    c = VLLMClient(url)
    run.write_env(env_info(await c.metrics_text(), gpu))
    h = db_headers()
    p = prompt_ids(130, 4242)
    checks = {}

    async with httpx.AsyncClient() as raw:
        body = {"model": MODEL, "prompt": p, "max_tokens": 1, "prefix_labels": [[0, "A"]]}
        checks["no_token_403"] = (await raw.post(f"{url}/v1/completions", json=body)).status_code == 403
        bad = dict(body, prefix_labels=[[5, "A"]])
        checks["bad_offsets_400"] = (await raw.post(f"{url}/v1/completions", json=bad, headers=h)).status_code == 400
        xargs = {"model": MODEL, "prompt": p, "max_tokens": 1, "vllm_xargs": {"prefix_labels": [0, "A"]}}
        await c.reset_prefix_cache()
        await c.complete(p, extra={"prefix_labels": [[0, "A"]]}, headers=h)
        r = (await raw.post(f"{url}/v1/completions", json={**xargs, "prompt": p})).json()
        checks["xargs_cannot_forge_label"] = (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) == 0
        # Labels and a forged signature through vllm_xargs never reach a labeled block.
        p2 = prompt_ids(130, 4343)
        await c.reset_prefix_cache()
        await c.complete(p2, extra={"prefix_labels": [[0, "A"]]}, headers=h)
        forged = {"model": MODEL, "prompt": p2, "max_tokens": 1,
                  "vllm_xargs": {"prefix_labels": [0, "A"], "prefix_labels_mac": "0" * 64}}
        r = (await raw.post(f"{url}/v1/completions", json=forged)).json()
        checks["xargs_cannot_forge_signature"] = \
            (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) == 0
        multi = {"model": MODEL, "prompt": [p, p], "max_tokens": 1, "prefix_labels": [[0, "A"]]}
        checks["labels_with_several_prompts_400"] = \
            (await raw.post(f"{url}/v1/completions", json=multi, headers=h)).status_code == 400
        text = {"model": MODEL, "prompt": "a text prompt", "max_tokens": 1, "prefix_labels": [[0, "A"]]}
        checks["text_prompt_with_labels_400"] = \
            (await raw.post(f"{url}/v1/completions", json=text, headers=h)).status_code == 400
        trunc = {"model": MODEL, "prompt": p, "max_tokens": 1, "prefix_labels": [[0, "A"]], "truncate_prompt_tokens": 8}
        checks["truncation_with_labels_400"] = \
            (await raw.post(f"{url}/v1/completions", json=trunc, headers=h)).status_code == 400

    async def cached(labels, prompt=p):
        extra = {"prefix_labels": labels} if labels is not None else None
        r = await c.complete(prompt, extra=extra, headers=h if labels is not None else None)
        return r["cached_tokens"]

    await c.reset_prefix_cache()
    first = await cached([[0, "A"]])
    checks["same_label_hits"] = first == 0 and await cached([[0, "A"]]) == 128
    checks["other_label_misses"] = await cached([[0, "B"]]) == 0
    checks["unlabeled_misses_labeled"] = await cached(None) == 0
    await c.reset_prefix_cache()
    await cached([[0, "A"], [40, "B"]])
    checks["mid_block_change_narrows_block"] = await cached([[0, "A"], [40, "C"]]) == 32
    checks["same_change_hits_all"] = await cached([[0, "A"], [40, "B"]]) == 128
    await c.reset_prefix_cache()
    await cached(None)
    checks["unlabeled_still_hits_unlabeled"] = await cached(None) == 128
    # v2 reader keys: a block is looked up under the request's own key and also cached under each reader's key,
    # for readers present in every label from the prompt's start to that block.
    await c.reset_prefix_cache()
    await cached([[0, "A", ["B", "C"]]])
    checks["reader_alias_hits"] = await cached([[0, "B"]]) == 128
    checks["non_reader_misses"] = await cached([[0, "D"]]) == 0
    await c.reset_prefix_cache()
    await cached([[0, "A", ["B", "C"]], [40, "A", ["B"]]])
    checks["reader_dropped_mid_prompt_hits_until_then"] = await cached([[0, "C"]]) == 32
    checks["remaining_reader_hits_all"] = await cached([[0, "B"]]) == 128
    await c.reset_prefix_cache()
    await cached([[0, "A", ["B"]]])
    checks["alias_needs_same_tokens"] = await cached([[0, "B"]], prompt_ids(130, 4444)) == 0
    async with httpx.AsyncClient() as raw:
        await c.reset_prefix_cache()
        p3 = prompt_ids(130, 4545)
        forged = {"model": MODEL, "prompt": p3, "max_tokens": 1,
                  "vllm_xargs": {"prefix_labels": [[0, "E", ["F"]]], "prefix_labels_mac": "0" * 64}}
        await raw.post(f"{url}/v1/completions", json=forged)
        checks["unsigned_readers_add_no_alias"] = await cached([[0, "F"]], p3) == 0
    run.summary({"checks": checks, "all_passed": all(checks.values())})
    run.close()
    await c.close()
    print(json.dumps(checks, indent=1), "\nall_passed:", all(checks.values()), "\nrun dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--gpu", default="5")
    a = ap.parse_args()
    asyncio.run(main(a.url, a.gpu))
