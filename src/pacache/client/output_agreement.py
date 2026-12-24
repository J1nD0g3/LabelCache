import argparse
import asyncio
import gzip
import json

from pacache.client.runlog import ROOT, Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.policy.labels import prefix_labels
from pacache.client.replay import request_args
from pacache.sim.run_sim import load_or_make, to_requests


def requests_for(cfg: dict) -> list[dict]:
    out = []
    for w in cfg["workloads"]:
        out += load_or_make(w)[: w["take"]]
    return out


async def main(cfg_path: str, labeled: bool, url: str | None, gpu: str | None, reset_each: bool = False,
               policy: str = "ours"):
    import os
    cfg = load_config(cfg_path)
    cfg = {**cfg, "labeled": labeled, "url": url or cfg["url"], "gpu": gpu or cfg["gpu"], "reset_each": reset_each, "policy": policy}
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    headers = {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]} if labeled else None
    await c.reset_prefix_cache()
    for i, rec in enumerate(requests_for(cfg)):
        if cfg.get("reset_each"):
            await c.reset_prefix_cache()
        ids, labels = prefix_labels(rec["spans"])
        extra = {"prefix_labels": labels} if labeled else None
        if labeled and cfg.get("policy") == "ours_alias":  # C3 v2: own role key plus reader aliases
            q = to_requests([rec])[0]
            extra = request_args("ours_alias", rec, q)["extra"]
            ids = q.tokens
        r = await c.complete(ids, max_tokens=cfg["max_tokens"], extra=extra, headers=headers)
        run.log({"i": i, "user": rec["user"], "role": rec["role"], "labeled": labeled, **r})
    run.close()
    await c.close()
    print("run dir:", run.dir)


def compare(run_a: str, run_b: str, exp: str = "t09_outputs") -> dict:
    def load(rid):
        with gzip.open(ROOT / "results_raw" / exp / rid / "requests.jsonl.gz", "rt") as f:
            return [json.loads(x) for x in f]
    a, b = load(run_a), load(run_b)
    same = sum(x["text"] == y["text"] for x, y in zip(a, b))
    return {"runs": [run_a, run_b], "n": len(a), "identical": same, "agreement": same / len(a),
            "cached_a": sum(x["cached_tokens"] for x in a), "cached_b": sum(x["cached_tokens"] for x in b)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labeled", action="store_true")
    ap.add_argument("--url")
    ap.add_argument("--gpu")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--reset-each", action="store_true")
    ap.add_argument("--policy", default="ours", choices=["ours", "ours_alias"])
    a = ap.parse_args()
    if a.compare:
        print(json.dumps(compare(*a.compare), indent=1))
    else:
        asyncio.run(main(a.config, a.labeled, a.url, a.gpu, a.reset_each, a.policy))
