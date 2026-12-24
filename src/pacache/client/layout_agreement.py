import argparse
import asyncio
import json
import random

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.workload.common import generate, to_ids
from pacache.workload.make_trace import load_workload

YES_NO = {"chronic_filter", "comp_check", "t1_filter"}


def first_word(t: str) -> str:
    w = t.strip().split()
    return w[0].strip(".,:;!").lower() if w else ""


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    rng = random.Random(cfg["seed"])
    pairs = []
    for w in cfg["workloads"]:
        wl = load_workload(w["name"], {})
        by_layout = {lay: {(r["query_id"], r["row_id"]): r for r in generate(wl, **w["gen"], layout=lay)}
                     for lay in cfg["layouts"]}
        keys = sorted(by_layout["original"])
        for k in rng.sample(keys, w["take"]):
            pairs.append((w["name"], {lay: by_layout[lay][k] for lay in cfg["layouts"]}))
    stats = {lay: {"n": 0, "exact": 0, "yes_no_n": 0, "yes_no_agree": 0} for lay in cfg["layouts"] if lay != "original"}
    for i, (wname, recs) in enumerate(pairs):
        outs = {}
        for lay, rec in recs.items():
            await c.reset_prefix_cache()
            r = await c.complete(to_ids(rec["spans"])[0], max_tokens=cfg["max_tokens"])
            outs[lay] = r["text"]
        tpl = recs["original"]["template"]
        run.log({"i": i, "workload": wname, "template": tpl, "outputs": outs})
        for lay in stats:
            st = stats[lay]
            st["n"] += 1
            st["exact"] += outs[lay] == outs["original"]
            if tpl in YES_NO:
                st["yes_no_n"] += 1
                st["yes_no_agree"] += first_word(outs[lay]) == first_word(outs["original"])
    for st in stats.values():
        st["exact_rate"] = st["exact"] / st["n"]
        st["yes_no_rate"] = st["yes_no_agree"] / st["yes_no_n"] if st["yes_no_n"] else None
    run.summary(stats)
    run.close()
    await c.close()
    print(json.dumps(stats, indent=1), "\nrun dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
