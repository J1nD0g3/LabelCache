import argparse
import json
import time

from pacache.client.runlog import Run, load_config
from pacache.sim.prefix_cache import simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate, to_ids
from pacache.workload.make_trace import load_workload


def pad_tokens(trace) -> int:
    total = 0
    for r in trace:
        ids, _, _ = to_ids(r["spans"])
        plain = 1 + sum(len(to_ids([dict(s, align=False)])[0]) - 1 for s in r["spans"])
        total += len(ids) - plain
    return total


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    results = []
    for w in cfg["workloads"]:
        wl = load_workload(w["name"], w.get("params") or {})
        base_tokens = None
        for layout in cfg["layouts"]:
            t0 = time.perf_counter()
            trace = generate(wl, **w["gen"], layout=layout)
            t_layout = time.perf_counter() - t0
            reqs = to_requests(trace)
            row = {"workload": w["name"], "layout": layout, "layout_s": t_layout, "requests": len(reqs),
                   "pad_tokens": pad_tokens(trace) if layout == "label" else 0}
            if base_tokens is None:
                base_tokens = sum(len(q.tokens) for q in reqs)
            row["unpadded_tokens"] = base_tokens
            for pol in cfg["policies"]:
                s = simulate(reqs, pol, cfg["capacity_blocks"])
                row[pol] = 1 - (s["prompt_tokens"] - s["cached_tokens"]) / base_tokens
                row[f"{pol}_raw_frac"] = s["saved_frac"]
                row["prompt_tokens"] = s["prompt_tokens"]
            row["label_key_vs_oracle_token"] = row["label_key"] / row["oracle_token"] if row["oracle_token"] else None
            results.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    run.summary({"results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
