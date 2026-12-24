"""E21: reuse against cross-role activity exposure as the share of administrator-scheduled queries grows.

Ad-hoc queries hand-pick their rows; scheduled queries are registered whole (template and range), so C1's strict
mode keeps their default labels. Every label comes from C1; every policy gets its best layout (per-role keys of
three, the label-keyed policies of label-aware and GGR order)."""
import argparse
import json
import os
from multiprocessing import Pool

from pacache.client.runlog import Run, load_config
from pacache.policy.workloads import c1_trace
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate
from pacache.workload.make_trace import load_workload


def cell(args) -> dict:
    name, gen, policies, role_layouts, label_layouts = args
    wl = load_workload(name, {})
    ws = unique_blocks(to_requests(generate(wl, **gen, layout="original")))  # KV memory = working set
    row = {"workload": name, **gen, "capacity_blocks": ws}

    def put(key, s):
        row[key], row[f"{key}_cross"], row[f"{key}_cross_req"] = (s["saved_frac"], s["cross_role_frac"],
                                                                 s["requests_cross_role_data"])
    # Label-keyed policies at the best of label_layouts. Ours may use only orders that depend on policies, not data
    #: GGR scores columns over values some roles may not read, and the order decides who reuses.
    best = {}
    for lay in label_layouts:
        default = to_requests(c1_trace(name, {**gen, "layout": lay}))
        strict = to_requests(c1_trace(name, {**gen, "layout": lay}, strict=True))
        up = to_requests(c1_trace(name, {**gen, "layout": lay, "activity": "up"}))
        row["requests"] = len(default)
        for key, reqs, pol in [(p, default, p) for p in policies] + [("label_key_strict", strict, "label_key"),
                                                                       ("label_alias", default, "label_alias"),
                                                                       ("label_alias_up", up, "label_alias")]:
            sim = simulate(reqs, pol, ws)
            if key not in best or sim["saved_frac"] > best[key][0]["saved_frac"]:
                best[key] = (sim, lay)
    for key, (sim, lay) in best.items():
        put(key, sim)
        row[f"{key}_layout"] = lay
    runs = {lay: simulate(to_requests(generate(wl, **gen, layout=lay)), "role_salt", ws) for lay in role_layouts}
    lay = max(runs, key=lambda k: runs[k]["saved_frac"])
    put("role_salt_best", runs[lay])
    row["role_salt_best_layout"] = lay
    for k, s in runs.items():
        row[f"role_salt_{k}"] = s["saved_frac"]
    return row


def main(cfg_path: str, procs: int):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    jobs = [(w["name"], {**cfg["base_gen"], **w["gen"], "seed": seed, "registered": f}, cfg["policies"], cfg["role_layouts"],
             cfg.get("label_layouts", ["label_nopad", "ggr"]))
            for w in cfg["workloads"] for seed in cfg["seeds"] for f in cfg["registered"]]
    results = []
    with Pool(procs) as pool:
        for row in pool.imap_unordered(cell, jobs):
            results.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                              if not k.endswith("_cross") or k.startswith("label")}), flush=True)
            run.summary({"results": results, "done": False})
    run.summary({"results": results, "done": True})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SIM_PROCS", 20)))
    a = ap.parse_args()
    main(a.config, a.procs)
