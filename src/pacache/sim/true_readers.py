"""E26: how conservative C1's static labels are. C1's row label is policy-only (roles without row predicates, plus
the issuer); the true readers of a row also include every role whose row predicate admits it. The true-readers
oracle adds those roles back to every span whose column and filter labels allow them, then lets any role in a
block's stored label reuse it. Such labels depend on data, so they are an upper bound, not something to key by."""
import argparse
import json
import statistics

from pacache.client.runlog import Run, load_config
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate
from pacache.workload.make_trace import load_workload


def true_labels(wl, trace):
    rows = {r["_id"]: r for r in wl.rows}
    tpls = {t.name: t for t in wl.templates}
    out = []
    for rec in trace:
        row = rows[rec["row_id"]]
        tpl = tpls[rec["template"]]
        sees = frozenset(r for r in wl.roles if wl.row_visible is None or wl.row_visible(row, r))
        implicit = wl.column_labels[tpl.filter_column] if tpl.filter_column else frozenset(wl.roles)
        spans = []
        for s in rec["spans"]:
            col = wl.column_labels[s["column"]] if s.get("column") else frozenset(wl.roles)
            spans.append({**s, "label": sorted(set(s["label"]) | (sees & col & implicit))})
        out.append({**rec, "spans": spans})
    return out


def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    results = []
    for w in cfg["workloads"]:
        wl = load_workload(w["name"], {})
        for seed in cfg["seeds"]:
            gen = {**cfg["base_gen"], **w["gen"], "seed": seed}
            ws = unique_blocks(to_requests(generate(wl, **gen, layout="original")))
            row = {"workload": w["name"], "seed": seed, "capacity_blocks": ws}
            for lay in cfg["layouts"]:
                tr = generate(wl, **gen, layout=lay)
                for key, t, pol in (("label_key", tr, "label_key"), ("oracle_block", tr, "oracle_block"),
                                    ("oracle_true", true_labels(wl, tr), "oracle_block"),
                                    ("role_salt", tr, "role_salt")):
                    v = simulate(to_requests(t), pol, ws)["saved_frac"]
                    row[key] = max(row.get(key, 0.0), v)  # every policy at its best layout
            results.append(row)
            print(json.dumps(row), flush=True)
    for w in cfg["workloads"]:
        rs = [r for r in results if r["workload"] == w["name"]]
        print(w["name"], {k: round(100 * statistics.mean(r[k] for r in rs), 2)
                          for k in ("label_key", "oracle_block", "oracle_true", "role_salt")})
    run.summary({"results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
