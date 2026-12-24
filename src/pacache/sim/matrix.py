import argparse
import itertools
import os
from multiprocessing import Pool

from pacache.client.runlog import Run, load_config
from pacache.sim.prefix_cache import BLOCK, simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import apply_activity, generate
from pacache.workload.make_trace import load_workload

_WL = {}


def unique_blocks(reqs) -> int:
    seen = set()
    for q in reqs:
        parent = None
        for i in range(len(q.tokens) // BLOCK):
            parent = hash((parent, tuple(q.tokens[i * BLOCK:(i + 1) * BLOCK])))
            seen.add(parent)
    return len(seen)


def cell(args) -> list[dict]:
    name, n_users, n_roles, overlap, layouts, loads, policies, base_gen, block = args
    if name not in _WL:
        _WL[name] = load_workload(name, {})
    wl = _WL[name]
    out = []
    base_tokens = None
    for layout in layouts:
        gen = {**base_gen, "n_users": n_users, "n_roles": n_roles, "overlap": overlap, "layout": layout}
        trace = generate(wl, **gen)
        reqs = to_requests(trace)
        up = None
        if base_tokens is None:
            assert layout == "original"
            base_tokens = sum(len(q.tokens) for q in reqs)
            ws = unique_blocks(reqs)
        for load in loads:
            cap = max(16, int(ws / load))
            row = {"workload": name, "block": block, "context_tokens": base_gen.get("context_tokens", 0),
                   "seed": base_gen.get("seed", 0), "rows_per_query": base_gen.get("rows_per_query"), "layout": layout, "n_users": n_users, "n_roles": n_roles, "overlap": overlap,
                   "load": load, "capacity_blocks": cap, "working_set_blocks": ws, "requests": len(reqs),
                   "unpadded_tokens": base_tokens}
            for pol in policies:
                # "<policy>_up": the same keys over up labels (activity visible only to roles above the issuer).
                if pol.endswith("_up"):
                    up = up or to_requests(apply_activity(trace, wl, "up"))
                    s = simulate(up, pol.removesuffix("_up"), cap, block=block)
                else:
                    s = simulate(reqs, pol, cap, block=block)
                # Effective saving: computed prefill tokens against the unpadded prompt, so padding is not free.
                row[pol] = 1 - (s["prompt_tokens"] - s["cached_tokens"]) / base_tokens
                row[f"{pol}_raw_frac"] = s["saved_frac"]
                row[f"{pol}_viol"] = s["violating_frac_of_cached"]
                row["prompt_tokens"] = s["prompt_tokens"]
            out.append(row)
    return out


def main(cfg_path: str, procs: int):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    jobs = []
    for w in cfg["workloads"]:
        roles = [r for r in cfg["n_roles"] if r <= w["max_roles"]]
        for n, r, ov in itertools.product(cfg["n_users"], roles, cfg["overlap"]):
            # Optional sweeps over any generator knob, e.g. sweep: {seed: [0, 1, 2], rows_per_query: [20, 200]}.
            sweep = cfg.get("sweep", {})
            for vals in itertools.product(*sweep.values()):
                extra = dict(zip(sweep, vals))
                for block in cfg.get("block", [16]):
                    for ctx in cfg.get("context_tokens", [0]):
                        gen = {**cfg["base_gen"], **({"context_tokens": ctx} if ctx else {}), **extra}
                        jobs.append((w["name"], n, r, ov, cfg["layouts"], cfg["load"], cfg["policies"], gen, block))
    results = []
    with Pool(procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(cell, jobs)):
            results += rows
            if i % 10 == 0:
                print(f"{i + 1}/{len(jobs)} cells", flush=True)
                run.summary({"results": results, "done": False})
    run.summary({"results": results, "done": True})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SIM_PROCS", 12)))
    a = ap.parse_args()
    main(a.config, a.procs)
