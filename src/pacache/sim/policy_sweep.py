"""E24: the gain over per-role keys under random column grants, against how much the roles' grants overlap.

Each policy makes every column readable by a random nonempty set of roles (column grants only; templates keep their
text and lose their filters); traces, layouts, and the simulator are the base setting's. Every policy gets its best of three
layouts (original, GGR, label-aware)."""
import argparse
import itertools
import json
import os
import random
import statistics
from multiprocessing import Pool

from pacache.client.runlog import Run, load_config
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import Template, Workload, generate, up_roles
from pacache.workload.make_trace import load_workload


def random_policy(wl, rng):
    roles = wl.roles
    cols = list(wl.column_labels)
    grants = {r: set() for r in roles}
    for c in cols:  # each column: readable by a random nonempty set of roles
        k = rng.randint(1, len(roles))
        for r in rng.sample(roles, k):
            grants[r].add(c)
    for r in roles:  # every role reads something
        if not grants[r]:
            grants[r].add(rng.choice(cols))
    labels = {c: frozenset(r for r in roles if c in grants[r]) for c in cols}
    jac = statistics.mean(len(grants[a] & grants[b]) / len(grants[a] | grants[b])
                          for a, b in itertools.combinations(roles, 2))
    per_role = {r: [c for c in cols if r in labels[c]] for r in roles}
    tpls = [Template(t.name, t.instruction, per_role, roles) for t in wl.templates]
    return Workload(wl.name, wl.rows, labels, roles, tpls, extra=wl.extra), jac


def cell(args):
    name, seed, gen, layouts, variants = (*args, [])[:5]
    base = load_workload(name, {})
    wl, jac = random_policy(base, random.Random(seed))
    g = {**gen, "n_roles": len(wl.roles), "seed": seed}
    ws = unique_blocks(to_requests(generate(wl, **g, layout="original")))
    reqs = {lay: to_requests(generate(wl, **g, layout=lay)) for lay in layouts}
    out = {"workload": name, "policy_seed": seed, "jaccard": jac}
    for pol in ("label_key", "role_salt", "isolation"):  # every policy at its best of the layouts
        per = {lay: simulate(r, pol, ws)["saved_frac"] for lay, r in reqs.items()}
        out[pol] = max(per.values())
        out.update({f"{pol}_{k}": v for k, v in per.items()})
    # C3 v2 (reader-key aliases) at the label-aware order, over open labels and over up labels.
    out["label_alias"] = simulate(reqs["label_nopad"], "label_alias", ws)["saved_frac"]
    up = to_requests(generate(wl, **g, layout="label_nopad", activity="up"))
    out["label_alias_up"] = simulate(up, "label_alias", ws)["saved_frac"]
    for v in variants:  # up-hit handling (label_alias_copy, label_alias_recompute)
        out[f"{v}_up"] = simulate(up, v, ws)["saved_frac"]
    out["up_sets"] = {r: sorted(up_roles(wl, r)) for r in wl.roles}
    return out


def main(cfg_path, procs):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    jobs = [(w, s, cfg["base_gen"], cfg["role_layouts"], cfg.get("alias_variants", [])) for w in cfg["workloads"] for s in range(cfg["policies"])]
    out = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(cell, jobs)):
            out.append(r)
            if i % 50 == 0:
                print(i, json.dumps(r), flush=True)
                run.summary({"results": out, "done": False})
    run.summary({"results": out, "done": True})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SIM_PROCS", 30)))
    a = ap.parse_args()
    main(a.config, a.procs)
