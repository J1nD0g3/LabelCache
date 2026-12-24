"""E38: the LRU refresh channel of reader keys, and its fix.

A doctor's hit through a reader alias moves a block that a receptionist computed to the LRU tail. The receptionist
computes a target patient's prompt (template, name, age), lets the doctor run an ad-hoc query over the patients it
chose (up labels: its prompts are labeled {Doctor}), floods its own key until only the newest `slack` blocks
survive, and probes the target again: the block survives only if the doctor touched it.

Attack: TPR/FPR of "target was in the doctor's query" per policy. Cost: prefill saved on the base traces with up
labels when a hit refreshes a block only if every principal holding a key to it is in the hit's prefix label
(label_alias, the final C3), against refreshing on every hit (label_alias_refreshall), at several KV pressures."""
import argparse
import random
from multiprocessing import Pool

from pacache.client.runlog import Run, load_config
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import Request, make_cache, simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate
from pacache.workload.make_trace import load_workload

B = 16
ALL = frozenset({"Doctor", "Nurse", "Receptionist"})


def _prompt(tmpl, pid, dx, role, user):
    name = [10_000 + pid * 32 + i for i in range(B)]
    age = [20_000 + pid * 32 + i for i in range(B)]
    if role == "Receptionist":
        toks = tmpl + name + age + [7]
        return Request(toks, user, role, [len(tmpl), len(tmpl) + B, len(toks)], [ALL, ALL, ALL], len(tmpl))
    toks = tmpl + name + age + [30_000 + dx * B + i for i in range(B)] + [7]
    doc = frozenset({"Doctor"})  # ad-hoc query, up labels: roles above the doctor
    return Request(toks, user, role, [len(tmpl), len(toks)], [doc, doc], len(tmpl))


def _junk(rng, nblocks, user):
    toks = [rng.randrange(40_000, 120_000) for _ in range(nblocks * B + 1)]
    return Request(toks, user, "Receptionist", [len(toks)], [frozenset({"Receptionist"})], 0)


def attack_trial(policy, seed, slack, n_patients=200, n_chosen=20, cap=4000, others=40, unit=8):
    rng = random.Random(seed)
    tmpl = list(range(1, 33))
    target = rng.randrange(n_patients)
    chosen = set(rng.sample(range(n_patients), n_chosen))
    c = make_cache(policy, cap)
    for k in range(cap // 8):  # a full cache of other users' traffic
        c.access(_junk(rng, 8, f"bg{k % 4}"))
    c.access(_prompt(tmpl, target, 0, "Receptionist", "att"))
    for p in rng.sample([p for p in range(n_patients) if p != target], others):  # other receptionists
        c.access(_prompt(tmpl, p, 0, "Receptionist", "rec2"))
    for p in sorted(chosen):  # the doctor's ad-hoc query over the patients it chose
        c.access(_prompt(tmpl, p, 1, "Doctor", "doc"))
    for _ in range((cap - slack) // unit):  # flood: keep only the newest ~slack blocks
        c.access(_junk(rng, unit, "att"))
    r = c.access(_prompt(tmpl, target, 0, "Receptionist", "att"))
    return target in chosen, r["cached_tokens"] >= len(tmpl) + 2 * B


def attack(args):
    """Scenario refresh: other receptionists' traffic, 8-block flood prompts. Scenario capacity: no
    other receptionist primes a patient and the flood is one block per prompt, so the target survives exactly when
    the doctor's query allocated fewer blocks, i.e. hit the target's primed blocks."""
    policy, slack, trials, scenario = args
    others, unit = {"refresh": (40, 8), "capacity": (0, 1)}[scenario]
    tp = fp = npos = nneg = 0
    for s in range(trials):
        pos, hit = attack_trial(policy, s, slack, others=others, unit=unit)
        npos += pos
        nneg += not pos
        tp += pos and hit
        fp += (not pos) and hit
    return {"scenario": scenario, "policy": policy, "slack": slack, "n_pos": npos, "n_neg": nneg, "tpr": tp / npos,
            "fpr": fp / nneg}


def cost(args):
    name, gen, seed, loads, policies = args
    g = {**gen, "seed": seed}
    reqs = to_requests(generate(load_workload(name, {}), **g, layout="label_nopad", activity="up"))
    ws = unique_blocks(reqs)
    out = []
    for load in loads:
        cap = max(1, int(ws / load))
        row = {"workload": name, "seed": seed, "load": load, "capacity_blocks": cap}
        for pol in policies:
            row[pol] = simulate(reqs, pol, cap)["saved_frac"]
        out.append(row)
    return out


def main(cfg_path, procs):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    with Pool(procs) as pool:
        scen = cfg.get("scenarios", {"refresh": cfg.get("slacks")})
        att = pool.map(attack, [(p, s, cfg["trials"], sc) for sc, slacks in scen.items()
                                for p in cfg["attack_policies"] for s in slacks])
        pols = cfg.get("cost_policies", ["label_alias_refreshall", "label_alias"])
        rows = [r for rs in pool.map(cost, [(w["name"], {**cfg["base_gen"], **w.get("gen", {})}, s, cfg["loads"], pols)
                                             for w in cfg["workloads"] for s in cfg["seeds"]]) for r in rs]
    for r in att:
        print(r, flush=True)
    run.summary({"attack": att, "cost": rows})
    run.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    main(a.config, a.procs)
