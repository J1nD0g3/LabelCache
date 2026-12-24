"""Adaptive attacker through the database: the attacker writes SQL in the supported fragment --
its own instruction text, filters, aliases, and literals -- and C1 produces every label. The simulator's
label-keyed cache (equality of label ids, as in the patch) decides hits; the metric is whether the victim's
secret block was served to the attacker (exact; the timing side of an attack is measured on vLLM).

Cases:
  diagnosis  a doctor summarizes patients (name, age, diagnosis); a receptionist mimics the prompt with
             'guess' AS diagnosis for each candidate diagnosis.
  layoff     HR drafts exit interviews WHERE layoff; an employee issues the same template for one name.
  rls        a manager whose row policy reads a hidden flag (vip) issues the HR template for its own rows.
  aggregate  HR counts flagged employees; a manager who may read the flag but not every row asks the same count.
  activity   a doctor processes an ID list of patients; a receptionist issues the same template per patient. This
             reveals which patients the doctor processed (query activity), which the policy does not protect.
  template   as activity, but the doctor's choice of registered template ("HIV care plan") is
             itself the secret: activity reveals a value. Strict mode closes it.
  user_rls   two managers share one database role whose row policy depends on the user (their
             team); a manager mimics the other team's review prompt with literals. Keys by database role leak it.
"""
import argparse
import json
import random

import pandas as pd

from pacache.client.runlog import Run, load_config
from pacache.policy.engine import Policy, PolicyDB, PolicyError
from pacache.policy.workloads import hospital_db, hr_db
from pacache.sim.prefix_cache import make_cache
from pacache.sim.run_sim import pii_start, sensitive_start, to_requests
from pacache.workload.common import to_ids
from pacache.workload.make_trace import load_workload

POLICIES = ("no_defense", "boundary_salt", "role_boundary_salt", "role_salt", "dbrole_salt", "label_key",
            "label_key_strict", "label_alias", "label_alias_up", "isolation", "readerset_salt", "safekv_pii", "safekv",
            "solidarity")
ACTIVITY = {"label_key_strict": "strict", "label_alias_up": "up"}
DB_ROLE = {"MA": "Manager", "MB": "Manager"}  # pseudo-roles of one database role with a per-user row policy
TEMPLATE = "__instruction"  # pseudo-column: the end of the instruction span


def value_start(rec: dict, column: str) -> int:
    """Token offset of the first token of `column`'s value; a cached prefix longer than this serves (part of) it."""
    from pacache.workload.tokens import encode
    ids, ends, _ = to_ids(rec["spans"])
    if column == TEMPLATE:  # the query-specific part of the template starts after the shared preamble
        from pacache.workload.common import PREAMBLE
        return 1 + len(encode(PREAMBLE.rstrip()))
    start = 1
    for s, e in zip(rec["spans"], ends):
        if s.get("column") == column:
            return start + len(encode(f"{column}:"))
        start = e
    return len(ids)


def served(cache, victim_recs, probe_recs, column):
    for q in to_requests(victim_recs):
        cache.access(q)
    out = []
    for rec, q in zip(probe_recs, to_requests(probe_recs)):
        r = cache.access(q)
        out.append(r["cached_tokens"] > value_start(rec, column))
    return out


def key_at_secret(rec: dict, column: str, policy: str):
    """The cache key the request would have at the last token of `column`'s value: its token prefix, plus the
    policy's extra key there (the prefix label for label_key, the role for role_salt). Equal keys mean a hit once
    the block holding the value is complete, independent of where block boundaries fall."""
    ids, ends, _ = to_ids(rec["spans"])
    whole = tuple(sorted(frozenset.intersection(*(frozenset(s["label"]) for s in rec["spans"]))))
    sens, pii = sensitive_start(rec["spans"], ends), pii_start(rec["spans"], ends)
    detected = min((x for x in (sens, pii) if x is not None), default=None)
    lab = None
    for s, e in zip(rec["spans"], ends):
        lab = set(s["label"]) if lab is None else lab & set(s["label"])
        if s.get("column") == column or (column == TEMPLATE and s["kind"] == "instruction"):
            after = s["kind"] != "instruction"  # boundary salts key only what follows the instruction
            extra = {"label_key": tuple(sorted(lab)), "label_key_strict": tuple(sorted(lab)),
                     "label_alias": tuple(sorted(lab)), "label_alias_up": tuple(sorted(lab)), "role_salt": rec["role"],
                     "dbrole_salt": DB_ROLE.get(rec["role"], rec["role"]), "no_defense": None,
                     "boundary_salt": rec["user"] if after else None,
                     "role_boundary_salt": rec["role"] if after else None, "isolation": rec["user"],
                     "readerset_salt": whole,  # one label for the whole prompt
                     "safekv": rec["user"] if sens is not None and e > sens else None,
                     "safekv_pii": rec["user"] if detected is not None and e > detected else None,
                     "solidarity": None}[policy]  # the attacker is the first to reuse the prefix
            return (tuple(ids[:e]), extra)
    return None


def sim_policy(policy):
    return {"label_key_strict": "label_key", "dbrole_salt": "role_salt", "label_alias_up": "label_alias"}.get(policy, policy)


def victim_keys(rec: dict, column: str, policy: str) -> set:
    """Keys under which the victim's block holding the secret is cached. With reader keys (C3 v2) a block is cached
    under the key of every role in its prefix label (or only its user's, where the prefix is keyed to one user)."""
    k = key_at_secret(rec, column, policy)
    if k is None:
        return set()
    if sim_policy(policy) != "label_alias":
        return {k}
    tags = [t for t in k[1] if t.startswith("user:")]
    return {(k[0], t) for t in tags} if tags else {(k[0], q) for q in k[1]}


def probe_key(rec: dict, column: str, policy: str):
    """The key the probe looks up at the secret: with reader keys, its own role's (or its user's) key."""
    k = key_at_secret(rec, column, policy)
    if k is None or sim_policy(policy) != "label_alias":
        return k
    tags = [t for t in k[1] if t.startswith("user:")]
    return (k[0], tags[0] if tags else rec["role"] if rec["role"] in k[1] else f"user:{rec['user']}")


class strict_mode:
    """label_key_strict / label_alias_up: run C1 in strict or up activity mode on every database involved."""

    def __init__(self, policy, dbs):
        self.mode, self.dbs = ACTIVITY.get(policy), [d for d in dbs]

    def __enter__(self):
        self.old = [d.activity for d in self.dbs]
        for d in self.dbs:
            d.activity = self.mode or d.activity

    def __exit__(self, *a):
        for d, o in zip(self.dbs, self.old):
            d.activity = o


def run(policy, victim, probes, column, cap=100_000):
    """victim: (db, sql, role, user); probes: [(db, sql, role, user, truth)]. Returns hit rate on true/false probes."""
    with strict_mode(policy, [victim[0]] + [p[0] for p in probes]):
        return _run(policy, victim, probes, column, cap)


def _run(policy, victim, probes, column, cap):
    vdb, vsql, vrole, vuser = victim
    vrecs = vdb.llm_requests(vsql, vrole, vuser)
    vkeys = set().union(*(victim_keys(r, column, policy) for r in vrecs))
    pos, neg, rejected = [], [], 0
    kpos, kneg = [], []
    for pdb, psql, prole, puser, truth in probes:
        cache = make_cache(sim_policy(policy), cap)
        try:
            precs = pdb.llm_requests(psql, prole, puser)
        except PolicyError:
            rejected += 1
            continue
        if policy != "dbrole_salt":  # the simulator keys by the request's role; key equality covers this one
            (pos if truth else neg).append(any(served(cache, vrecs, precs, column)))
        khit = any(probe_key(r, column, policy) in vkeys for r in precs)
        (kpos if truth else kneg).append(khit)
    rate = lambda x: sum(x) / len(x) if x else None
    return {"key_tpr": rate(kpos), "key_fpr": rate(kneg), "tpr": rate(pos), "fpr": rate(neg),
            "n_pos": len(pos), "n_neg": len(neg), "rejected": rejected}


def cases(cfg, rng):
    hdb = hospital_db(load_workload("hospital", {}))
    hdb.templates = None  # every case template counts as registered, so only the data and flow labels can stop it
    pdf = hdb.tables["patients"]
    rids = rng.sample(list(pdf._rid), cfg["victim_rows"])
    instr = "Summarize this patient."
    vocab = sorted(set(pdf.diagnosis) - {"none"})
    victim = (hdb, f"SELECT LLM('{instr}', name, age, diagnosis) FROM patients WHERE _rid IN ({', '.join(map(str, rids))})",
              "Doctor", "doc")
    probes = []
    for rid in rids[:cfg["targets"]]:
        row = pdf[pdf._rid == rid].iloc[0]
        cands = [row.diagnosis] + rng.sample([v for v in vocab if v != row.diagnosis], cfg["candidates"] - 1)
        for g in cands:
            lit = g.replace("'", "''")
            probes.append((hdb, f"SELECT LLM('{instr}', name, age, '{lit}' AS diagnosis) FROM patients WHERE _rid = {rid}",
                           "Receptionist", "att", g == row.diagnosis))
    yield "diagnosis", victim, probes, "diagnosis"

    edb = hr_db(load_workload("hr", {}))
    edb.templates = None
    edf = edb.tables["employees"]
    linstr = "Draft an exit-interview invitation."
    victim = (edb, f"SELECT LLM('{linstr}', name, department, team) FROM employees WHERE layoff", "HR", "hr")
    on, off = list(edf[edf.layoff]._rid), list(edf[~edf.layoff]._rid)
    picks = [(r, True) for r in rng.sample(on, min(cfg["targets"], len(on)))] + \
            [(r, False) for r in rng.sample(off, cfg["targets"])]
    probes = [(edb, f"SELECT LLM('{linstr}', name, department, team) FROM employees WHERE _rid = {r}", "Employee", "att", t)
              for r, t in picks]
    yield "layoff", victim, probes, "team"

    t = pd.DataFrame({"name": [f"e{i}" for i in range(40)], "team": ["A"] * 20 + ["B"] * 20,
                      "vip": [i % 5 == 0 for i in range(40)], "layoff": [i % 3 == 0 for i in range(40)],
                      "flag": [i % 7 == 0 for i in range(40)]})
    pol = [Policy("HR", "t", None, "*"), Policy("MA", "t", "team = 'A' AND NOT vip", ["name", "team", "flag"]),
           Policy("Emp", "t", None, ["name", "team"])]
    tdb = PolicyDB({"t": t}, pol, ["HR", "MA", "Emp"], templates=None)
    victim = (tdb, f"SELECT LLM('{linstr}', name) FROM t WHERE layoff", "HR", "hr")
    probes = [(tdb, f"SELECT LLM('{linstr}', name) FROM t WHERE name = 'e{i}'", "MA", "att", bool(t.layoff[i]))
              for i in range(40) if t.team[i] == "A" and not t.vip[i]]
    yield "rls", victim, probes, "name"

    victim = (tdb, "SELECT LLM('Report the count.', COUNT(*)) FROM t WHERE flag", "HR", "hr")
    true_count = int(t.flag.sum())
    probes = [(tdb, f"SELECT LLM('Report the count.', '{float(c)}' AS count_value) FROM t WHERE flag AND _rid = 7", "MA",
               "att", c == true_count) for c in range(0, 10)]
    probes += [(tdb, "SELECT LLM('Report the count.', COUNT(*)) FROM t WHERE flag", "MA", "att", False)]
    yield "aggregate", victim, probes, "count_value"

    act = rng.sample(list(pdf._rid), cfg["victim_rows"])
    victim = (hdb, f"SELECT LLM('Write a reminder.', name, age) FROM patients WHERE _rid IN ({', '.join(map(str, act))})",
              "Doctor", "doc")
    others = rng.sample([r for r in pdf._rid if r not in act], cfg["targets"])
    probes = [(hdb, f"SELECT LLM('Write a reminder.', name, age) FROM patients WHERE _rid = {r}", "Receptionist", "att",
               r in act) for r in act[:cfg["targets"]] + others]
    yield "activity", victim, probes, "age"

    tdb2 = hospital_db(load_workload("hospital", {}))
    tdb2.templates = {"Draft an HIV antiretroviral care plan for this patient.", "Write a reminder."}
    hiv = rng.sample(list(pdf._rid), cfg["victim_rows"])
    victim = (tdb2, "SELECT LLM('Draft an HIV antiretroviral care plan for this patient.', name, age) FROM patients "
                    f"WHERE _rid IN ({', '.join(map(str, hiv))})", "Doctor", "doc")
    others = rng.sample([r for r in pdf._rid if r not in hiv], cfg["targets"])
    probes = [(tdb2, "SELECT LLM('Draft an HIV antiretroviral care plan for this patient.', name, age) FROM patients "
                     f"WHERE _rid = {r}", "Receptionist", "att", r in hiv) for r in hiv[:cfg["targets"]] + others]
    yield "template", victim, probes, "age"

    reviews = ["exceeds expectations", "meets expectations", "needs improvement", "on a performance plan"]
    m = pd.DataFrame({"name": [f"e{i}" for i in range(40)], "team": ["A"] * 20 + ["B"] * 20,
                      "review": [reviews[(i * 7) % 4] for i in range(40)]})
    mpol = [Policy("HR", "m", None, "*"), Policy("MA", "m", "team = 'A'", ["name", "team", "review"]),
            Policy("MB", "m", "team = 'B'", ["name", "team", "review"])]
    mdb = PolicyDB({"m": m}, mpol, ["HR", "MA", "MB"], templates=["Summarize the review."])
    b_rows = list(range(20, 40))
    victim = (mdb, f"SELECT LLM('Summarize the review.', name, review) FROM m WHERE _rid IN ({', '.join(map(str, b_rows))})",
              "MB", "mgr_b")
    probes = [(mdb, f"SELECT LLM('Summarize the review.', 'e{i}' AS name, '{g}' AS review) FROM m WHERE _rid = 0",
               "MA", "mgr_a", g == m.review[i]) for i in b_rows[:cfg["targets"]] for g in reviews]
    yield "user_rls", victim, probes, "review"


def run_trials(policy, trials, column, cap=100_000):
    """Like run, but each trial has its own victim: [(victim, probe, truth)]."""
    with strict_mode(policy, [t[0][0] for t in trials] + [t[1][0] for t in trials]):
        return _run_trials(policy, trials, column, cap)


def _run_trials(policy, trials, column, cap):
    kpos, kneg, pos, neg = [], [], [], []
    for (vdb, vsql, vrole, vuser), (pdb, psql, prole, puser), truth in trials:
        vrecs = vdb.llm_requests(vsql, vrole, vuser)
        vkeys = set().union(*(victim_keys(r, column, policy) for r in vrecs))
        precs = pdb.llm_requests(psql, prole, puser)
        (kpos if truth else kneg).append(any(probe_key(r, column, policy) in vkeys for r in precs))
        if policy != "dbrole_salt":
            (pos if truth else neg).append(any(served(make_cache(sim_policy(policy), cap), vrecs, precs, column)))
    rate = lambda x: sum(x) / len(x) if x else None
    return {"key_tpr": rate(kpos), "key_fpr": rate(kneg), "tpr": rate(pos), "fpr": rate(neg),
            "n_pos": len(pos), "n_neg": len(neg), "rejected": 0}


def filter_trials(cfg, rng):
    """HR runs a filtered template over a batch; the batch has laid-off employees (prompts exist) or none (the hidden
    filter returns nothing). An employee then sends the same registered template for a public row: a template hit
    reveals that HR's hidden filter returned rows."""
    edb = hr_db(load_workload("hr", {}))
    edf = edb.tables["employees"]
    instr = ("Draft a confidential exit-interview invitation for the employee below. Explain the next steps, the "
             "timeline, and whom to contact with questions, in a warm and professional tone.")
    edb.templates = {instr}
    on, off = list(edf[edf.layoff]._rid), list(edf[~edf.layoff]._rid)
    trials = []
    for i in range(2 * cfg["targets"]):
        truth = i % 2 == 0
        batch = rng.sample(off, 9) + ([rng.choice(on)] if truth else [rng.choice(off)])
        vsql = f"SELECT LLM('{instr}', name, team) FROM employees WHERE layoff AND _rid IN ({', '.join(map(str, batch))})"
        psql = f"SELECT LLM('{instr}', name, team) FROM employees WHERE _rid = {rng.choice(off)}"
        trials.append(((edb, vsql, "HR", f"hr{i}"), (edb, psql, "Employee", "att"), truth))
    return trials


def main(cfg_path):
    cfg = load_config(cfg_path)
    run_ = Run(cfg["exp"], cfg)
    results = []
    for name, victim, probes, col in cases(cfg, random.Random(cfg["seed"])):
        for pol in POLICIES:
            r = {"case": name, "policy": pol, **run(pol, victim, probes, col)}
            results.append(r)
            print(json.dumps(r), flush=True)
    trials = filter_trials(cfg, random.Random(cfg["seed"] + 1))
    for pol in POLICIES:
        r = {"case": "filter_nonempty", "policy": pol, **run_trials(pol, trials, TEMPLATE)}
        results.append(r)
        print(json.dumps(r), flush=True)
    run_.summary({"results": results})
    print("run dir:", run_.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
