"""E33: noninterference when issuers choose their queries from what they read (activity).

P1 with open labels assumes queries are public. Here each issuer's query is a function of the data in its own view:
it picks the rows whose value in a column it may read equals some value (an ID list, like a doctor processing the
patients it knows have a condition), or picks one of two registered templates depending on whether such a row
exists, over all rows (no predicate, so strict mode does not see a choice). For every role r, what r can hit (prefix
texts with labels containing r, over all issuers' prompts) must not change when the data r may not see changes, with
every issuer's choice recomputed on the changed data. Checked for open, strict, and up labels."""
import argparse
import json
import random

import pandas as pd

from pacache.client.runlog import Run, load_config
from pacache.policy.engine import PolicyDB, PolicyError
from pacache.policy.fuzz import COLS, ROLES, literal, observable, perturb, rand_policies, rand_table


def view(df, pol):
    db = PolicyDB({"t": df}, [pol], ROLES, templates=None)
    where = f" WHERE {pol.row_predicate}" if pol.row_predicate else ""
    rows = db.con.execute(f"SELECT _rid FROM t{where}").fetchdf()._rid.tolist()
    return df[df._rid.isin(rows)]


def choose(df, pol, plan):
    """The issuer's query, computed from its own view of df."""
    kind, col, val, cols = plan
    mine = view(df, pol)
    match = mine[mine[col] == val]
    proj = ", ".join(cols)
    if kind == "rows":
        ids = ", ".join(str(int(x)) for x in match._rid) or "-1"
        return f"SELECT LLM('Summarize the record.', {proj}) FROM t WHERE _rid IN ({ids})"
    tpl = "Draft plan A for the record." if len(match) else "Draft plan B for the record."
    return f"SELECT LLM('{tpl}', {proj}) FROM t"


def records(df, pols, plans, activity):
    if df.empty:
        df = pd.DataFrame({c: pd.Series(dtype=type(v[0])) for c, v in {"_rid": [0], **COLS}.items()})
    db = PolicyDB({"t": df}, pols, ROLES, templates=None, activity=activity)
    out = []
    for issuer, plan in plans:
        sql = choose(df, {p.role: p for p in pols}[issuer], plan)
        try:
            out += db.llm_requests(sql, issuer, issuer)
        except PolicyError:
            raise
        except Exception:
            pass
    return out


def run_case(seed, perturbations):
    rng = random.Random(seed)
    pols = rand_policies(rng)
    by = {p.role: p for p in pols}
    df = rand_table(rng, rng.randint(4, 10))
    df.insert(0, "_rid", range(len(df)))
    plans = []
    for _ in range(rng.randint(1, 2)):
        issuer = rng.choice(ROLES)
        readable = sorted(by[issuer].allowed_columns)
        col = rng.choice(readable)
        cols = sorted(rng.sample(readable, rng.randint(1, len(readable))))
        plans.append((issuer, (rng.choice(["rows", "template"]), col, rng.choice(COLS[col]), cols)))
    res = {"seed": seed, "plans": [[i, list(p)] for i, p in plans]}
    db0 = PolicyDB({"t": df}, pols, ROLES, templates=None)
    res["up_sets"] = {r: sorted(db0.up_roles(r)) for r in ROLES}
    for activity in ("open", "strict", "up"):
        base = records(df, pols, plans, activity)
        bad = 0
        for role in ROLES:
            o = observable(base, role)
            for k in range(perturbations):
                d2 = perturb(df, pols, role, random.Random(seed * 1000 + k))
                bad += observable(records(d2, pols, plans, activity), role) != o
        res[f"{activity}_violations"] = bad
        res[f"{activity}_prompts"] = len(base)
    return res


def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 8)) as ex:
        results = list(ex.map(partial(run_case, perturbations=cfg["perturbations"]), range(cfg["cases"])))
    summary = {"cases": len(results), "with_prompts": sum(r["open_prompts"] > 0 for r in results)}
    for a in ("open", "strict", "up"):
        summary[f"{a}_violating_cases"] = sum(r[f"{a}_violations"] > 0 for r in results)
    summary["cross_role_up_cases"] = sum(any(len(v) > 1 for v in r["up_sets"].values()) for r in results)
    print(json.dumps(summary))
    for r in results:
        if r["up_violations"]:
            print("UP FAIL", json.dumps(r))
    run.summary({**summary, "results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
