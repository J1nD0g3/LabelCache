"""Check that C1's labels are conservative, by noninterference.

What the cache lets role r observe is the set of prompt prefixes whose label contains r. That set must be a
function of what r may read. We rerun each query on databases in which every cell r may not read is replaced by
random data (rows r may not see keep their row-predicate columns, so r's view is unchanged) and require the set
to come out identical. A labeling that ignores implicit flow (column labels only) is checked the same way, to show that the
test catches unsound labels.
"""
import argparse
import json
import random

import pandas as pd

from pacache.client.runlog import Run, load_config
from pacache.policy.engine import PolicyDB
from pacache.policy.workloads import HOSPITAL_FILTERS, hospital_db, hr_db
from pacache.workload.make_trace import load_workload


def perturb(db: PolicyDB, role: str, rng: random.Random) -> PolicyDB:
    tables = {}
    for name, df in db.tables.items():
        df = df.copy()
        p = db.pol.get((role, name))
        allowed = db.allowed(role, name)
        visible = set(db.con.execute(f"SELECT _rid FROM {name} WHERE {p.row_predicate}").fetchdf()._rid) \
            if p is not None and p.row_predicate else (set(df._rid) if p is not None else set())
        pred_cols = set()
        if p is not None and p.row_predicate:
            pred_cols = {c for c in df.columns if c in p.row_predicate}
        rids = df["_rid"].astype(int)
        vis = rids.isin(visible)
        for col in df.columns:
            if col == "_rid":
                continue
            # Cells the role may not read; rows it may not see keep their row-predicate columns.
            mask = ~(vis & (col in allowed)) & ~(~vis & (col in pred_cols))
            n = int(mask.sum())
            if not n:
                continue
            dt = df[col].dtype
            if pd.api.types.is_bool_dtype(dt):
                vals = [rng.random() < 0.5 for _ in range(n)]
            elif pd.api.types.is_integer_dtype(dt):
                vals = [rng.randint(0, 200000) for _ in range(n)]
            elif pd.api.types.is_float_dtype(dt):
                vals = [float(rng.randint(0, 200000)) for _ in range(n)]
            else:
                vals = [f"x{rng.randrange(10**9)} " + rng.choice(["smoking", "alcohol", "none", "flu"]) for _ in range(n)]
            df.loc[mask, col] = vals
        tables[name] = df
    pols = list(db.pol.values())
    return PolicyDB(tables, pols, db.roles, templates=db.templates, activity=db.activity)


def visible_prefixes(records: list[dict], role: str) -> set:
    """What the cache lets `role` observe: every span-level prompt prefix whose label contains the role."""
    out = set()
    for r in records:
        text, lab = "", None
        for s in r["spans"]:
            text += s["text"]
            lab = set(s["label"]) if lab is None else lab & set(s["label"])
            if role in lab:
                out.add(text)
    return out


def naive(records: list[dict], db: PolicyDB, table: str) -> list[dict]:
    """Column labels only: no row labels, no implicit flow from filters, no aggregate contributions."""
    out = []
    for r in records:
        spans = []
        for s in r["spans"]:
            if s["kind"] == "data" and s.get("column") in db.tables[table].columns:
                s = dict(s, label=sorted(db.col_label(table, s["column"])))
            else:
                s = dict(s, label=sorted(db.roles))
            spans.append(s)
        out.append(dict(r, spans=spans))
    return out


def check(db: PolicyDB, sql: str, role: str, table: str, seeds: int) -> dict:
    base = db.llm_requests(sql, role, "u")
    res = {}
    for kind, recs in (("c1", base), ("naive", naive(base, db, table))):
        checks = viol = 0
        examples = []
        for r in db.roles:
            orig = visible_prefixes(recs, r)
            for seed in range(seeds):
                alt_recs = perturb(db, r, random.Random(seed)).llm_requests(sql, role, "u")
                if kind == "naive":
                    alt_recs = naive(alt_recs, db, table)
                alt = visible_prefixes(alt_recs, r)
                checks += len(orig | alt)
                diff = orig ^ alt
                viol += len(diff)
                for d in list(diff)[:max(0, 3 - len(examples))]:
                    examples.append({"reader": r, "prefix_end": d[-60:], "in_original": d in orig})
        res[kind] = {"checks": checks, "violations": viol, "examples": examples}
    return res


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    results = []
    dbs = {"hospital": (hospital_db(load_workload("hospital", {})), "patients"),
           "hr": (hr_db(load_workload("hr", {})), "employees")}
    for d, _ in dbs.values():
        d.templates = None  # treat every instruction as registered: the broadest labels, so the strongest test
    for q in cfg["queries"]:
        db, table = dbs[q["db"]]
        rng = random.Random(q.get("seed", 0))
        rids = rng.sample(list(db.tables[table]._rid), q.get("rows", 30))
        sql = q["sql"].format(rids=", ".join(map(str, rids)), flag=HOSPITAL_FILTERS["reminder_flagged"])
        r = {"name": q["name"], "db": q["db"], "role": q["role"], **check(db, sql, q["role"], table, cfg["seeds"])}
        results.append(r)
        print(json.dumps({k: v for k, v in r.items()}), flush=True)
        run.summary({"results": results})
    run.summary({"results": results, "c1_violations": sum(r["c1"]["violations"] for r in results),
                 "naive_violations": sum(r["naive"]["violations"] for r in results)})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
