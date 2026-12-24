"""Property-based check of C1 over random policies and queries.

Each case draws a small table, three roles with random readable columns and random row predicates (which may
reference columns the role cannot read), and a random query in the supported fragment (projection, optional filter,
optional GROUP BY with COUNT/AVG) issued by a random role. Two properties:
  (a) the issuer's role is in every prefix label of its own prompts (the P1 premise), and
  (b) for every role r, the set of (prefix text, prefix label) pairs whose label contains r -- what r can hit under
      label-keyed caching -- does not change when the data r may not see changes: cells r may not read, and the
      presence of rows r may not see (rows outside r's row predicate keep the predicate's columns).
A labeling with column labels only is checked the same way to show the test's power.
"""
import argparse
import json
import random

import pandas as pd

from pacache.client.runlog import Run, load_config
from pacache.policy.engine import Policy, PolicyDB, PolicyError

COLS = {"a": ["x", "y", "z"], "b": ["p", "q"], "c": [1, 2, 3, 4], "d": [True, False]}
ROLES = ["R1", "R2", "R3"]


def rand_table(rng, n):
    return pd.DataFrame({c: [rng.choice(v) for _ in range(n)] for c, v in COLS.items()})


def rand_pred(rng):
    c = rng.choice(list(COLS))
    v = rng.choice(COLS[c])
    if isinstance(v, bool):
        return f"{c}" if v else f"NOT {c}"
    if isinstance(v, int):
        return f"{c} <= {v}"
    return f"{c} = '{v}'"


def rand_policies(rng):
    pols = []
    for r in ROLES:
        cols = sorted(rng.sample(list(COLS), rng.randint(1, len(COLS))))
        pred = rand_pred(rng) if rng.random() < 0.6 else None
        pols.append(Policy(r, "t", pred, cols))
    return pols


def rand_expr(rng, col, q=""):
    """A projected item over one readable column: itself, an alias, or an expression."""
    c = f"{q}{col}"
    kind = rng.random()
    if kind < 0.5:
        return c
    if kind < 0.65:
        return f"{c} AS {col}"
    if kind < 0.75:
        return f"{c} AS note_{col}"
    if kind < 0.9:
        v = rng.choice(COLS[col])
        lit = str(v).upper() if isinstance(v, bool) else v if isinstance(v, int) else f"'{v}'"
        if rng.random() < 0.6:  # fails for some values, and a failed query sends nothing
            return f"CAST(CASE WHEN {c} = {lit} THEN 'x' ELSE '1' END AS INTEGER) AS err_{col}"
        return f"CASE WHEN {c} = {lit} THEN 'match' ELSE 'other' END AS case_{col}"
    return f"{c} || '' AS cat_{col}" if col in ("a", "b") else f"{c} AS {col}"


def rand_query(rng, readable):
    proj = rng.sample(readable, rng.randint(1, len(readable)))
    if rng.random() < 0.25:
        # Self-join on the row id; the filter sits in the ON clause of the joined copy.
        pr = rand_pred_on(rng, readable, "t2.")
        on = f" AND {pr}" if rng.random() < 0.7 else ""
        items = ", ".join(rand_expr(rng, c, "t1.") for c in proj)
        return f"SELECT LLM('Summarize the row.', {items}) FROM t t1 JOIN t t2 ON t1._rid = t2._rid{on}"
    where = f" WHERE {rand_pred_on(rng, readable)}" if rng.random() < 0.6 else ""
    if rng.random() < 0.35:
        g = rng.choice(readable)
        agg = "COUNT(*)" if rng.random() < 0.5 or "c" not in readable else "AVG(c)"
        if rng.random() < 0.3:  # a computed key that fails for some values
            k = failing(rng, g)
            if rng.random() < 0.5:  # the key need not be an argument: it still decides whether the query fails
                return f"SELECT LLM('Summarize the group.', {agg}) FROM t{where} GROUP BY {k}"
            return f"SELECT LLM('Summarize the group.', {k} AS gk, {agg}) FROM t{where} GROUP BY {k}"
        return f"SELECT LLM('Summarize the group.', {g}, {agg}) FROM t{where} GROUP BY {g}"
    return f"SELECT LLM('Summarize the row.', {', '.join(rand_expr(rng, c) for c in proj)}) FROM t{where}"


def literal(v):
    return str(v).upper() if isinstance(v, bool) else str(v) if isinstance(v, int) else f"'{v}'"


def failing(rng, col, q=""):
    """An expression over a readable column that fails to evaluate for one of its values."""
    return f"CAST(CASE WHEN {q}{col} = {literal(rng.choice(COLS[col]))} THEN 'x' ELSE '1' END AS INTEGER)"


def rand_pred_on(rng, cols, q=""):
    """A predicate the issuer may write: a comparison on a readable column, or one that fails to
    evaluate for some value, which must never be evaluated on rows the issuer may not see."""
    if rng.random() < 0.3:
        return f"{failing(rng, rng.choice(cols), q)} = 1"
    for _ in range(20):
        p = rand_pred(rng)
        if p.split()[0] in cols or (p.startswith("NOT ") and p.split()[1] in cols):
            return f"NOT {q}{p[4:]}" if p.startswith("NOT ") else f"{q}{p}"
    return f"{q}{cols[0]} IS NOT NULL"


def observable(records, role):
    out = set()
    for r in records:
        text, lab = "", None
        for s in r["spans"]:
            text += s["text"]
            lab = set(s["label"]) if lab is None else lab & set(s["label"])
            if role in lab:
                out.add((text, tuple(sorted(lab))))
    return out


def column_only(records, db):
    out = []
    for r in records:
        spans = [dict(s, label=sorted(db.col_label("t", s["column"]) if s.get("column") in db.tables["t"] else
                                       frozenset(db.roles))) for s in r["spans"]]
        out.append(dict(r, spans=spans))
    return out


def perturb(df, pols, role, rng):
    """Change what `role` may not see: unreadable cells of visible rows, and the hidden rows themselves."""
    p = {x.role: x for x in pols}[role]
    allowed = set(p.allowed_columns)
    con_vis = PolicyDB({"t": df.drop(columns=["_rid"])}, pols, ROLES, templates=None)
    vis_rids = set(con_vis.con.execute(f"SELECT _rid FROM t WHERE {p.row_predicate}").fetchdf()._rid) \
        if p.row_predicate else set(range(len(df)))
    pred_cols = {c for c in COLS if p.row_predicate and c in p.row_predicate}
    rows = []
    for i, r in df.iterrows():
        r = dict(r)
        if i in vis_rids:
            for c in COLS:
                if c not in allowed and c not in pred_cols:  # the role's own predicate fixes which rows it sees
                    r[c] = rng.choice(COLS[c])
            rows.append(r)
        elif rng.random() < 0.7:  # a hidden row may disappear
            for c in COLS:
                if c not in pred_cols:
                    r[c] = rng.choice(COLS[c])
            rows.append(r)
    hidden = [dict(r) for i, r in df.iterrows() if i not in vis_rids]
    for _ in range(rng.randint(0, 2)):  # or new hidden rows may appear
        if hidden:
            r = dict(rng.choice(hidden))
            for c in COLS:
                if c not in pred_cols:
                    r[c] = rng.choice(COLS[c])
            rows.append(r)
    visible = [r for r in rows if r.get("_rid") in vis_rids]
    other = [r for r in rows if r.get("_rid") not in vis_rids]
    # Keep the visible rows' ids and order (the role sees them); hidden rows get fresh ids after them.
    out = pd.DataFrame(visible + other)
    out["_rid"] = [r["_rid"] for r in visible] + list(range(10_000, 10_000 + len(other)))
    return out


def make_db(tables, pols, mutants=frozenset(), strict=False):
    db = PolicyDB(tables, pols, ROLES, templates=None, strict_selection=strict)
    db.mutants = frozenset(mutants)
    return db


def requests_or_none(db, sql, issuer):
    """A query that fails at run time sends no prompt; that absence is itself observable."""
    try:
        return db.llm_requests(sql, issuer, "u")
    except PolicyError:
        raise
    except Exception:
        return []


def run_case(seed, perturbations, mutants=frozenset()):
    rng = random.Random(seed)
    pols = rand_policies(rng)
    issuer = rng.choice(ROLES)
    readable = sorted({x.role: x for x in pols}[issuer].allowed_columns)
    sql = rand_query(rng, readable)
    df = rand_table(rng, rng.randint(4, 10))
    df.insert(0, "_rid", range(len(df)))
    strict = rng.random() < 0.25  # strict mode too
    db = make_db({"t": df}, pols, mutants, strict)
    try:
        recs = db.llm_requests(sql, issuer, "u")
    except PolicyError as e:
        return {"seed": seed, "sql": sql, "skipped": str(e)}
    except Exception:
        recs = []  # the query failed at run time: no prompt is sent
    premise = all(issuer in lab for r in recs for lab in _prefix_labels(r))
    res = {"seed": seed, "sql": sql, "issuer": issuer, "strict": strict, "premise_ok": premise, "fallbacks": sum(r["fallback"] for r in recs)}
    kinds = (("c1", recs),) if mutants else (("c1", recs), ("columns_only", column_only(recs, db)))
    for kind, base in kinds:
        bad = 0
        for role in ROLES:
            o = observable(base, role)
            for k in range(perturbations):
                d2 = perturb(df, pols, role, random.Random(seed * 1000 + k))
                alt = requests_or_none(make_db({"t": d2}, pols, mutants, strict), sql, issuer)
                if kind == "columns_only":
                    alt = column_only(alt, db)
                bad += observable(alt, role) != o
        res[f"{kind}_violations"] = bad
    return res


def _prefix_labels(rec):
    lab = None
    for s in rec["spans"]:
        lab = set(s["label"]) if lab is None else lab & set(s["label"])
        yield lab


def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 8)) as ex:  # cases are independent
        results = list(ex.map(partial(run_case, perturbations=cfg["perturbations"]), range(cfg["cases"])))
    done = [r for r in results if "skipped" not in r]
    summary = {"cases": len(results), "checked": len(done), "skipped": len(results) - len(done),
               "premise_failures": sum(not r["premise_ok"] for r in done),
               "fallback_cases": sum(r["fallbacks"] > 0 for r in done),
               "c1_violating_cases": sum(r["c1_violations"] > 0 for r in done),
               "columns_only_violating_cases": sum(r["columns_only_violations"] > 0 for r in done)}
    print(json.dumps(summary))
    for r in done:
        if r["c1_violations"] or not r["premise_ok"]:
            print("C1 FAIL", json.dumps(r))
    run.summary({**summary, "results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
