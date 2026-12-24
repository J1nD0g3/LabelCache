"""Property-based check of C1 over two tables with different random policies.

Like fuzz.py, but every case has two tables, t and s (s.tid refers to t's row id), each role has its own random
readable columns and row predicate on each table, and the random query joins them (on the id or on a value, in
either order, with filters in ON or WHERE and an optional GROUP BY). Perturbations change, per table, everything
the observing role may not see. Same two properties: the issuer's role is in every prefix label of its own prompts,
and what each role can hit does not change when data it may not see changes.
"""
import argparse
import json
import random

import duckdb
import pandas as pd

from pacache.client.runlog import Run, load_config
from pacache.policy.engine import Policy, PolicyDB, PolicyError
from pacache.policy.fuzz import _prefix_labels, observable, requests_or_none

DOM = {"t": {"a": ["x", "y", "z"], "c": [1, 2, 3, 4], "d": [True, False]},
       "s": {"tid": list(range(8)), "e": ["m", "n"], "f": [1, 2, 3]}}
ROLES = ["R1", "R2", "R3"]
OWNER = {c: t for t, cols in DOM.items() for c in cols}


def lit(v):
    return str(v).upper() if isinstance(v, bool) else str(v) if isinstance(v, int) else f"'{v}'"


def rand_pred(rng, cols, qualify=False):
    c = rng.choice(cols)
    v = rng.choice(DOM[OWNER[c]][c])
    q = f"{OWNER[c]}.{c}" if qualify else c
    if isinstance(v, bool):
        return q if v else f"NOT {q}"
    return f"{q} <= {v}" if isinstance(v, int) else f"{q} = {lit(v)}"


def failing(rng, cols):
    """A qualified expression that fails to evaluate for one value of a readable column."""
    c = rng.choice(cols)
    return f"CAST(CASE WHEN {OWNER[c]}.{c} = {lit(rng.choice(DOM[OWNER[c]][c]))} THEN 'x' ELSE '1' END AS INTEGER)"


def user_pred(rng, cols):
    """A predicate in ON or WHERE; some fail for a value and must never run on rows the issuer may not see."""
    return f"{failing(rng, cols)} = 1" if rng.random() < 0.3 else rand_pred(rng, cols, qualify=True)


def rand_policies(rng):
    pols = []
    for r in ROLES:
        for t, dom in DOM.items():
            cols = sorted(rng.sample(list(dom), rng.randint(1, len(dom))))
            pols.append(Policy(r, t, rand_pred(rng, list(dom)) if rng.random() < 0.5 else None, cols))
    return pols


def rand_item(rng, col):
    q = f"{OWNER[col]}.{col}"
    k = rng.random()
    if k < 0.6:
        return q
    if k < 0.75:
        return f"{q} AS v_{col}"
    v = rng.choice(DOM[OWNER[col]][col])
    if k < 0.9:  # fails for some values, and a failed query sends nothing
        return f"CAST(CASE WHEN {q} = {lit(v)} THEN 'x' ELSE '1' END AS INTEGER) AS err_{col}"
    return f"CASE WHEN {q} = {lit(v)} THEN 'match' ELSE 'other' END AS case_{col}"


def rand_query(rng, readable):
    """readable: the issuer's readable columns of both tables (names are unique across tables)."""
    if "tid" in readable:
        on = "t._rid = s.tid"
    elif "c" in readable and "f" in readable:
        on = "t.c = s.f"
    else:
        return None
    if rng.random() < 0.4:
        on += f" AND {user_pred(rng, readable)}"
    src = "t JOIN s" if rng.random() < 0.5 else "s JOIN t"
    where = f" WHERE {user_pred(rng, readable)}" if rng.random() < 0.6 else ""
    if rng.random() < 0.3:
        g = rng.choice(readable)
        num = [c for c in ("c", "f") if c in readable]
        agg = f"AVG({OWNER[num[0]]}.{num[0]})" if num and rng.random() < 0.5 else "COUNT(*)"
        if rng.random() < 0.3:  # a computed key that fails for some values
            k = failing(rng, [g])
            if rng.random() < 0.5:  # the key need not be an argument: it still decides whether the query fails
                return f"SELECT LLM('Summarize the group.', {agg}) FROM {src} ON {on}{where} GROUP BY {k}"
            return f"SELECT LLM('Summarize the group.', {k} AS gk, {agg}) FROM {src} ON {on}{where} GROUP BY {k}"
        return f"SELECT LLM('Summarize the group.', {OWNER[g]}.{g}, {agg}) FROM {src} ON {on}{where} GROUP BY {OWNER[g]}.{g}"
    proj = rng.sample(readable, rng.randint(1, min(3, len(readable))))
    return f"SELECT LLM('Summarize the row.', {', '.join(rand_item(rng, c) for c in proj)}) FROM {src} ON {on}{where}"


def rand_tables(rng):
    out = {}
    for name, n in (("t", rng.randint(4, 8)), ("s", rng.randint(4, 10))):
        df = pd.DataFrame({c: [rng.choice(v) for _ in range(n)] for c, v in DOM[name].items()})
        df.insert(0, "_rid", range(n))
        out[name] = df
    return out


def perturb_table(df, dom, pol, rng):
    """Change, in one table, what the role of `pol` may not see: unreadable cells of its visible rows, and the
    rows outside its row predicate (which may change, disappear, or appear, keeping the predicate's columns)."""
    allowed = set(pol.allowed_columns)
    pred_cols = {c for c in dom if pol.row_predicate and c in pol.row_predicate}
    if pol.row_predicate:
        vis = set(duckdb.query_df(df, "x", f"SELECT _rid FROM x WHERE {pol.row_predicate}").df()._rid)
    else:
        vis = set(df._rid)
    visible, other = [], []
    for _, r in df.iterrows():
        r = dict(r)
        if r["_rid"] in vis:
            for c in dom:
                if c not in allowed and c not in pred_cols:
                    r[c] = rng.choice(dom[c])
            visible.append(r)
        elif rng.random() < 0.7:
            for c in dom:
                if c not in pred_cols:
                    r[c] = rng.choice(dom[c])
            other.append(r)
    hidden = [dict(r) for _, r in df.iterrows() if r["_rid"] not in vis]
    for _ in range(rng.randint(0, 2)):
        if hidden:
            r = dict(rng.choice(hidden))
            for c in dom:
                if c not in pred_cols:
                    r[c] = rng.choice(dom[c])
            other.append(r)
    out = pd.DataFrame(visible + other, columns=df.columns)
    out["_rid"] = [r["_rid"] for r in visible] + list(range(10_000, 10_000 + len(other)))
    return out.astype(df.dtypes.to_dict())


def perturb(tables, pols, role, rng):
    p = {(x.role, x.table): x for x in pols}
    return {t: perturb_table(df, DOM[t], p[(role, t)], rng) for t, df in tables.items()}


def column_only(records, db):
    out = []
    for r in records:
        spans = [dict(s, label=sorted(db.col_label(OWNER[s["column"]], s["column"]) if s.get("column") in OWNER
                                       else frozenset(db.roles))) for s in r["spans"]]
        out.append(dict(r, spans=spans))
    return out


def run_case(seed, perturbations, mutants=frozenset()):
    rng = random.Random(seed)
    pols = rand_policies(rng)
    issuer = rng.choice(ROLES)
    readable = sorted(c for x in pols if x.role == issuer for c in x.allowed_columns)
    sql = rand_query(rng, readable)
    tables = rand_tables(rng)
    if sql is None:
        return {"seed": seed, "skipped": "no join key the issuer may read"}
    strict = rng.random() < 0.25
    db = PolicyDB(tables, pols, ROLES, templates=None, strict_selection=strict)
    db.mutants = frozenset(mutants)
    try:
        recs = db.llm_requests(sql, issuer, "u")
    except PolicyError as e:
        return {"seed": seed, "sql": sql, "skipped": str(e)}
    except Exception:
        recs = []  # the query failed at run time: no prompt is sent
    premise = all(issuer in lab for r in recs for lab in _prefix_labels(r))
    res = {"seed": seed, "sql": sql, "issuer": issuer, "strict": strict, "premise_ok": premise, "prompts": len(recs),
           "fallbacks": sum(r["fallback"] for r in recs)}
    for kind in ("c1",) if mutants else ("c1", "columns_only"):
        base = recs if kind == "c1" else column_only(recs, db)
        bad = 0
        for role in ROLES:
            o = observable(base, role)
            for k in range(perturbations):
                adb = PolicyDB(perturb(tables, pols, role, random.Random(seed * 1000 + k)), pols, ROLES, templates=None,
                               strict_selection=strict)
                adb.mutants = frozenset(mutants)
                alt = requests_or_none(adb, sql, issuer)
                if kind == "columns_only":
                    alt = column_only(alt, db)
                bad += observable(alt, role) != o
        res[f"{kind}_violations"] = bad
    return res


def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 2)) as ex:
        results = list(ex.map(partial(run_case, perturbations=cfg["perturbations"]), range(cfg["cases"])))
    done = [r for r in results if "skipped" not in r]
    summary = {"cases": len(results), "checked": len(done), "skipped": len(results) - len(done),
               "nonempty": sum(r["prompts"] > 0 for r in done),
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
