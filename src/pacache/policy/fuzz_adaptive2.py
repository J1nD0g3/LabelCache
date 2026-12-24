"""E33b: adaptive issuers over two tables, users holding several roles, choices that depend on what
the issuer observed in the cache, and administrator-scheduled queries.

Each case draws two tables (t, u) with random column grants and row predicates per role and table, and users (some
holding two roles). Round 1: each plan's user picks, from anything any of its roles may read in t or u, either the rows
of t to process or which of two registered templates to run over t. Round 2: a user picks a template by whether a
value appears in what its acting role can hit after round 1 (choices from cache observations). Some plans are
scheduled queries (fixed, open labels). For every role r, what r can hit after both rounds must not change when the
data r may not see changes in either table, with every choice recomputed. Mutants of the up rule must fail."""
import argparse
import json
import random

import duckdb
import pandas as pd

from pacache.client.runlog import Run, load_config
from pacache.policy.engine import Policy, PolicyDB, PolicyError
from pacache.policy.fuzz import COLS, ROLES, rand_pred, rand_table


def observable(records, role):
    """What another user acting as `role` can hit: prefixes whose label contains the role and is not keyed to one
    user (fail-closed prefixes carry a user: tag and are that user's alone)."""
    out = set()
    for r in records:
        text, lab = "", None
        for s in r["spans"]:
            text += s["text"]
            lab = set(s["label"]) if lab is None else lab & set(s["label"]) | {t for t in lab | set(s["label"])
                                                                               if t.startswith("user:")}
            if role in lab and not any(t.startswith("user:") for t in lab):
                out.add((text, tuple(sorted(lab))))
    return out

TABLES = ("t", "u")


def rand_policies(rng):
    pols = []
    for r in ROLES:
        for tb in TABLES:
            cols = sorted(rng.sample(list(COLS), rng.randint(1, len(COLS))))
            pols.append(Policy(r, tb, rand_pred(rng) if rng.random() < 0.5 else None, cols))
    return pols


def visible(df, pol):
    if not pol.row_predicate:
        return df
    con = duckdb.connect()
    con.register("x", df)
    keep = set(con.execute(f"SELECT _rid FROM x WHERE {pol.row_predicate}").fetchdf()._rid)
    return df[df._rid.isin(keep)]


def perturb(tables, by, role, rng):
    """Change what `role` may not see in every table: unreadable cells of its rows, and hidden rows."""
    out = {}
    for tb, df in tables.items():
        p = by[(role, tb)]
        vis = set(visible(df, p)._rid)
        fixed = set(p.allowed_columns) | {c for c in COLS if p.row_predicate and c in p.row_predicate}
        rows = []
        for _, r in df.iterrows():
            r = dict(r)
            if r["_rid"] in vis:
                rows.append({c: (v if c in fixed or c == "_rid" else rng.choice(COLS[c])) for c, v in r.items()})
            elif rng.random() < 0.7:
                rows.append({c: (v if c == "_rid" or (p.row_predicate and c in p.row_predicate) else rng.choice(COLS[c]))
                             for c, v in r.items()})
        hidden = [dict(r) for _, r in df.iterrows() if r["_rid"] not in vis]
        for i in range(rng.randint(0, 2)):
            if hidden:
                r = dict(rng.choice(hidden))
                r.update({c: rng.choice(COLS[c]) for c in COLS if not (p.row_predicate and c in p.row_predicate)})
                r["_rid"] = 20_000 + i
                rows.append(r)
        out[tb] = pd.DataFrame(rows, columns=df.columns) if rows else df.iloc[0:0]
    return out


def knows(tables, by, roles, tb, col, val):
    """Whether any row the user may see (as any of its roles allowed to read col) has col == val, and those rows."""
    hits = pd.concat([visible(tables[tb], by[(r, tb)]) for r in roles if col in by[(r, tb)].allowed_columns]
                     + [tables[tb].iloc[0:0]])
    return hits[hits[col] == val]


def run_round(tables, pols, users, plans, activity, mutants, prior):
    by = {(p.role, p.table): p for p in pols}
    sched_sql = lambda cols: f"SELECT LLM('Scheduled digest.', {', '.join(cols)}) FROM t"
    db = PolicyDB(tables, pols, ROLES, templates=None, activity=activity,
                  registered_queries=[sched_sql(p[6]) for p in plans if p[2] == "sched"],
                  user_roles=None if "multirole" in mutants else {u: rs for u, rs in users.items()})
    db.mutants = frozenset(m for m in mutants if m.startswith("up_"))
    recs = []
    for user, act, kind, tb, col, val, cols in plans:
        roles = users[user]
        if kind == "sched":
            sql, sched = sched_sql(cols), True
        else:
            sched = False
            proj = ", ".join(cols)
            if kind == "observe":
                seen = any(str(val) in text for text, _ in observable(prior, act))
                tpl = "Plan A." if seen else "Plan B."
                sql = f"SELECT LLM('{tpl}', {proj}) FROM t"
            else:
                m = knows(tables, by, roles, tb, col, val)
                if kind == "rows":
                    mine = visible(tables["t"], by[(act, "t")])._rid.tolist()  # rows the acting role may see
                    ids = [x for x in m._rid if x in mine] if tb == "t" else (mine[:2] if len(m) else [])
                    sql = f"SELECT LLM('Summarize.', {proj}) FROM t WHERE _rid IN ({', '.join(map(str, ids)) or '-1'})"
                else:
                    sql = f"SELECT LLM('{'Plan A.' if len(m) else 'Plan B.'}', {proj}) FROM t"
        try:
            recs += db.llm_requests(sql, act, user, scheduled=sched)
        except PolicyError:
            raise
        except Exception:
            pass
    return recs


def session(tables, pols, users, plans1, plans2, activity, mutants):
    r1 = run_round(tables, pols, users, plans1, activity, mutants, [])
    return r1 + run_round(tables, pols, users, plans2, activity, mutants, r1)


def chain_policies(rng):
    """Odd seeds: R1 sees all of R2's columns, but R2's rows of u are chosen by a column R1 may not read (and R1 may
    have its own predicate there), so only the row-predicate clauses of "above" keep R1 out of up(R2)."""
    c = rng.choice(list(COLS))
    rest = [x for x in COLS if x != c]
    r2t = sorted(rng.sample(list(COLS), rng.randint(1, len(COLS))))
    r2u = sorted(rng.sample(rest, rng.randint(1, len(rest))))
    v = rng.choice(COLS[c])
    pred = (f"{c}" if v else f"NOT {c}") if isinstance(v, bool) else f"{c} <= {v}" if isinstance(v, int) else f"{c} = '{v}'"
    r1u_pred = rand_pred(rng) if rng.random() < 0.5 else None
    return [Policy("R1", "t", None, sorted(COLS)), Policy("R1", "u", r1u_pred, rest),
            Policy("R2", "t", None, r2t), Policy("R2", "u", pred, r2u),
            Policy("R3", "t", None, sorted(rng.sample(list(COLS), 2))), Policy("R3", "u", None, sorted(COLS))]


def run_case(seed, perturbations, variants):
    rng = random.Random(seed)
    chain = seed % 2 == 1
    pols = chain_policies(rng) if chain else rand_policies(rng)
    by = {(p.role, p.table): p for p in pols}
    tables = {}
    for i, tb in enumerate(TABLES):
        df = rand_table(rng, rng.randint(4, 8))
        df.insert(0, "_rid", range(100 * i, 100 * i + len(df)))
        tables[tb] = df
    users = {f"u{i}": rng.sample(ROLES, 2 if rng.random() < 0.3 else 1) for i in range(3)}

    def plan(kinds):
        user = rng.choice(list(users))
        act = rng.choice(users[user])
        kind = rng.choice(kinds)
        tb = rng.choice(TABLES)
        col = rng.choice(sorted({c for r in users[user] for c in by[(r, tb)].allowed_columns}))
        readable = sorted(by[(act, "t")].allowed_columns)
        return (user, act, kind, tb, col, rng.choice(COLS[col]), sorted(rng.sample(readable, rng.randint(1, len(readable)))))
    plans1 = [plan(["rows", "template", "template", "sched"]) for _ in range(rng.randint(1, 3))]
    if chain:  # R2's choice from its rows of u
        users["u0"] = ["R2"]
        col = rng.choice(sorted(by[("R2", "u")].allowed_columns))
        readable = sorted(by[("R2", "t")].allowed_columns)
        plans1.insert(0, ("u0", "R2", rng.choice(["template", "rows"]), "u", col, rng.choice(COLS[col]), readable))
    plans2 = [plan(["observe"]) for _ in range(rng.randint(0, 2))]
    res = {"seed": seed, "chain": chain, "multirole": any(len(v) > 1 for v in users.values())}
    for name, activity, mutants in variants:
        base = session(tables, pols, users, plans1, plans2, activity, mutants)
        bad = 0
        for role in ROLES:
            o = observable(base, role)
            for k in range(perturbations):
                alt = session(perturb(tables, by, role, random.Random(seed * 1000 + k)), pols, users, plans1, plans2,
                              activity, mutants)
                bad += observable(alt, role) != o
        res[f"{name}_violations"] = bad
        res[f"{name}_prompts"] = len(base)
    return res


VARIANTS = [("up", "up", ()), ("open", "open", ()), ("multirole", "up", ("multirole",)),
            ("up_predcols", "up", ("up_predcols",)), ("up_anypred", "up", ("up_anypred",))]


def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 4)) as ex:
        results = list(ex.map(partial(run_case, perturbations=cfg["perturbations"], variants=VARIANTS),
                              range(cfg["cases"])))
    summary = {"cases": len(results), "with_prompts": sum(r["up_prompts"] > 0 for r in results),
               "multirole_cases": sum(r["multirole"] for r in results), "chain_cases": sum(r["chain"] for r in results)}
    for name, _, _ in VARIANTS:
        summary[f"{name}_violating_cases"] = sum(r[f"{name}_violations"] > 0 for r in results)
    print(json.dumps(summary))
    run.summary({**summary, "results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
