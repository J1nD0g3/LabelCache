import argparse
import json

import pandas as pd

from pacache.client.runlog import ROOT, Run, load_config
from pacache.policy.engine import Policy, PolicyDB
from pacache.workload.common import PREAMBLE, generate, trace_stats, write_trace
from pacache.workload.hospital import FLAG_TERMS
from pacache.workload.make_trace import load_workload

HOSPITAL_FILTERS = {"reminder_flagged": "regexp_matches(lower(notes), '" + "|".join(FLAG_TERMS) + "')"}
HR_FILTERS = {"exit_interview": "layoff"}


def hospital_db(wl) -> PolicyDB:
    df = pd.DataFrame(wl.rows)
    cols = [c for c in df.columns if not c.startswith("_")]
    pol = [Policy(r, "patients", None, sorted(c for c in cols if r in wl.column_labels[c])) for r in wl.roles]
    return PolicyDB({"patients": df.drop(columns=["_idx"]).assign(_rid=df["_idx"])}, pol, wl.roles,
                    templates=[t.instruction for t in wl.templates])


def hr_db(wl) -> PolicyDB:
    df = pd.DataFrame(wl.rows)
    cols = [c for c in df.columns if not c.startswith("_")]
    pol = []
    for r in wl.roles:
        pred = None
        if r.startswith("Manager_"):
            team = next(x["team"] for x in wl.rows if f"Manager_{x['team'].replace('&', '')}" == r)
            pred = f"team = '{team}'"
        pol.append(Policy(r, "employees", pred, sorted(c for c in cols if r in wl.column_labels[c])))
    return PolicyDB({"employees": df.drop(columns=["_idx"]).assign(_rid=df["_idx"])}, pol, wl.roles,
                    templates=[t.instruction for t in wl.templates])


def column_db(wl, table: str) -> PolicyDB:
    """Column grants only (Liu et al.'s tables have no row policies)."""
    df = pd.DataFrame(wl.rows)
    cols = [c for c in df.columns if not c.startswith("_")]
    pol = [Policy(r, table, None, sorted(c for c in cols if r in wl.column_labels[c])) for r in wl.roles]
    return PolicyDB({table: df.drop(columns=["_idx"]).assign(_rid=df["_idx"])}, pol, wl.roles,
                    templates=[t.instruction for t in wl.templates])


def c1_setup(name: str, wl):
    if name == "hospital":
        return hospital_db(wl), "patients", HOSPITAL_FILTERS
    if name == "hr":
        return hr_db(wl), "employees", HR_FILTERS
    table = name.removeprefix("liu_")
    return column_db(wl, table), table, {}


def c1_queries(name: str, gen: dict, strict: bool = False):
    """The T03 trace's queries as SQL: (db, wl, [(qid, sql, role, user, template, row ids in layout order)])."""
    wl = load_workload(name, {})
    db, table, filters = c1_setup(name, wl)
    db.activity = "strict" if strict else gen.get("activity", "open")
    base = generate(wl, **gen)
    idx = {r["_id"]: r["_idx"] for r in wl.rows}
    tpl_by = {t.name: t for t in wl.templates}
    queries = {}
    for rec in base:
        queries.setdefault(rec["query_id"], []).append(rec)
    out = []
    for qid, recs in queries.items():
        tpl, role, user = tpl_by[recs[0]["template"]], recs[0]["role"], recs[0]["user"]
        rids = [idx[r["row_id"]] for r in recs]
        cols = ", ".join(s["column"] for s in recs[0]["spans"] if s["kind"] == "data")  # the layout's column order
        text = tpl.instruction
        ctx = next(s["text"] for s in recs[0]["spans"] if s["kind"] == "instruction")[len(PREAMBLE):]
        if ctx.rstrip() != tpl.instruction.rstrip():  # shared worked examples are part of the registered template
            text = ctx
            if db.templates is not None:
                db.templates.add(text)
        instr = text.replace("'", "''")
        where = f"_rid IN ({', '.join(map(str, rids))})"
        if tpl.name in filters:
            where += f" AND {filters[tpl.name]}"
        sql = f"SELECT LLM('{instr}', {cols}) FROM {table} WHERE {where}"
        if recs[0].get("registered"):  # a job the administrator scheduled: its whole query is registered
            db.registered_queries.add(db.normalize(sql))
        out.append((qid, sql, role, user, tpl.name, [r["row_id"] for r in recs], bool(recs[0].get("registered"))))
    return db, wl, table, out, base


def c1_label(db, wl, table, qid, sql, role, user, template, row_ids, registered=False) -> list[dict]:
    """Run C1 on one query; records in the layout's row order."""
    got = {}
    for r in db.llm_requests(sql, role, user, scheduled=registered):
        rid = r["row_id"][table][0]
        r.update({"query_id": qid, "template": template, "row_id": wl.rows[rid]["_id"], "sql": sql,
                  **({"registered": True} if registered else {})})
        got[r["row_id"]] = r
    return [got[x] for x in row_ids if x in got]


def c1_trace(name: str, gen: dict, strict: bool = False) -> list[dict]:
    """Same users, templates, and rows as the T03 trace, but every label comes from C1 on SQL."""
    db, wl, table, queries, base = c1_queries(name, gen, strict)
    out = {}
    for q in queries:
        for r in c1_label(db, wl, table, *q):
            out[(r["query_id"], r["row_id"])] = r
    return [out[(rec["query_id"], rec["row_id"])] for rec in base]


def compare(a: list[dict], b: list[dict]) -> dict:
    same_text = sum("".join(s["text"] for s in x["spans"]) == "".join(s["text"] for s in y["spans"]) for x, y in zip(a, b))
    same_lab = sum([s["label"] for s in x["spans"]] == [s["label"] for s in y["spans"]] for x, y in zip(a, b))
    return {"requests": len(a), "same_text": same_text, "same_labels": same_lab}


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    out = {}
    for w in cfg["workloads"]:
        wl = load_workload(w["name"], {})
        rule = generate(wl, **w["gen"])
        c1 = c1_trace(w["name"], w["gen"])
        tag = "_".join(f"{k}{v}" for k, v in sorted(w["gen"].items()))
        path = ROOT / "data" / "traces" / f"c1_{w['name']}_{tag}.jsonl"
        write_trace(c1, path)
        out[w["name"]] = {**compare(rule, c1), **{k: v for k, v in trace_stats(c1).items() if k != "data_span_labels"},
                          "trace": str(path.relative_to(ROOT))}
        print(w["name"], json.dumps(out[w["name"]]))
    run.summary(out)
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
