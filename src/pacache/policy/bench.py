"""E14: database-side cost of C1 (parse, rewrite, label every span) per query, by rows per query."""
import argparse
import json
import random
import statistics
import time

from pacache.client.runlog import Run, load_config
from pacache.policy.workloads import HR_FILTERS, hospital_db, hr_db
from pacache.workload.make_trace import load_workload


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    dbs = {"hospital": (hospital_db(load_workload("hospital", {})), "patients", "Doctor",
                        "SELECT LLM('Summarize the patient', name, age, notes) FROM patients WHERE _rid IN ({rids})"),
           "hr": (hr_db(load_workload("hr", {})), "employees", "HR",
                  "SELECT LLM('Draft an exit interview', name, team) FROM employees WHERE _rid IN ({rids}) AND "
                  + HR_FILTERS["exit_interview"])}
    results = []
    for name, (db, table, role, tpl) in dbs.items():
        pool = list(db.tables[table]._rid)
        for n in cfg["rows"]:
            rids = random.Random(0).sample(pool, min(n, len(pool)))
            sql = tpl.format(rids=", ".join(map(str, rids)))
            times, out = [], []
            for _ in range(cfg["reps"]):
                t0 = time.perf_counter()
                out = db.llm_requests(sql, role, "u")
                times.append(time.perf_counter() - t0)
            ms = 1000 * statistics.median(times)
            r = {"db": name, "rows": len(rids), "prompts": len(out), "ms_per_query": ms,
                 "us_per_prompt": 1000 * ms / max(1, len(out))}
            results.append(r)
            print(json.dumps(r), flush=True)
    run.summary({"results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
