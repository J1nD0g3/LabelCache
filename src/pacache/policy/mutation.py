"""E22: mutation testing of the C1 checks. Switch off one labeling rule at a time and rerun the noninterference
fuzzer on the same cases; a rule the fuzzer needs is one whose removal makes some case fail."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from pacache.client.runlog import Run, load_config
import importlib


def main(cfg_path):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    out = {}
    run_case = importlib.import_module(f"pacache.policy.{cfg.get('fuzzer', 'fuzz')}").run_case  # fuzz2: two tables
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 24)) as ex:
        for mutant in [None] + cfg["mutants"]:
            ms = frozenset() if mutant is None else frozenset({mutant})
            res = list(ex.map(partial(run_case, perturbations=cfg["perturbations"], mutants=ms), range(cfg["cases"])))
            done = [r for r in res if "skipped" not in r]
            bad = [r for r in done if r["c1_violations"] or not r["premise_ok"]]
            out[mutant or "none"] = {"checked": len(done), "failing_cases": len(bad),
                                     "examples": [r["sql"] for r in bad[:3]]}
            print(mutant, json.dumps(out[mutant or "none"]), flush=True)
            run.summary({"results": out})
    out["killed"] = sum(v["failing_cases"] > 0 for k, v in out.items() if k != "none")
    out["mutants"] = len(cfg["mutants"])
    run.summary({"results": out})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
