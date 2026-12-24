"""E17: what C1's strict mode costs. Strict mode labels every predicate the issuer wrote (here, the hand-picked row ids
of each batch) with the issuer's role; compare reuse with the default labels on the same Hospital and HR traces."""
import argparse
import json

from pacache.client.runlog import Run, load_config
from pacache.policy.workloads import c1_trace
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import simulate
from pacache.sim.run_sim import to_requests


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    results = []
    for w in cfg["workloads"]:
        for seed in cfg["seeds"]:
            gen = {**w["gen"], "seed": seed}
            default, strict = (to_requests(c1_trace(w["name"], gen, strict=s)) for s in (False, True))
            cap = unique_blocks(default)  # KV memory = working set
            row = {"workload": w["name"], "seed": seed, "capacity_blocks": cap}
            for pol in cfg["policies"]:
                row[pol] = simulate(default, pol, cap)["saved_frac"]
            row["label_key_strict"] = simulate(strict, "label_key", cap)["saved_frac"]
            results.append(row)
            print(json.dumps(row), flush=True)
    run.summary({"results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
