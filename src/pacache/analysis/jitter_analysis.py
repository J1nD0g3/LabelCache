"""How much network jitter would hide the hit-timing signal? Adds synthetic per-request jitter to the measured
latencies of three existing runs and re-applies each attack's own decision rule. No new measurements.
vllm: E08 single-shot probes (control - probe > half the calibrated gap); sql: E28 through the database path;
full: A1 hit vs miss TTFT when the whole L-token prompt is reused (threshold at the midpoint of the medians)."""
import collections
import csv
import json
import statistics

import numpy as np

from pacache.analysis.common import ROOT, raw_records

SIGMAS = [0, 0.5, 1, 2, 5, 10, 20, 50, 100]
DRAWS = 50
OUT = ROOT / "figures" / "jitter.csv"


def noise(rng, kind, sigma, n):
    if sigma == 0:
        return np.zeros(n)
    if kind == "gauss":
        return rng.normal(0, sigma, n)
    return rng.exponential(sigma, n)  # one-sided queueing delay, std = sigma


def rates(fast, truth):
    return fast[truth].mean(), fast[~truth].mean()


def e08():
    """Rows: (scenario, policy, diff_ms, margin_ms, truth, target key)."""
    out = []
    for run in sorted((ROOT / "results" / "e08_attack_policies").glob("2*/summary.json")):
        margins = {(r["policy"], r["scenario"], r["target_seed"]): r["margin_ms"]
                   for r in json.loads(run.read_text())["results"]}
        for r in raw_records("e08_attack_policies", run.parent.name):
            k = (r["policy"], r["scenario"], r["target_seed"])
            if r["mode"] == "single_shot" and k in margins and r["policy"] in ("no_defense", "ours", "ours_alias"):
                out.append((r["scenario"], r["policy"], r["control_ms"], r["ttft_client_ms"], margins[k], r["truth"],
                            (run.parent.name, r["target_seed"], r["target"])))
    return out


def e28():
    runs = [p for p in sorted((ROOT / "results" / "e28_db_attack").glob("2*/summary.json"))
            if "ours_up" in (p.parent / "config.yaml").read_text() and "bg_qps" not in (p.parent / "config.yaml").read_text()]
    run = runs[-1]  # the run the paper reports (paper_numbers.py: last E28 run without background load)
    summ = json.loads(run.read_text())["results"]
    recs = raw_records("e28_db_attack", run.parent.name)
    out, i = [], 0
    for s in summ:  # the log is written in summary order: rep -> case -> policy -> probes
        n = s["n_pos"] + s["n_neg"]
        for k, r in enumerate(recs[i:i + n]):
            assert r["case"] == s["case"] and r["policy"] == s["policy"]
            out.append((s["case"], "ours" if s["policy"] == "ours_up" else s["policy"], r["control_ms"], r["probe_ms"],
                        s["gap_ms"] / 2, r["truth"], (s["rep"], k // 20)))
        i += n
    return out


def attack_rows(name, rows, rng, writer):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r[0], "ours" if r[1].startswith("ours") else r[1])].append(r)
    for (sc, pol), rs in sorted(groups.items()):
        ctl, prb, mar = (np.array([r[j] for r in rs]) for j in (2, 3, 4))
        truth = np.array([r[5] for r in rs])
        keys = [r[6] for r in rs]
        for kind in ("gauss", "exp"):
            for s in SIGMAS:
                tp, fp, top = [], [], []
                for _ in range(DRAWS if s else 1):
                    d = (ctl + noise(rng, kind, s, len(rs))) - (prb + noise(rng, kind, s, len(rs)))
                    a, b = rates(d > mar, truth)
                    tp.append(a), fp.append(b)
                    if sc == "diagnosis":  # right candidate = largest control - probe among a target's guesses
                        best = {}
                        for k, v, t in zip(keys, d, truth):
                            if k not in best or v > best[k][0]:
                                best[k] = (v, t)
                        top.append(np.mean([t for _, t in best.values()]))
                writer.writerow({"path": name, "case": sc, "policy": pol, "jitter": kind, "sigma_ms": s,
                                 "signal_ms": f"{2 * statistics.median(mar):.2f}", "n": len(rs),
                                 "tpr": f"{np.mean(tp):.3f}", "fpr": f"{np.mean(fp):.3f}",
                                 "advantage": f"{np.mean(tp) - np.mean(fp):.3f}",
                                 "top1": f"{np.mean(top):.3f}" if top else ""})


def full_reuse(rng, writer):
    run = sorted((ROOT / "results" / "a1_ttft").glob("2*"))[-1].name
    by = collections.defaultdict(list)
    for r in raw_records("a1_ttft", run):
        if r["f"] == 1.0:
            by[(r["L"], r["kind"])].append(r["ttft_client_ms"])
    for L in sorted({L for L, _ in by}):
        miss, hit = np.array(by[(L, "miss")]), np.array(by[(L, "probe")])
        for kind in ("gauss", "exp"):
            for s in SIGMAS:
                tp, fp = [], []
                for _ in range(DRAWS if s else 1):  # the attacker calibrates its threshold under the same jitter
                    h, m = hit + noise(rng, kind, s, len(hit)), miss + noise(rng, kind, s, len(miss))
                    thr = (np.median(h) + np.median(m)) / 2
                    tp.append((h < thr).mean())
                    fp.append((m < thr).mean())
                writer.writerow({"path": f"full_L{L}", "case": "hit_vs_miss", "policy": "no_defense", "jitter": kind,
                                 "sigma_ms": s, "signal_ms": f"{np.median(miss) - np.median(hit):.2f}",
                                 "n": len(hit) + len(miss), "tpr": f"{np.mean(tp):.3f}", "fpr": f"{np.mean(fp):.3f}",
                                 "advantage": f"{np.mean(tp) - np.mean(fp):.3f}", "top1": ""})


def main():
    rng = np.random.default_rng(0)
    vllm, sql = e08(), e28()  # read the raw logs before OUT is opened, so a missing one leaves it unchanged
    raw_records("a1_ttft", sorted((ROOT / "results" / "a1_ttft").glob("2*"))[-1].name)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["path", "case", "policy", "jitter", "sigma_ms", "signal_ms", "n", "tpr", "fpr",
                               "advantage", "top1"])
        w.writeheader()
        attack_rows("vllm", vllm, rng, w)
        attack_rows("sql", sql, rng, w)
        full_reuse(rng, w)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
