"""Write the figure data the paper figures need but no other analysis script exports (figures/paper_*.csv)."""
import numpy as np
import pandas as pd
from scipy import stats

from pacache.analysis.common import FIG, latest_run, load_requests


def final_runs(exp_dir) -> list:
    """Config paths of an experiment's runs; once runs on the final C3 exist (config c3: final), only those."""
    import yaml
    cfgs = sorted(exp_dir.glob("2*/config.yaml"))
    final = [c for c in cfgs if yaml.safe_load(c.read_text()).get("c3") == "final"]
    return final or cfgs


def timing_quantiles() -> None:
    """TTFT of ordinary misses, label-denied lookups, and hits. 2k: the client-prewarmed run that settled the
    2k question; 1k: the latest labeled run with 1k prompts (1k passed in every run)."""
    rows = []
    res = FIG.parent / "results"
    runs = [(e, c) for e in ("e12_timing", "e13_block64_timing") for c in final_runs(res / e)]
    if runs:
        # Client control in every condition, 1k and 2k, idle (bg 0) and with load (bg 1);
        # E13 repeats the idle run with 64-token blocks (tag b64).
        import yaml
        for exp_name, cfgp in runs:
            cfg = yaml.safe_load(cfgp.read_text())
            try:
                df = load_requests(exp_name, cfgp.parent.name)
            except EOFError:
                continue  # still running: the gzip log is not closed yet
            if df.empty:
                continue
            tag = "b64" if exp_name.startswith("e13") else str(cfg.get("bg_qps", 0))
            rows += [r + [tag] for r in _quantiles(df, f"{exp_name}/{cfgp.parent.name}")]
    else:
        sources = [("t09_timing_prewarm", latest_run("t09_timing_prewarm").name, 2048)]
        for d in sorted((FIG.parent / "results" / "t09_timing").iterdir(), reverse=True):
            df = load_requests("t09_timing", d.name)
            if 1024 in set(df.L):
                sources.insert(0, ("t09_timing", d.name, 1024))
                break
        for exp, run_id, L in sources:
            df = load_requests(exp, run_id)
            rows += [r + ["0"] for r in _quantiles(df[df.L == L], f"{exp}/{run_id}")]
    out = FIG / "paper_timing.csv"
    with open(out, "w") as f:
        f.write("L,kind,p5,p25,p50,p75,p95,n,ks_p_cold_vs_denied,run,diff_lo90,diff_hi90,auc,auc_hi95,"
                "srv_lo90,srv_hi90,srv_auc,bg\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    print("wrote", out)


def equivalence(cold, den, margin=0.5, n_boot=4000, seed=0) -> dict:
    """TOST-style equivalence of medians (90% bootstrap interval inside +-margin ms) and the AUC of the best
    single-threshold classifier separating denied from cold, with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    d = [np.median(rng.choice(den, len(den))) - np.median(rng.choice(cold, len(cold))) for _ in range(n_boot)]
    lo, hi = np.percentile(d, [5, 95])

    def auc(a, b):
        u = stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))
        return max(u, 1 - u)
    aucs = [auc(rng.choice(den, len(den)), rng.choice(cold, len(cold))) for _ in range(1000)]
    return {"diff_lo90": lo, "diff_hi90": hi, "equivalent": bool(-margin < lo and hi < margin), "margin_ms": margin,
            "auc": auc(den, cold), "auc_hi95": float(np.percentile(aucs, 97.5))}


def _quantiles(df, run) -> list:
    rows = []
    for L, g in df.groupby("L"):
        cold = g[g.kind == "cold"].ttft_client_ms.values
        eq = equivalence(cold, g[g.kind == "denied"].ttft_client_ms.values)
        srv = equivalence(g[g.kind == "cold"].ttft_server_ms.dropna().values,
                          g[g.kind == "denied"].ttft_server_ms.dropna().values)
        print(f"L={L} {run}: median diff 90% CI [{eq['diff_lo90']:+.2f}, {eq['diff_hi90']:+.2f}] ms, "
              f"equivalent within 0.5 ms: {eq['equivalent']}, AUC {eq['auc']:.3f} (95% hi {eq['auc_hi95']:.3f})")
        ks = stats.ks_2samp(cold, g[g.kind == "denied"].ttft_client_ms.values)
        for kind, x in g.groupby("kind"):
            q = np.percentile(x.ttft_client_ms.values, [5, 25, 50, 75, 95])
            rows.append([int(L), kind, *q, len(x), ks.pvalue, run, eq["diff_lo90"], eq["diff_hi90"], eq["auc"],
                         eq["auc_hi95"], srv["diff_lo90"], srv["diff_hi90"], srv["auc"]])
    return rows


def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def _cluster_ci(df, n_boot=4000, seed=0) -> tuple[float, float]:
    """95% bootstrap interval of TPR - FPR, resampling whole targets (run, seed, target)."""
    if df.empty:
        return float("nan"), float("nan")
    g = df.assign(pos=df.truth.astype(bool), hit=df.fast.astype(bool)).groupby(["run_id", "target_seed", "target"])
    c = np.array([[(x.pos & x.hit).sum(), x.pos.sum(), (~x.pos & x.hit).sum(), (~x.pos).sum()] for _, x in g])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(c), size=(n_boot, len(c)))
    s = c[idx].sum(axis=1)
    adv = s[:, 0] / np.maximum(s[:, 1], 1) - s[:, 2] / np.maximum(s[:, 3], 1)
    return float(np.percentile(adv, 2.5)), float(np.percentile(adv, 97.5))


def attack_table() -> None:
    """Single-shot attacks on vLLM per policy (E08, seeds pooled): TPR, FPR, advantage TPR-FPR with a Newcombe 95%
    interval, and how often the victim's block was actually served to the attacker. CacheSolidarity comes from the
    simulator (no vLLM implementation), first probe and later probes."""
    import json
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, 0, 0, 0.0])  # tp, npos, fp, nneg, served_pos
    runs = sorted((FIG.parent / "results" / "e08_attack_policies").glob("2*/summary.json"))
    # Ours with reader keys (ours_alias, the final patch) replaces the first version's runs once it exists.
    v2 = any(r["policy"] == "ours_alias" for p in runs for r in json.loads(p.read_text())["results"])
    rename = lambda pol: ("ours" if pol == "ours_alias" else None if pol == "ours" else pol) if v2 else pol
    for p in runs:
        for r in json.loads(p.read_text())["results"]:
            if r["mode"] != "single_shot" or rename(r["policy"]) is None:
                continue
            a = agg[(rename(r["policy"]), r["scenario"])]
            a[0] += round(r["tpr"] * r["n_pos"]); a[1] += r["n_pos"]
            a[2] += round(r["fpr"] * r["n_neg"]); a[3] += r["n_neg"]
            a[4] += r["true_hit_frac_pos"] * r["n_pos"]
    # Per-probe records, clustered by target: the false guesses about one target share its timing noise.
    probes = pd.concat([load_requests("e08_attack_policies", p.parent.name) for p in runs])
    probes = probes[probes["mode"] == "single_shot"]
    probes = probes.assign(policy=probes.policy.map(rename))
    probes = probes[probes.policy.notna()]
    rows = []
    for (pol, sc), (tp, npos, fp, nneg, served) in sorted(agg.items()):
        tpr, fpr = tp / npos, fp / nneg
        l1, u1 = _wilson(tp, npos)
        l2, u2 = _wilson(fp, nneg)
        lo = tpr - fpr - ((tpr - l1) ** 2 + (u2 - fpr) ** 2) ** 0.5
        hi = tpr - fpr + ((u1 - tpr) ** 2 + (fpr - l2) ** 2) ** 0.5
        clo, chi = _cluster_ci(probes[(probes.policy == pol) & (probes.scenario == sc)])
        rows.append([pol, sc, "vllm", tpr, fpr, tpr - fpr, lo, hi, served / npos, npos, nneg, clo, chi])
    sim = json.loads(sorted((FIG.parent / "results" / "t12_attack_sim").glob("2*/summary.json"))[-1].read_text())
    for r in sim["results"]:
        if r["policy"] == "solidarity" and r["mode"] in ("fresh", "sequential"):
            pol = "solidarity_first" if r["mode"] == "fresh" else "solidarity_later"
            d = r["tpr"] - (r["fpr"] or 0)
            rows.append([pol, r["scenario"], "sim", r["tpr"], r["fpr"] or 0, d, d, d, r["tpr"], r["n_pos"], r["n_neg"], d, d])
    out = FIG / "paper_attack.csv"
    with open(out, "w") as f:
        f.write("policy,scenario,source,tpr,fpr,advantage,adv_lo,adv_hi,served_frac,n_pos,n_neg,adv_lo_cl,adv_hi_cl\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    print("wrote", out)


def timing_long() -> None:
    """E23: denied vs. ordinary miss at 4k and ~8k tokens, and in a real probe's shape (an allowed shared prefix,
    then a denied block vs. a block never computed)."""
    rows = []
    res = FIG.parent / "results"
    # The final C3's rerun (E37 with c3: final) replaces E23 once it exists.
    exp = "e37_timing_long_v2"
    cfgs = [c for c in final_runs(res / exp) if "c3: final" in c.read_text()]
    if not cfgs:
        exp, cfgs = "e23_timing_long", sorted((res / "e23_timing_long").glob("2*/config.yaml"))
    for cfgp in cfgs:
        try:
            df = load_requests(exp, cfgp.parent.name)
        except EOFError:
            continue
        for shape, miss, den in (("full", "cold", "denied"), ("tail", "cold_tail", "denied_tail")):
            for L, g in df[df.kind.isin([miss, den])].groupby("L"):
                c, d = g[g.kind == miss], g[g.kind == den]
                eq = equivalence(c.ttft_client_ms.values, d.ttft_client_ms.values)
                srv = equivalence(c.ttft_server_ms.dropna().values, d.ttft_server_ms.dropna().values)
                ks = stats.ks_2samp(c.ttft_client_ms.values, d.ttft_client_ms.values)
                rows.append([shape, int(L), len(c), len(d), np.median(c.ttft_client_ms), np.median(d.ttft_client_ms),
                             eq["diff_lo90"], eq["diff_hi90"], eq["auc"], eq["auc_hi95"], srv["diff_lo90"],
                             srv["diff_hi90"], srv["auc"], ks.pvalue, cfgp.parent.name])
    out = FIG / "paper_timing_long.csv"
    with open(out, "w") as f:
        f.write("shape,L,n_miss,n_denied,miss_p50,denied_p50,diff_lo90,diff_hi90,auc,auc_hi95,srv_lo90,srv_hi90,"
                "srv_auc,ks_p,run\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    print("wrote", out)


def multitenant() -> None:
    """E19 latency against arrival rate (interleaved runs only) with KV pressure per setting: the trace's working
    set (unique blocks) over the server's GPU blocks."""
    import json
    import statistics
    from collections import defaultdict

    import yaml

    from pacache.sim.matrix import unique_blocks
    from pacache.sim.run_sim import to_requests
    from pacache.workload.common import generate
    from pacache.workload.make_trace import load_workload
    p95, pressure = defaultdict(list), {}
    v2 = lambda cfg: any(p[0] == "ours_alias" for p in cfg["policies"])  # C3 v2 runs (reader keys)
    for exp, tag in (("e19_throughput", ""), ("e19_throughput_lowkv", "_10rows"), ("e39_sched_e2e", "_sched")):
        paths = sorted((FIG.parent / "results" / exp).glob("2*/summary.json"))
        cfgs = {p: yaml.safe_load((p.parent / "config.yaml").read_text()) for p in paths}
        if any(v2(c) and json.loads(p.read_text()).get("done") for p, c in cfgs.items()):
            paths = [p for p in paths if v2(cfgs[p])]  # once v2 runs exist, the figure uses them only
        # Per workload and setting, finished runs on the final patch (c3: final) replace earlier ones;
        # final runs still in progress are left out.
        done = {p: json.loads(p.read_text()).get("done") for p in paths}
        # The same again for runs with copy-on-up-hit (uphit: copy) over the earlier final runs.
        # Ranked per setting, since some runs cover one setting each (split across GPUs).
        rank = lambda c: (3 if c.get("patch") == "r16" else 2 if c.get("uphit") == "copy" else 1 if c.get("c3") == "final" else 0)  # r16: source released before allocation
        sets = lambda c: [(c["workloads"][0]["name"], json.dumps(st, sort_keys=True))
                          for st in c["workloads"][0].get("settings", [{}])]
        top = {}
        for p in paths:
            if done[p] or rank(cfgs[p]) == 0:
                for k in sets(cfgs[p]):
                    top[k] = max(top.get(k, 0), rank(cfgs[p]))
        keep = {p: {k[1] for k in sets(cfgs[p]) if rank(cfgs[p]) == top.get(k, 0)} for p in paths
                if done[p] or rank(cfgs[p]) == 0}
        paths = [p for p in keep if keep[p]]
        for p in paths:
            cfg = cfgs[p]
            if not cfg.get("interleave"):
                continue
            blocks = json.loads((p.parent / "env.json").read_text())["num_gpu_blocks"]
            skeys = cfg["workloads"][0].get("settings", [{}])[0].keys()
            for r in json.loads(p.read_text()).get("results", []):
                if json.dumps({k: r.get(k) for k in skeys}, sort_keys=True) not in keep[p]:
                    continue
                reg = r.get("registered", 0.0)  # e39: share of scheduled queries, one setting per share
                key = (r["workload"] + (f"{tag}{100 * reg:.0f}" if tag == "_sched" else tag), r["context_tokens"])
                pol = r["policy"]
                if pol == "ours_alias":  # ours = reader keys with up labels (default); open labels separately
                    pol = "ours" if r.get("activity") == "up" else "ours_open"
                p95[(*key, pol, r["rate"])].append(r["jct_p95_s"])
                if key not in pressure:
                    w = next(x for x in cfg["workloads"] if x["name"] == r["workload"])
                    tr = generate(load_workload(r["workload"], {}), **cfg["base_gen"], **w["gen"],
                                  context_tokens=r["context_tokens"], registered=reg, layout="label_nopad")
                    pressure[key] = unique_blocks(to_requests(tr)) / blocks
    out = FIG / "multitenant.csv"
    with open(out, "w") as f:
        f.write("setting,context_tokens,policy,rate,p95_mean,p95_min,p95_max,n,kv_pressure\n")
        for (w, c, pol, rate), v in sorted(p95.items()):
            f.write(f"{w},{c},{pol},{rate},{statistics.mean(v):.4f},{min(v):.4f},{max(v):.4f},{len(v)},"
                    f"{pressure[(w, c)]:.2f}\n")
    print("wrote", out)


if __name__ == "__main__":
    timing_quantiles()
    attack_table()
    timing_long()
    multitenant()
