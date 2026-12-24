"""Compute every number the paper text uses from results/ and write paper/numbers.tex (LaTeX macros)."""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from contextlib import suppress

import numpy as np
import yaml
from scipy import stats

from pacache import ROOT
from pacache.analysis.common import MissingRaw, compare_outputs, load_requests, merged_attack

BASE_R = {"hospital": 4, "hr": 4, "liu_movies": 3, "liu_products": 3}
WL = ["hospital", "hr", "liu_movies", "liu_products"]


def summary(exp, run=None):
    if run is None:  # the latest run that has written a summary (a run in progress may not have one yet)
        d = sorted(p.parent for p in (ROOT / "results" / exp).glob("2*/summary.json"))[-1]
    else:
        d = ROOT / "results" / exp / run
    return json.loads((d / "summary.json").read_text())


def all_rows(exp):
    out = []
    for p in sorted((ROOT / "results" / exp).glob("2*/summary.json")):
        out += json.loads(p.read_text()).get("results", [])
    return out


def base(exp):
    return {r["workload"]: r for r in summary(exp)["results"] if r["layout"] == "label_nopad"
            and r["n_roles"] == BASE_R[r["workload"]] and r.get("block", 16) == 16
            and r.get("context_tokens", 0) == 0 and r["n_users"] == 16 and r["overlap"] == 0.5 and r["load"] == 1.0}


def best_layouts(rows):
    """One row per setting, every policy at the best of the layouts the run tried (original, GGR, label-aware; ours
    without GGR), so the comparison is between cache keys; label_key_layout records which order ours used."""
    key = lambda r: tuple(r.get(k) for k in ("workload", "n_users", "n_roles", "overlap", "load", "seed", "block",
                                             "context_tokens", "rows_per_query"))
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    for g in groups.values():
        lab = next(r for r in g if r["layout"] == "label_nopad")
        row = dict(lab)
        for p in lab:
            if isinstance(lab[p], float) and p in POLICY_KEYS:
                row[p] = max(r[p] for r in g if p not in OURS_KEYS or r["layout"] in OURS_LAYOUTS)
        row["label_key_layout"] = max((r for r in g if r["layout"] in OURS_LAYOUTS), key=lambda r: r["label_key"])["layout"]
        out.append(row)
    return out


# Ours uses the label-aware order: GGR scores columns over values some roles may not read, and
# the column order decides which roles can reuse the next block.
OURS_LAYOUTS = ("label_nopad",)  # one fixed rule: not chosen per setting by measured savings
POLICY_KEYS = {"no_defense", "isolation", "boundary_salt", "label_key", "oracle_block", "oracle_token", "safekv",
               "safekv_pii", "solidarity", "role_salt", "readerset_salt", "role_boundary_salt", "label_alias",
               "label_alias_up"}
OURS_KEYS = {"label_key", "label_alias", "label_alias_up"}  # ours in every variant: the label-aware order only


def kv_suffix_runs():
    """E29 runs by kind: controls (a second content variant) or sweep (lengths only), each default or batch-invariant
    ("_bi"). A sweep also gets, per trial, the partition of its arms into groups with identical log-probabilities."""
    out = {}
    for d in sorted(p.parent for p in (ROOT / "results" / "e29_kv_suffix").glob("2*/summary.json")):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if not cfg.get("arms"):
            continue
        kind = ("controls" if any(a[1] for a in cfg["arms"]) else "sweep") + ("_bi" if cfg.get("batch_invariant") else "")
        s = json.loads((d / "summary.json").read_text())
        if kind.startswith("sweep"):
            try:
                df = load_requests("e29_kv_suffix", d.name)
            except MissingRaw:
                continue
            df = df[df["token_logprobs"].notna()]
            s["partitions"] = []
            for _, g in df.groupby("trial"):
                groups = defaultdict(list)
                for arm, lp in zip(g["arm"], g["token_logprobs"]):
                    groups[tuple(lp)].append(arm.split("/")[0])
                s["partitions"].append([tuple(sorted(v)) for v in groups.values()])
            s["lengths"] = [a[0] for a in cfg["arms"] if a[0] != "cold"]
        out[kind] = s
    return out


def pct(x, d=0):
    return f"{100 * x:.{d}f}"


def rng(xs, d=1, unit=""):
    lo, hi = min(xs), max(xs)
    return f"{lo:.{d}f}{unit}--{hi:.{d}f}{unit}"


def numbers() -> dict:
    n = {}
    # TTFT of a 2k-token miss and hit at the client: the idle timing runs of Figure 4 (paper_timing.csv).
    pt = {(int(r["L"]), r["kind"]): float(r["p50"]) for r in csv.DictReader(open(ROOT / "figures" / "paper_timing.csv"))
          if r.get("bg", "0") == "0"}
    n["TtftMiss"], n["TtftHit"] = f"{pt[(2048, 'cold')]:.0f}", f"{pt[(2048, 'allowed')]:.0f}"
    n["TtftGap"] = str(int(n["TtftMiss"]) - int(n["TtftHit"]))  # from the rounded values the intro states

    # Motivation (E01).
    ms = defaultdict(list)
    for r in all_rows("m1_motivation"):
        ms[(r["workload"], r["context_tokens"], r["server_tag"], r["layout"])].append(r["makespan_s"])
    m = {k: statistics.mean(v) for k, v in ms.items()}
    keys = {(w, c) for w, c, _, _ in m}
    on = [m[(w, c, "apc_off", "original")] / m[(w, c, "apc_on", "original")] for w, c in keys]
    gg = [m[(w, c, "apc_off", "original")] / m[(w, c, "apc_on", "ggr")] for w, c in keys]
    n["MotivApc"], n["MotivGgr"] = rng(on, 1, r"$\times$"), rng(gg, 1, r"$\times$")
    n["MotivGgrMax"] = f"{max(gg):.1f}" + r"$\times$"
    n["MotivHospOff"] = f"{m[('hospital', 2048, 'apc_off', 'original')]:.0f}"
    n["MotivHospOn"] = f"{m[('hospital', 2048, 'apc_on', 'original')]:.1f}"
    n["MotivMovApc"] = f"{m[('liu_movies', 0, 'apc_off', 'original')] / m[('liu_movies', 0, 'apc_on', 'original')]:.1f}"
    n["MotivMovGgr"] = f"{m[('liu_movies', 0, 'apc_off', 'original')] / m[('liu_movies', 0, 'apc_on', 'ggr')]:.1f}"

    # Attacks on vLLM (T05 without defense, T09 with labels).
    a2, _ = merged_attack("a2_attack")
    t9, _ = merged_attack("t09_attack")
    for sc, tag in (("diagnosis", "Diag"), ("layoff", "Lay")):
        b = a2[(a2.scenario == sc) & (a2["mode"] == "single_shot") & (a2.delay_s == 0) & (a2.bg_qps == 0)
               & (a2.known_after == 15)].iloc[0]
        lab = t9[(t9.scenario == sc) & (t9["mode"] == "single_shot") & t9.labels & (t9.bg_qps == 0)].iloc[0]
        n[f"Lab{tag}Tpr"], n[f"Lab{tag}Fpr"] = pct(lab.tpr), pct(lab.fpr, 1 if lab.fpr else 0)
    # No defense: the same E08 runs as the attack figure (pooled over target seeds).
    e08 = [r for p in sorted((ROOT / "results" / "e08_attack_policies").glob("2*/summary.json"))
           for r in json.loads(p.read_text())["results"] if r["policy"] == "no_defense"]
    for sc, tag in (("diagnosis", "Diag"), ("layoff", "Lay")):
        rs = [r for r in e08 if r["scenario"] == sc]
        tp = sum(r["tpr"] * r["n_pos"] for r in rs) / sum(r["n_pos"] for r in rs)
        fp = sum(r["fpr"] * r["n_neg"] for r in rs) / sum(r["n_neg"] for r in rs)
        n[f"Att{tag}Tpr"], n[f"Att{tag}Fpr"] = pct(tp), pct(fp, 1)
        if sc == "diagnosis":
            n["AttDiagTopOne"] = pct(statistics.mean(r["top1"] for r in rs))
    all8 = [r for p in sorted((ROOT / "results" / "e08_attack_policies").glob("2*/summary.json"))
            for r in json.loads(p.read_text())["results"]]
    ours_pol = "ours_alias" if any(r["policy"] == "ours_alias" for r in all8) else "ours"  # final patch once run
    ours8 = [r for r in all8 if r["policy"] == ours_pol and r["scenario"] == "diagnosis"]
    n["AttOursTopOne"] = pct(sum(r["top1"] * r["n_targets"] for r in ours8) / sum(r["n_targets"] for r in ours8))

    # Denied vs miss timing (paper_data.py export).
    t = {(int(r["L"]), r["kind"]): r for r in csv.DictReader(open(ROOT / "figures" / "paper_timing.csv"))
         if r.get("bg", "0") == "0"}
    n["KsOneK"], n["KsTwoK"] = f"{float(t[(1024, 'cold')]['ks_p_cold_vs_denied']):.2f}", \
        f"{float(t[(2048, 'cold')]['ks_p_cold_vs_denied']):.2f}"
    n["DiffTwoK"] = f"{float(t[(2048, 'denied')]['p50']) - float(t[(2048, 'cold')]['p50']):+.2f}"

    # Prefill saved at the base setting: mean over the five trace seeds (the same data as the savings figure).
    s4 = [r for r in best_layouts(summary("s4_seeds_rows")["results"]) if r["n_roles"] == BASE_R[r["workload"]]]
    names = {"hospital": "Hosp", "hr": "Hr", "liu_movies": "Mov", "liu_products": "Prod"}
    for w, tag in names.items():
        for p, key in (("label_key", "Ours"), ("isolation", "User"), ("role_salt", "Role"),
                       ("readerset_salt", "Prompt"), ("safekv_pii", "Pii"), ("solidarity", "Sol"),
                       ("oracle_token", "Tok"), ("no_defense", "None")):
            n[f"Save{key}{tag}"] = pct(statistics.mean(r[p] for r in s4 if r["workload"] == w))
    gap = lambda w: statistics.mean(r["no_defense"] - r["label_key"] for r in s4 if r["workload"] == w)
    n["NoneGapMax"] = f"{100 * max(gap(w) for w in names):.1f}"
    # Matrix: ours vs the oracles over every simulated setting.
    mat = [r for r in summary("s1_baselines")["results"] if r["layout"] == "label_nopad"]  # ours and oracles only
    ob = [r["label_key"] / r["oracle_block"] for r in mat]
    ot = [r["label_key"] / r["oracle_token"] for r in mat]
    n["MatrixN"] = str(len(mat))
    n["VsBlockMin"] = f"{100 * min(ob):.1f}"
    n["VsTokLo"], n["VsTokHi"], n["VsTokMean"] = pct(min(ot)), pct(max(ot)), pct(statistics.mean(ot))

    # Shared context and block size (means over workloads).
    s2r = [r for r in summary("s2_context")["results"] if r["layout"] == "label_nopad"
           and r["n_roles"] == BASE_R[r["workload"]]]
    mean = lambda p, **c: statistics.mean(r[p] for r in s2r if all(r[k] == v for k, v in c.items()))
    for p, key in (("label_key", "Ours"), ("isolation", "User"), ("role_salt", "Role"),
                   ("role_boundary_salt", "Rbs"), ("boundary_salt", "Bound")):
        n[f"Ctx{key}"] = f"{100 * (1 - mean(p, block=16, context_tokens=2048)):.1f}"
        n[f"Blk{key}"] = pct(mean(p, block=64, context_tokens=0))
        n[f"Ctx{key}Hr"] = f"{100 * (1 - mean(p, block=16, context_tokens=2048, workload='hr')):.1f}"

    # Multi-tenant latency (E19, policies interleaved; figures/multitenant.csv from paper_data.py): p95 query
    # latency, mean of the repeats, as in the figure.
    mtp = {}
    kv = {}
    for r in csv.DictReader(open(ROOT / "figures" / "multitenant.csv")):
        mtp[(r["setting"], int(r["context_tokens"]), float(r["rate"]), r["policy"])] = float(r["p95_mean"])
        kv[(r["setting"], int(r["context_tokens"]))] = float(r["kv_pressure"])
    pols = ("ours", "isolation", "role_salt", "no_defense")
    cells = {k[:3] for k in mtp if all((*k[:3], p) in mtp for p in pols)}
    rel = lambda p: [mtp[(*k, p)] / mtp[(*k, "ours")] for k in cells]
    n["MtUserMax"] = f"{max(rel('isolation')):.1f}"
    n["MtRoleMax"] = f"{max(rel('role_salt')):.1f}"
    n["MtNoneDev"] = f"{100 * max(abs(x - 1) for x in rel('no_defense')):.0f}"
    n["MtNoneDevMed"] = f"{100 * statistics.median(abs(x - 1) for x in rel('no_defense')):.0f}"
    prod = lambda k: k[0].startswith("liu_products")
    # Hospital and HR (the text), and Products with every query ad hoc (Figure multitenant).
    shown = {("hospital", 0), ("hospital", 1024), ("hr", 0), ("hr", 1024), ("liu_products", 0), ("liu_products", 1024)}
    pc = [k for k in cells if k[:2] in shown]
    n["MtNoneDevMedOther"] = f"{100 * statistics.median(abs(mtp[(*k, 'no_defense')] / mtp[(*k, 'ours')] - 1) for k in pc if not prod(k)):.0f}"
    ratio = [mtp[(*k, 'ours')] / mtp[(*k, 'no_defense')] for k in pc if prod(k)]
    n["MtOursOverNoneProd"] = f"{max(ratio):.1f}"
    n["MtOursOverNoneProdLo"] = f"{min(ratio):.1f}"
    if all((*k, "ours_open") in mtp for k in pc):
        n["MtOpenDevProdMed"] = f"{100 * statistics.median(abs(mtp[(*k, 'ours_open')] / mtp[(*k, 'no_defense')] - 1) for k in pc if prod(k)):.0f}"
    fit = [k for k in pc if k[0] == "liu_products_10rows"]  # the working set fits KV memory
    if fit:
        n["MtRoleMaxFit"] = f"{max(mtp[(*k, 'role_salt')] / mtp[(*k, 'ours')] for k in fit):.1f}"
        n["MtUserMaxFit"] = f"{max(mtp[(*k, 'isolation')] / mtp[(*k, 'ours')] for k in fit):.1f}"
    # Products at Figure crossrole's scheduled shares (E39 adds 50% and 100%): medians over the tested rates.
    med = lambda w, c, a, b: statistics.median(mtp[k[:3] + (a,)] / mtp[k[:3] + (b,)] for k in cells if k[:2] == (w, c))
    for w, tag in (("liu_products", "Zero"), ("liu_products_sched50", "Half"), ("liu_products_sched100", "Full")):
        if any(k[0] == w for k in cells):
            n[f"MtProdNone{tag}"] = f"{100 * (med(w, 0, 'ours', 'no_defense') - 1):.0f}"
            n[f"MtProdRole{tag}"] = f"{med(w, 0, 'role_salt', 'ours'):.1f}"
            if any(k[:2] == (w, 1024) for k in cells):
                n[f"MtProdRole{tag}Ctx"] = f"{med(w, 1024, 'role_salt', 'ours'):.1f}"
                n[f"MtProdNone{tag}Ctx"] = f"{100 * (med(w, 1024, 'ours', 'no_defense') - 1):.0f}"
    n["MtRoleMaxHosp"] = f"{max(mtp[(*k, 'role_salt')] / mtp[(*k, 'ours')] for k in cells if k[0] == 'hospital'):.2f}"
    n["KvProdLo"], n["KvProdHi"] = (f"{min(v for k, v in kv.items() if k[0] == 'liu_products'):.1f}",
                                    f"{max(v for k, v in kv.items() if k[0] == 'liu_products'):.1f}")
    if any(k[0] == "liu_products_10rows" for k in kv):
        n["KvProdTen"] = f"{min(v for k, v in kv.items() if k[0] == 'liu_products_10rows'):.2f}"
    n["KvOtherHi"] = f"{max(v for k, v in kv.items() if not k[0].startswith('liu_products')):.2f}"
    n["KvProdAllHi"] = f"{max(v for k, v in kv.items() if k[0].startswith('liu_products_sched') or k[0] == 'liu_products'):.1f}"
    settings = sorted({k[:2] for k in cells})
    best = lambda w, c, pol: max([0] + [k[2] for k in cells if k[:2] == (w, c) and mtp[(*k, pol)] <= 2.0])
    n["SloSettings"] = str(len(settings))
    n["SloOursSame"] = str(sum(best(w, c, "ours") == best(w, c, "no_defense") for w, c in settings))
    n["SloUserLower"] = str(sum(best(w, c, "isolation") < best(w, c, "ours") for w, c in settings))
    n["SloRoleLower"] = str(sum(best(w, c, "role_salt") < best(w, c, "ours") for w, c in settings))
    # The lowest tested rate per setting, where no defense is least loaded, instead of
    # medians over rates that include saturation; and SLO settings where every rate or none meets the target.
    top = lambda w, c: max(k[2] for k in cells if k[:2] == (w, c))
    deg = [s for s in settings if best(*s, "no_defense") in (0, top(*s))]
    n["SloDegenerate"] = str(len(deg))
    n["SloOursSameInf"] = str(sum(best(w, c, "ours") == best(w, c, "no_defense") for w, c in settings if (w, c) not in deg))
    n["SloInformative"] = str(len(settings) - len(deg))
    # Capacity under the target with every query ad hoc on Products (20- and 10-row
    # queries, with and without context): ours' highest rate as a share of no defense's, and against per-role keys.
    adhoc = [s for s in settings if s[0] in ("liu_products", "liu_products_10rows")]
    share = [best(*s, "ours") / best(*s, "no_defense") for s in adhoc if best(*s, "no_defense")]
    if share:
        n["SloAdhocShareLo"], n["SloAdhocShareHi"] = f"{100 * min(share):.0f}", f"{100 * max(share):.0f}"
        n["SloAdhocN"] = str(len(share))
        n["SloAdhocOursGeRole"] = str(sum(best(*s, "ours") >= best(*s, "role_salt") for s in adhoc))
    # The tested rates around the 2 s crossing are far apart, so also the rate where each
    # p95 curve crosses 2 s, interpolated linearly between the tested rates that bracket it.
    def cross(w, c, pol):
        pts = sorted((k[2], mtp[(*k, pol)]) for k in cells if k[:2] == (w, c))
        if pts[0][1] > 2.0:
            return 0.0
        for (r1, p1), (r2, p2) in zip(pts, pts[1:]):
            if p1 <= 2.0 < p2:
                return r1 + (2.0 - p1) * (r2 - r1) / (p2 - p1)
        return pts[-1][0]
    ish = [cross(*s, "ours") / cross(*s, "no_defense") for s in adhoc if cross(*s, "no_defense")]
    if ish:
        n["SloAdhocInterpLo"], n["SloAdhocInterpHi"] = f"{100 * min(ish):.0f}", f"{100 * max(ish):.0f}"
        n["SloAdhocInterpGeRole"] = str(sum(cross(*s, "ours") >= cross(*s, "role_salt") for s in adhoc))
    n["SloHospHrN"] = str(sum(s[0] in ("hospital", "hr") for s in settings))
    n["SloTenRowsN"] = str(sum(s[0] == "liu_products_10rows" for s in settings))
    inf = [s for s in settings if s not in deg]
    n["SloUserLowerInf"] = str(sum(best(*s, "isolation") < best(*s, "ours") for s in inf))
    n["SloRoleLowerInf"] = str(sum(best(*s, "role_salt") < best(*s, "ours") for s in inf))
    lowr = lambda w, c: min(k[2] for k in cells if k[:2] == (w, c))
    lows = []
    for w, tag in (("liu_products", "Zero"), ("liu_products_sched50", "Half"), ("liu_products_sched100", "Full")):
        for c, ctx in ((0, ""), (1024, "Ctx")):
            if any(k[:2] == (w, c) for k in cells):
                r = lowr(w, c)
                lows.append((r, mtp[(w, c, r, "no_defense")]))
                n[f"MtLowNone{tag}{ctx}"] = f"{round(100 * (mtp[(w, c, r, 'ours')] / mtp[(w, c, r, 'no_defense')] - 1)) + 0:d}"
                n[f"MtLowRole{tag}{ctx}"] = f"{mtp[(w, c, r, 'role_salt')] / mtp[(w, c, r, 'ours')]:.1f}"
    if lows:
        n["MtLowRate"] = f"{max(r for r, _ in lows):g}"
        n["MtLowRateLo"] = f"{min(r for r, _ in lows):g}"
        for c, ctx in ((0, ""), (1024, "Ctx")):  # one loaded point, 0.5 queries/s, all ad hoc
            if ("liu_products", c, 0.5, "ours") in mtp:
                n[f"MtHalfQpsNone{ctx}"] = f"{100 * (mtp[('liu_products', c, 0.5, 'ours')] / mtp[('liu_products', c, 0.5, 'no_defense')] - 1):.0f}"
        for k in ("NoneZero", "RoleZero", "RoleFull"):  # "lo--hi" over the two context sizes, one value if equal
            a, b = sorted((n[f"MtLow{k}"], n[f"MtLow{k}Ctx"]), key=float)
            n[f"MtLow{k}Rng"] = a if a == b else f"{a}--{b}"
        n["MtLowNoneMax"] = f"{max(v for _, v in lows):.1f}"

    # The timing attack through the database path (E28): pooled over repeats.
    e28all = sorted((ROOT / "results" / "e28_db_attack").glob("2*/summary.json"))
    v2_28 = [p for p in e28all if "ours_up" in yaml.safe_load((p.parent / "config.yaml").read_text())["policies"]
             and json.loads(p.read_text()).get("results")]
    e28all = v2_28 or e28all  # rerun on the final design (up labels, reader keys)
    def _ours(rows):
        return [dict(r, policy="ours" if r["policy"] == "ours_up" else r["policy"]) for r in rows]
    e28p = [p for p in e28all if not yaml.safe_load((p.parent / "config.yaml").read_text()).get("bg_qps")]
    e28bg = [p for p in e28all if yaml.safe_load((p.parent / "config.yaml").read_text()).get("bg_qps")]
    if e28bg:  # the same attack under other users' traffic
        bg = _ours(json.loads(e28bg[-1].read_text())["results"])
        for sc, tag in (("diagnosis", "Diag"), ("layoff", "Lay")):
            for pol, ptag in (("no_defense", "None"), ("ours", "Ours")):
                rs = [r for r in bg if r["case"] == sc and r["policy"] == pol]
                if rs:
                    n[f"DbBg{ptag}{tag}Tpr"] = pct(sum(r["tpr"] * r["n_pos"] for r in rs) / sum(r["n_pos"] for r in rs))
                    n[f"DbBg{ptag}{tag}Fpr"] = pct(sum(r["fpr"] * r["n_neg"] for r in rs) / sum(r["n_neg"] for r in rs))
        n["DbBgQps"] = f"{yaml.safe_load((e28bg[-1].parent / 'config.yaml').read_text())['bg_qps']:g}"
    if e28p:
        e28 = _ours(json.loads(e28p[-1].read_text())["results"])
        for sc, tag in (("diagnosis", "Diag"), ("layoff", "Lay")):
            for pol, ptag in (("no_defense", "None"), ("ours", "Ours")):
                rs = [r for r in e28 if r["case"] == sc and r["policy"] == pol]
                if not rs:
                    continue
                tp = sum(r["tpr"] * r["n_pos"] for r in rs) / sum(r["n_pos"] for r in rs)
                fp = sum(r["fpr"] * r["n_neg"] for r in rs) / sum(r["n_neg"] for r in rs)
                n[f"Db{ptag}{tag}Tpr"], n[f"Db{ptag}{tag}Fpr"] = pct(tp), pct(fp)
                if sc == "diagnosis":
                    n[f"Db{ptag}TopOne"] = pct(statistics.mean(r["top1"] for r in rs))
        nd = [r for r in e28 if r["policy"] == "no_defense"]
        n["DbGapLo"], n["DbGapHi"] = f"{min(r['gap_ms'] for r in nd):.1f}", f"{max(r['gap_ms'] for r in nd):.1f}"
        n["DbCOneMs"] = f"{statistics.median(r['c1_ms_median'] for r in e28):.1f}"
        n["DbCOneIqr"] = f"{max(r['c1_ms_iqr'] for r in e28):.1f}"
        n["DbReps"] = str(len({r["rep"] for r in e28}))

    # Does a cached prefix's KV depend on the rest of the prompt that computed it (E29)? e29b: controls (repeat,
    # other content of the same length); e29d: a sweep of lengths, grouped into classes with identical outputs.
    kv = kv_suffix_runs()
    if "controls" in kv:
        s = kv["controls"]
        arms = s["arms"]
        same = [k for k in arms if k.split("/")[0] == "16"]
        n["KvTrials"] = str(s["trials"])
        n["KvSameRepeat"] = str(min(arms[k]["same_logprobs"] for k in same))
        other = [k for k in arms if k.split("/")[0] not in ("16", "cold")]
        n["KvDiffMed"] = f"{statistics.median(arms[k]['max_diff_median'] for k in other):.2f}"
        n["KvTextFlip"] = pct(sum(any(not r[k]["same_text"] for k in other) for r in s["results"]) / s["trials"])
    for mode, tag in (("sweep", ""), ("sweep_bi", "Bi")):
        if mode in kv:
            parts = {tuple(sorted(map(tuple, p))) for p in kv[mode]["partitions"]}
            n[f"KvClasses{tag}"] = str(max(len([c for c in p if "cold" not in c]) for p in parts))
            n[f"KvStable{tag}"] = "yes" if len(parts) == 1 else "no"
            n[f"KvLens{tag}"] = str(len(kv[mode]["lengths"]))
            n[f"KvColdSeparate{tag}"] = "yes" if all(("cold",) in p for p in parts) else "no"
            n[f"KvOneGroup{tag}"] = "yes" if all(len(p) == 1 for p in parts) else "no"
    if "controls_bi" in kv:
        s = kv["controls_bi"]
        n["KvBiSame"] = str(min(a["same_logprobs"] for a in s["arms"].values()))
        n["KvBiTrials"] = str(s["trials"])
    # The cost of batch-invariant mode (E30): one 200-row query alone, default vs. batch-invariant server.
    e30 = defaultdict(list)
    for r in all_rows("e30_batch_invariant_cost"):
        e30[(r["workload"], r["context_tokens"], r["server_tag"])].append(r["makespan_s"])
    if any(k[2] == "batch_invariant" for k in e30):
        ratio = [statistics.mean(e30[(w, c, "batch_invariant")]) / statistics.mean(e30[(w, c, "default")])
                 for w, c, t in e30 if t == "default" and (w, c, "batch_invariant") in e30]
        n["BiCost"] = rng(ratio, 1, r"$\times$")
    # Under load with C1 in the loop (E31): E25's Hospital and Products settings on a batch-invariant server and a
    # default one at the same time; mean query latency per (workload, rate), averaged over repeats.
    e31 = defaultdict(list)
    for r in all_rows("e31_bi_e2e"):
        e31[(r["workload"], r["rate"], r["server_tag"], r["policy"])].append(r["jct_mean_s"])
    cells = {(w, rt) for w, rt, t, p in e31 if all((w, rt, tag, "ours") in e31 for tag in ("default", "batch_invariant"))
             and (w, rt, "default", "role_salt") in e31}
    if cells:
        jm = lambda *k: statistics.mean(e31[k])
        bi = [jm(w, rt, "batch_invariant", "ours") / jm(w, rt, "default", "ours") for w, rt in cells]
        vs_role = [jm(w, rt, "batch_invariant", "ours") / jm(w, rt, "default", "role_salt") for w, rt in cells]
        n["BiLoad"] = rng(bi, 1, r"$\times$")
        n["BiVsRoleLo"], n["BiVsRoleHi"] = f"{min(vs_role):.2f}", f"{max(vs_role):.2f}"
        n["BiVsRoleFaster"] = str(sum(v < 1 for v in vs_role))
        n["BiCells"] = str(len(cells))
        both = [jm(w, rt, "batch_invariant", "role_salt") / jm(w, rt, "batch_invariant", "ours") for w, rt in cells]
        n["BiBothLo"], n["BiBothHi"] = f"{min(both):.2f}", f"{max(both):.2f}"

    # Repeated observations of one guess: resampling the idle client timings (e12, no background
    # load), the accuracy of classifying k observations as denied or miss by their median against the pooled median.
    rs = np.random.default_rng(0)
    rep_acc = {}
    from pacache.analysis.paper_data import final_runs
    with suppress(MissingRaw):
        for d in final_runs(ROOT / "results" / "e12_timing"):
            if yaml.safe_load(d.read_text()).get("bg_qps", 0):
                continue
            df = load_requests("e12_timing", d.parent.name)
            for L, g in df.groupby("L"):
                c, dn = g[g.kind == "cold"].ttft_client_ms.values, g[g.kind == "denied"].ttft_client_ms.values
                thr, faster = np.median(np.concatenate([c, dn])), np.median(dn) < np.median(c)
                for k in (10, 200):
                    ok = 0
                    for _ in range(2000):
                        truth = rs.random() < 0.5
                        x = np.median(rs.choice(dn if truth else c, k))
                        ok += ((x < thr) if faster else (x > thr)) == truth
                    rep_acc.setdefault(k, []).append(ok / 2000)
    if rep_acc:
        n["RepTenHi"] = f"{max(rep_acc[10]):.2f}"
        n["RepTwoHundLo"], n["RepTwoHundHi"] = f"{min(rep_acc[200]):.2f}", f"{max(rep_acc[200]):.2f}"

    # P2 in batch-invariant mode (E32): denied vs miss as in the idle timing runs, on a batch-invariant server.
    e32 = sorted((ROOT / "results" / "e32_timing_batch_invariant").glob("2*/config.yaml"))  # writes no summary
    if e32:
        from pacache.analysis.paper_data import equivalence
        with suppress(MissingRaw):
            df = load_requests("e32_timing_batch_invariant", e32[-1].parent.name)
            res = []
            for L, g in df.groupby("L"):
                for col in ("ttft_client_ms", "ttft_server_ms"):
                    a, b = (g[g.kind == k][col].dropna().values for k in ("cold", "denied"))
                    res.append(equivalence(a, b))
            n["BiTimLo"], n["BiTimHi"] = f"{min(r['diff_lo90'] for r in res):.2f}", f"{max(r['diff_hi90'] for r in res):.2f}"
            n["BiTimAuc"] = f"{max(r['auc'] for r in res):.2f}"
            g2 = df[df.L == df.L.max()]
            kp = stats.ks_2samp(g2[g2.kind == "cold"].ttft_client_ms, g2[g2.kind == "denied"].ttft_client_ms).pvalue
            n["BiTimKsTwo"] = r"$<$0.001" if kp < 0.001 else f"{kp:.3f}"
            n["BiTimN"] = str(int((df.kind == "cold").sum() / df.L.nunique()))

    # End to end with C1 in the loop (E25): finished runs only, every cell averaged over repeats.
    runs25 = [json.loads(p.read_text()) for p in sorted((ROOT / "results" / "e25_e2e").glob("2*/summary.json"))]
    runs25 = [x["results"] for x in runs25 if x.get("done")]
    # Once runs of ours with reader keys and up labels (ours_up) exist, use those runs only; ours = ours_up.
    if any(r["policy"] == "ours_up" for rs in runs25 for r in rs):
        runs25 = [[dict(r, policy="ours" if r["policy"] == "ours_up" else r["policy"]) for r in rs]
                  for rs in runs25 if any(r["policy"] == "ours_up" for r in rs)]
    e25 = [r for rs in runs25 for r in rs]
    if e25:
        ecell = defaultdict(list)
        for r in e25:
            ecell[(r["workload"], r["context_tokens"], r["rate"], r["policy"])].append(r)
        em = lambda k, f: statistics.mean(x[f] for x in ecell[k])
        ekeys = sorted({k[:3] for k in ecell})
        erel = lambda p, f="jct_mean_s": [em((*k, p), f) / em((*k, "ours"), f) for k in ekeys]
        n["EeSettings"] = str(len({k[:2] for k in ekeys}))
        n["EeRows"] = str(yaml.safe_load(next((ROOT / "results" / "e25_e2e").glob("2*/config.yaml")).read_text())
                          ["base_gen"]["rows_per_query"])
        n["EeQueries"] = str(e25[0]["queries"])
        n["EeRateMax"] = f"{max(k[2] for k in ekeys):g}"
        n["EeNoneDev"] = f"{100 * max(abs(x - 1) for x in erel('no_defense')):.0f}"
        n["EeUserMax"] = f"{max(erel('isolation')):.2f}"
        n["EeRoleMax"] = f"{max(erel('role_salt')):.2f}"
        n["EeNoneDevHosp"] = f"{100 * max(abs(em((*k, 'no_defense'), 'jct_mean_s') / em((*k, 'ours'), 'jct_mean_s') - 1) for k in ekeys if k[0] == 'hospital'):.0f}"
        n["EeOursOverNone"] = f"{max(1 / x for x in erel('no_defense')):.1f}"
        pk = [k for k in ekeys if k[0] == "liu_products" and k[1] == 0]
        low = min(pk, key=lambda k: k[2])
        n["EeOursOverNoneLow"] = f"{em((*low, 'ours'), 'jct_mean_s') / em((*low, 'no_defense'), 'jct_mean_s'):.2f}"
        n["EeRateMin"] = f"{low[2]:g}"
        # Prefill each policy still computes on Products, relative to no defense.
        n["EePrefillRatio"] = f"{statistics.mean((1 - em((*k, 'ours'), 'saved_frac')) / (1 - em((*k, 'no_defense'), 'saved_frac')) for k in pk):.2f}"
        for p, tag in (("ours", "Ours"), ("no_defense", "None"), ("role_salt", "Role")):
            v = [em((*k, p), "saved_frac") for k in ekeys if k[0] == "liu_products" and k[1] == 0]
            n[f"EeSave{tag}ProdLo"], n[f"EeSave{tag}ProdHi"] = f"{100 * min(v):.0f}", f"{100 * max(v):.0f}"
        n["EeNoneDevPninety"] = f"{100 * max(abs(x - 1) for x in erel('no_defense', 'jct_p95_s')):.0f}"
        ec1 = [x["c1_ms_mean"] for x in e25]
        n["EeCOneMsLo"], n["EeCOneMsHi"] = f"{min(ec1):.0f}", f"{max(ec1):.0f}"
        n["EeCOneShareMax"] = f"{100 * max(x['c1_ms_mean'] / 1000 / x['jct_mean_s'] for x in e25):.0f}"
        esv = lambda p: [em((*k, p), "saved_frac") - em((*k, "ours"), "saved_frac") for k in ekeys]
        n["EeSaveNoneGap"] = f"{100 * max(abs(x) for x in esv('no_defense')):.1f}"
        n["EeSaveUserGap"] = f"{-100 * max(esv('isolation')):.0f}--{-100 * min(esv('isolation')):.0f}"

    # C1 on every workload's SQL vs. the rule-based trace generator (c1_traces).
    ct = summary("c1_traces")
    n["CoReqs"] = f"{sum(v['requests'] for v in ct.values()):,}"
    mt = [v["mean_tokens"] for v in ct.values()]
    n["PromptTokLo"], n["PromptTokHi"] = f"{min(mt):.0f}", f"{max(mt):.0f}"
    n["CoAgree"] = str(all(v["same_labels"] == v["requests"] == v["same_text"] for v in ct.values())).lower()

    # Activity frontier (E21): gain over per-role keys (their best layout) by share of scheduled queries.
    ea = summary("e21_activity")["results"]
    am = lambda w, f, k: 100 * statistics.mean(r[k] for r in ea if r["workload"] == w and r["registered"] == f)
    for w, tag in (("hospital", "Hosp"), ("liu_products", "Prod"), ("liu_movies", "Mov"), ("hr", "Hr")):
        for f, ft in ((0.0, "Zero"), (0.5, "Half"), (1.0, "Full")):
            n[f"Act{tag}{ft}"] = f"{am(w, f, 'label_key') - am(w, f, 'role_salt_best'):.1f}"
            n[f"ActStrict{tag}{ft}"] = f"{am(w, f, 'label_key_strict') - am(w, f, 'role_salt_best'):.1f}"
    cross = [am(w, 0.0, "label_key_cross_req") for w in WL]
    n["ActCrossLo"], n["ActCrossHi"] = f"{min(cross):.0f}", f"{max(cross):.0f}"
    n["ActStrictCrossZero"] = f"{max(am(w, 0.0, 'label_key_strict_cross_req') for w in WL):.0f}"

    # Mutation testing (E22): rules whose removal makes the fuzzer fail.
    mu = summary("e22_mutation")["results"]
    rules = {k: v for k, v in mu.items() if isinstance(v, dict) and k != "none"}
    n["MutN"], n["MutKilled"] = str(len(rules)), str(sum(v["failing_cases"] > 0 for v in rules.values()))
    n["MutScopeCases"] = str(rules["scope"]["failing_cases"])
    n["MutBase"] = str(mu["none"]["failing_cases"])

    # Random column-grant policies (E24): every policy at its best layout.
    rp = summary("e24_policy_sweep")["results"]
    # Ours without GGR's data-dependent order (OURS_LAYOUTS); per-role keys at their best of all three.
    ours = lambda r: max(v for k, v in r.items() if k.startswith("label_key_") and k[len("label_key_"):] in OURS_LAYOUTS)
    g = lambda rs: [100 * (ours(r) - r["role_salt"]) for r in rs]
    n["RandN"] = str(len(rp) // len({r["workload"] for r in rp}))
    n["RandMin"] = f"{min(g(rp)):.1f}"
    for w, tag in (("hospital", "Hosp"), ("liu_movies", "Mov"), ("liu_products", "Prod")):
        n[f"Rand{tag}"] = f"{statistics.median(g([r for r in rp if r['workload'] == w])):.1f}"
    # With GGR's order fixed per template when the administrator registers it (a declassification of column
    # statistics), ours may use it too.
    for w, tag in (("hospital", "Hosp"), ("liu_movies", "Mov"), ("liu_products", "Prod")):
        n[f"RandGgr{tag}"] = f"{statistics.median(100 * (r['label_key'] - r['role_salt']) for r in rp if r['workload'] == w):.1f}"
    n["RandWorst"] = f"{-min(g(rp)):.1f}"
    # Per-role keys without GGR (their better of the original and label-aware orders), and at ours' order.
    role_nog = lambda r: max(r["role_salt_original"], r["role_salt_label_nopad"])
    nog = [100 * (ours(r) - role_nog(r)) for r in rp]
    n["RandNegNoGgr"] = str(sum(x < -0.05 for x in nog))
    n["RandWorstNoGgr"] = f"{-min(nog):.1f}"
    n["RandSameOrderMin"] = f"{min(100 * (ours(r) - r['role_salt_label_nopad']) for r in rp):.1f}"
    n["RandTotal"] = str(len(rp))
    n["RandNeg"] = pct(sum(ours(r) < r["role_salt"] - 0.0005 for r in rp) / len(rp))
    n["RandJacLo"] = f"{statistics.median(g([r for r in rp if r['jaccard'] < 0.3])):.1f}"
    n["RandJacHi"] = f"{statistics.median(g([r for r in rp if 0.5 <= r['jaccard'] < 0.7])):.1f}"

    # True-readers oracle (E26): C1's static labels against data-dependent readers (means over seeds per setting).
    tr = summary("e26_true_readers")["results"]
    sets = [tr[i:i + 5] for i in range(0, len(tr), 5)]
    n["TrueRatioMin"] = f"{100 * min(statistics.mean(r['label_key'] / r['oracle_true'] for r in g) for g in sets):.1f}"
    n["TrueGapMax"] = f"{100 * max(statistics.mean(r['oracle_true'] - r['label_key'] for r in g) for g in sets):.1f}"

    # Task accuracy under column orders (E20), no prefix reuse.
    tq = summary("e20_task_quality")
    for t, tag in (("movies", "Mov"), ("products", "Prod")):
        for lay, lt in (("original", "Orig"), ("ggr", "Ggr"), ("label_nopad", "Lab")):
            n[f"Acc{tag}{lt}"] = pct(tq[t]["accuracy"][lay], 1)
        n[f"AccN{tag}"] = str(tq[t]["n"])
        n[f"AccP{tag}"] = f"{tq[t]['mcnemar_p_vs_original']['label_nopad']:.2f}"
    n["MaeProdOrig"], n["MaeProdLab"] = (f"{tq['products']['mae'][k]:.2f}" for k in ("original", "label_nopad"))

    # Strict mode (E17): mean prefill saved over five seeds, original layout, KV memory = working set.
    sm = summary("e17_strict_mode")["results"]
    m17 = lambda w, k: 100 * statistics.mean(r[k] for r in sm if r["workload"] == w)
    n["StrictHosp"], n["StrictHr"] = f"{m17('hospital', 'label_key_strict'):.1f}", f"{m17('hr', 'label_key_strict'):.1f}"
    n["StrictOursHosp"], n["StrictOursHr"] = f"{m17('hospital', 'label_key'):.1f}", f"{m17('hr', 'label_key'):.1f}"
    n["StrictEqRole"] = str(all(r["label_key_strict"] == r["role_salt"] for r in sm)).lower()

    # Capacity channel on vLLM (E18).
    cv = summary("e18_capacity_vllm")["results"]
    n["CapTrials"] = str(len(cv))
    n["CapExact"] = str(sum(r["missed_by_time"] == r["victim_prompts"] for r in cv))
    n["CapMaxN"] = str(max(r["victim_prompts"] for r in cv))
    n["CapBlocks"] = f"{cv[0]['capacity_blocks']:,}"

    # Ablation at the base setting.
    ab = {r["workload"]: r for r in summary("t14_ablation")["results"]}
    n["AblCOneOff"] = f"{100 * max(ab[w]['full'] - ab[w]['c1_off'] for w in WL):.1f}"
    n["AblCTwoOff"] = f"{100 * max(ab[w]['full'] - ab[w]['c2_off'] for w in WL):.1f}"
    n["AblPad"] = f"{100 * max(ab[w]['full'] - ab[w]['c2_pad'] for w in WL):.1f}"
    try:  # every query scheduled (open labels): where C1's per-span labels matter under up labels
        abs_ = {r["workload"]: r for r in summary("t14_ablation_sched")["results"]}
        n["AblCOneOffSched"] = f"{100 * max(abs_[w]['full'] - abs_[w]['c1_off'] for w in WL):.1f}"
        n["AblCTwoOffSched"] = f"{100 * max(abs_[w]['full'] - abs_[w]['c2_off'] for w in WL):.1f}"
    except (IndexError, KeyError):
        pass

    # Simulator vs vLLM.
    e02 = all_rows("e02_vllm_baselines")  # e02 (stock vLLM baselines) and e02b (ours and boundary salts, patched)
    n["SimVllmDiff"] = f"{100 * max(abs(r['rel_diff'] or 0) for r in e02):.2f}"

    # Repeated measurement (E15): 10 trials per guess with the cache reset and the victim rerun, 5 votes.
    rep = summary("e15_attack_repeat")["results"]
    pool = lambda pol, sc: [r for r in rep if r["policy"] == pol and r["scenario"] == sc]
    def adv(rs):
        tp = sum(r["tpr"] * r["n_pos"] for r in rs) / sum(r["n_pos"] for r in rs)
        fp = sum(r["fpr"] * r["n_neg"] for r in rs) / sum(r["n_neg"] for r in rs)
        return 100 * (tp - fp)
    n["RepNoneDiag"], n["RepNoneLay"] = f"{adv(pool('no_defense', 'diagnosis')):+.0f}", f"{adv(pool('no_defense', 'layoff')):+.0f}"
    n["RepOursDiag"], n["RepOursLay"] = f"{adv(pool('ours', 'diagnosis')):+.1f}", f"{adv(pool('ours', 'layoff')):+.1f}"
    n["RepOursServed"] = pct(max(r["true_hit_frac_pos"] for r in rep if r["policy"] == "ours"))
    n["RepPos"] = str(min(r["n_pos"] for r in rep))
    n["RepNoneTprMin"] = pct(min(r["tpr"] for r in rep if r["policy"] == "no_defense"))
    n["RepOursRateMax"] = pct(max(max(r["tpr"], r["fpr"]) for r in rep if r["policy"] == "ours"))

    # Hidden-filter leak of boundary salts, timed on vLLM (E16).
    fl = summary("e16_filter_attack")["results"]
    def rates(pol):
        rs = [r for r in fl if r["policy"] == pol]
        return (sum(r["tpr"] * r["n_pos"] for r in rs) / sum(r["n_pos"] for r in rs),
                sum(r["fpr"] * r["n_neg"] for r in rs) / sum(r["n_neg"] for r in rs), sum(r["n_pos"] + r["n_neg"] for r in rs))
    bt = [rates(x) for x in ("boundary_salt", "role_boundary_salt")]
    n["FiltBoundTpr"], n["FiltBoundFpr"] = pct(min(t for t, _, _ in bt)), pct(max(f for _, f, _ in bt), 1)
    fo = "ours_alias" if any(r["policy"] == "ours_alias" for r in fl) else "ours"
    n["FiltOursTpr"], n["FiltOursFpr"] = pct(rates(fo)[0]), pct(rates(fo)[1])
    n["FiltN"] = str(rates(fo)[2])

    # 64-token blocks on vLLM (E13, sensitivity run).
    b64 = summary("e13_block64")["results"]
    n["BsfSimDiff"] = f"{100 * max(abs(r['rel_diff'] or 0) for r in b64):.2f}"
    att = {(r["scenario"], r["policy"], r["known_after"]): r for r in summary("e13_block64_attack")["results"]}
    n["BsfDiagTpr"], n["BsfDiagFpr"] = pct(att[("diagnosis", "no_defense", 63)]["tpr"]), pct(att[("diagnosis", "no_defense", 63)]["fpr"], 1)
    n["BsfLayTpr"], n["BsfLayFpr"] = pct(att[("layoff", "no_defense", 63)]["tpr"]), pct(att[("layoff", "no_defense", 63)]["fpr"])
    n["BsfShortTpr"] = pct(att[("diagnosis", "no_defense", 15)]["tpr"])
    n["BsfShortServed"] = pct(att[("diagnosis", "no_defense", 15)]["true_hit_frac_pos"])
    n["BsfShortTop"] = pct(att[("diagnosis", "no_defense", 15)]["top1"])
    n["BsfOursTpr"] = pct(max(att[(s, "ours", 63)]["tpr"] for s in ("diagnosis", "layoff")))
    n["BsfOursServed"] = pct(max(att[(s, "ours", 63)]["true_hit_frac_pos"] for s in ("diagnosis", "layoff")))

    # Overhead and outputs.
    h = summary("t09_hash")
    per = [v["us_per_block_labeled"] - v["us_per_block_unlabeled"] for k, v in h.items() if k.startswith("patched")]
    n["HashUs"] = f"{max(per):.1f}"
    n["HashPct"] = pct(max(v["us_per_block_labeled"] / v["us_per_block_unlabeled"] - 1 for k, v in h.items()
                           if k.startswith("patched")))
    # Hit path on the GPU: engine-side TTFT of 2k-token hits, labeled (patched) vs unlabeled run.
    hits = {}
    for d in sorted((ROOT / "results" / "t09_hitpath").glob("2*/config.yaml")):
        try:
            df = load_requests("t09_hitpath", d.parent.name)
        except (EOFError, FileNotFoundError):
            continue
        if df.empty:
            continue
        lab = yaml.safe_load(d.read_text()).get("labeled")
        hits[lab] = df[(df.L == 2048) & (df.kind == "allowed")].ttft_server_ms.median()  # the latest run wins
        hits[("client", lab)] = df[(df.L == 2048) & (df.kind == "allowed")].ttft_client_ms.median()
    if {True, False} <= set(hits):
        n["HitLab"], n["HitUnl"] = f"{hits[True]:.1f}", f"{hits[False]:.1f}"
        n["HitClientDiff"] = f"{hits[('client', True)] - hits[('client', False)]:.1f}"
    stock = max(v["us_per_block_unlabeled"] for k, v in h.items() if k.startswith("stock"))
    n["HashVsStockUs"] = f"{max(v['us_per_block_labeled'] for k, v in h.items() if k.startswith('patched')) - stock:.1f}"
    ag = summary("t13_agreement")["label_nopad"]
    n["LayYesNo"], n["LayYesNoN"] = f"{ag['yes_no_agree']}/{ag['yes_no_n']}", str(ag["yes_no_n"])
    n["LayExact"], n["LayN"] = pct(ag["exact_rate"]), str(ag["n"])
    c1 = {(r["db"], r["rows"]): r for r in summary("e14_c1_cost")["results"]}
    n["ConeThousandMs"] = f"{c1[('hospital', 1000)]['ms_per_query']:.0f}"
    n["ConeMsPrompt"] = f"{c1[('hospital', 1000)]['us_per_prompt'] / 1000:.2f}"
    lay = [r for r in summary("c2_layout")["results"] if r["layout"] == "label_nopad"]
    n["LayoutMs"] = f"{1000 * max(r['layout_s'] for r in lay):.0f}"
    n["LayoutReqs"] = f"{lay[0]['requests']:,}"
    n["HashMsTwoK"] = f"{max(per) * 2048 / 16 / 1000:.2f}"

    # Eviction channel.
    ev = summary("e05_eviction")  # reuse rows: the final-C3 rerun, which skips the channel trials
    ch = [json.loads(q.read_text())["channel"] for q in sorted((ROOT / "results" / "e05_eviction").glob("2*/summary.json"))]
    plain = [r for r in [c for c in ch if c][-1] if not r["partitioned"]]
    n["EvExact"] = str(sum(r["attacker_prompts_missed"] == -(-r["victim_new_blocks"] // 4) for r in plain))
    n["EvTrials"] = str(len(plain))
    reuse = {(r["workload"], r["load"]): r for r in ev["reuse"]}
    n["EvCostHosp"] = f"{100 * (reuse[('hospital', 1.0)]['label_key'] - reuse[('hospital', 1.0)]['partitioned']):.1f}"
    n["EvCostHrTwo"] = f"{100 * (reuse[('hr', 2.0)]['label_key'] - reuse[('hr', 2.0)]['partitioned']):.0f}"
    worst = max(reuse.values(), key=lambda r: r["label_key"] - r["partitioned"])
    n["EvCostMax"] = f"{100 * (worst['label_key'] - worst['partitioned']):.1f}"
    n["EvCostMaxWl"] = {"hospital": "Hospital", "hr": "HR", "liu_movies": "Movies", "liu_products": "Products"}[worst["workload"]]
    n["EvCostMaxLoad"] = f"{worst['load']:g}"
    # C1 soundness by noninterference (E09).
    ni = summary("e09_noninterference")["results"]
    n["NiChecks"] = f"{sum(r['c1']['checks'] for r in ni):,}"
    n["NiQueries"] = str(len(ni))
    n["NiViol"] = str(sum(r["c1"]["violations"] for r in ni))
    n["NiNaiveViol"] = f"{sum(r['naive']['violations'] for r in ni):,}"
    n["NiNaiveFail"] = str(sum(r["naive"]["violations"] > 0 for r in ni))

    # Attacks on every policy through the same vLLM measurement (E08), when present.
    att = ROOT / "figures" / "paper_attack.csv"
    if att.exists():
        rows = {(r["policy"], r["scenario"]): r for r in csv.DictReader(open(att))}
        if ("ours", "diagnosis") in rows and ("ours", "layoff") in rows:
            for sc, tag in (("diagnosis", "Diag"), ("layoff", "Lay")):
                r = rows[("ours", sc)]
                n[f"Adv{tag}"] = f"{100 * float(r['advantage']):+.1f}"
                n[f"Adv{tag}Lo"], n[f"Adv{tag}Hi"] = f"{100 * float(r['adv_lo_cl']):.1f}", f"{100 * float(r['adv_hi_cl']):.1f}"
                n[f"Pos{tag}"] = r["n_pos"]
                n[f"Neg{tag}"] = r["n_neg"]
            n["ServedOurs"] = pct(max(float(rows[("ours", s)]["served_frac"]) for s in ("diagnosis", "layoff")))

    # Additional baselines and controls.
    zero = [m[(w, 0, "apc_off", "original")] / m[(w, 0, "apc_on", "original")] for w in
            {w for w, _, _, _ in m}]
    n["MotivApcZero"] = rng(zero, 1, r"$\times$")
    n["MotivApcMax"] = f"{max(on):.1f}" + r"$\times$"
    a2all, _ = merged_attack("a2_attack")
    d = a2all[(a2all.scenario == "diagnosis") & (a2all["mode"] == "single_shot")]
    z = d[(d.known_after == 0) & (d.delay_s == 0) & (d.bg_qps == 0)].iloc[0]
    n["AttAlignZero"] = pct(z.tpr)
    n["AttAlignZeroServed"], n["AttAlignZeroTop"] = pct(z.true_hit_frac_pos), pct(z.top1)
    n["AttLoadFpr"] = pct(d[(d.bg_qps == 4)].iloc[0].fpr)
    n["AttLoadTpr"] = pct(d[(d.bg_qps == 4)].iloc[0].tpr)
    diff = (ROOT / "patches" / "vllm" / "label_key.diff").read_text().splitlines()
    n["PatchLines"] = str(sum(l.startswith("+") and not l.startswith("+++") for l in diff))
    n["PatchFiles"] = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}[sum(l.startswith("diff --git") for l in diff)]
    fz = summary("e10_c1_fuzz")
    n["FuzzCases"], n["FuzzNaive"] = str(fz["checked"]), str(fz["columns_only_violating_cases"])
    f2 = summary("e27_fuzz_two_tables")  # two tables with different random policies per role and table
    assert f2["c1_violating_cases"] == 0 and f2["premise_failures"] == 0
    n["FuzzTwoCases"], n["FuzzTwoNaive"] = str(f2["checked"]), str(f2["columns_only_violating_cases"])
    n["FuzzTwoNonEmpty"] = str(f2.get("nonempty", f2["checked"]))
    m2p = sorted((ROOT / "results" / "e27_mutation_two_tables").glob("2*/summary.json"))
    if m2p and "killed" in json.loads(m2p[-1].read_text())["results"]:
        m2 = json.loads(m2p[-1].read_text())["results"]
        r2 = {k: v for k, v in m2.items() if isinstance(v, dict) and k != "none"}
        n["MutTwoKilled"] = str(sum(v["failing_cases"] > 0 for v in r2.values()))
        # Rules no fuzzer kills, in prose (name them rather than call them implied).
        r1 = {k: v for k, v in summary("e22_mutation")["results"].items() if isinstance(v, dict) and k != "none"}
        prose = {"where_flow": "the filter flow", "on_flow": "the join-condition flow", "group_flow": "the GROUP BY flow",
                 "rls_flow": "the row-policy flow", "row_label": "the row label", "scope": "the scan scope",
                 "agg_scope": "the aggregate's scope", "template_flow": "the template's flow",
                 "error_flow": "the computed-argument rule", "barrier": "the security barrier"}
        alive = [k for k in r1 if r1[k]["failing_cases"] == 0 and r2.get(k, {"failing_cases": 0})["failing_cases"] == 0]
        n["MutEither"] = str(len(r1) - len(alive))
        n["MutSurvivors"] = (", ".join(prose[k] for k in alive[:-1]) + " and " + prose[alive[-1]]) if len(alive) > 1 \
            else (prose[alive[0]] if alive else "none")
        n["MutSurvivorsN"] = str(len(alive))
    sq = summary("e11_sql_attack")["results"]
    n["SqlNone"] = pct(min(r["key_tpr"] for r in sq if r["policy"] == "no_defense" and r["key_tpr"] is not None))
    n["SqlActivity"] = pct(next(r["key_tpr"] for r in sq if r["policy"] == "label_key" and r["case"] == "activity"))
    n["SqlBoundFilter"] = pct(min(r["key_tpr"] for r in sq if r["case"] == "filter_nonempty"
                                  and r["policy"] in ("boundary_salt", "role_boundary_salt")))
    n["SqlOursMax"] = pct(max(r["key_tpr"] or 0 for r in sq if r["policy"] == "label_key"
                              and r["case"] not in ("activity", "template")))
    k = {(r["case"], r["policy"]): r["key_tpr"] for r in sq}
    n["SqlTemplateOurs"], n["SqlTemplateStrict"] = pct(k[("template", "label_key")]), pct(k[("template", "label_key_strict")])
    n["SqlTemplateRole"] = pct(k[("template", "role_salt")])
    n["SqlUserRlsDbRole"], n["SqlUserRlsOurs"] = pct(k[("user_rls", "dbrole_salt")]), pct(k[("user_rls", "label_key")])
    n["SqlStrictMax"] = pct(max(r["key_tpr"] or 0 for r in sq if r["policy"] == "label_key_strict"))
    # Gap to per-role keys over the matrix, every baseline at its best of three layouts (s6_fair_layouts).
    s6 = best_layouts(all_rows("s6_fair_layouts"))  # s6 and s6b (Movies and Products at 3 roles)
    n["GapSettings"] = str(len(s6))
    gaps = sorted(100 * (r["label_key"] - r["role_salt"]) for r in s6)
    n["NoneGapMatrixMax"] = f"{max(100 * (r['no_defense'] - r['label_key']) for r in s6):.1f}"
    n["GapUnderHalf"] = str(sum(g < 0.5 for g in gaps))
    n["OursLabelOrder"] = pct(sum(r["label_key_layout"] == "label_nopad" for r in s6) / len(s6))
    raw6 = all_rows("s6_fair_layouts")
    by = defaultdict(dict)
    for r in raw6:
        by[(r["workload"], r["n_users"], r["n_roles"], r["overlap"], r["load"])][r["layout"]] = r["label_key"]
    for w, tag in (("hospital", "Hosp"), ("hr", "Hr"), ("liu_movies", "Mov"), ("liu_products", "Prod")):
        d = [100 * (v["label_nopad"] - v["ggr"]) for k, v in by.items() if k[0] == w]
        n[f"LabVsGgr{tag}"] = f"{statistics.median(d):+.1f}".replace("-", "$-$")
    allg = [100 * (v["label_nopad"] - v["ggr"]) for v in by.values()]
    n["LabVsGgrLo"], n["LabVsGgrHi"] = f"{min(allg):+.1f}".replace("-", "$-$"), f"{max(allg):+.1f}"
    n["LabVsOrigMax"] = f"{max(100 * (v['label_nopad'] - v['original']) for v in by.values()):.0f}"
    n["VsBlockMinBest"] = f"{100 * min(r['label_key'] / r['oracle_block'] for r in s6):.1f}"
    n["GapRoleMin"] = f"{min(gaps):.1f}"
    n["GapRoleMed"], n["GapRoleMax"] = f"{statistics.median(gaps):.1f}", f"{max(gaps):.1f}"
    n["GapRolePninety"] = f"{np.percentile(gaps, 90):.1f}"
    med = lambda rs: f"{statistics.median(100 * (r['label_key'] - r['role_salt']) for r in rs):.1f}"
    for ov, tag in ((0.2, "Lo"), (0.5, "Mid"), (0.8, "Hi")):
        n[f"GapOv{tag}"] = med([r for r in s6 if r["overlap"] == ov])
        n[f"GapOvProd{tag}"] = med([r for r in s6 if r["overlap"] == ov and r["workload"] == "liu_products"])
    for nu, tag in ((4, "Lo"), (16, "Mid"), (64, "Hi")):
        n[f"GapUsers{tag}"] = med([r for r in s6 if r["n_users"] == nu])
    for w, tag in (("hospital", "Hosp"), ("hr", "Hr"), ("liu_movies", "Mov"), ("liu_products", "Prod")):
        g = [100 * (r["label_key"] - r["role_salt"]) for r in s6 if r["workload"] == w]
        n[f"GapMed{tag}"], n[f"GapNinety{tag}"] = f"{statistics.median(g):.1f}", f"{np.percentile(g, 90):.1f}"
    n["GapHr"], n["GapProd"] = n["GapMedHr"], n["GapMedProd"]
    others = [float(n[f"GapMed{t}"]) for t in ("Hosp", "Hr", "Mov")]
    n["GapMedOtherLo"], n["GapMedOtherHi"] = f"{min(others):.1f}", f"{max(others):.1f}"
    s1 = [r for r in summary("s1_baselines")["results"] if r["layout"] == "label_nopad"]
    rb = sorted(100 * (r["label_key"] - r["role_boundary_salt"]) for r in s1)
    n["GapRbsMed"], n["GapRbsMax"] = f"{statistics.median(rb):.1f}", f"{max(rb):.1f}"
    n["RbsGainMax"] = f"{max(100 * (r['role_boundary_salt'] - r['role_salt']) for r in s1):.1f}"
    try:
        s5 = [r for r in summary("s5_rows")["results"] if r["rows_per_query"] == 1000 and r["layout"] == "label_nopad"
              and r["n_roles"] == BASE_R[r["workload"]]]
        for p, key in (("label_key", "Ours"), ("role_salt", "Role"), ("isolation", "User")):
            n[f"Rows{key}"] = pct(statistics.mean(r[p] for r in s5))
    except (IndexError, FileNotFoundError, StopIteration, statistics.StatisticsError):
        n.update({"RowsOurs": "--", "RowsRole": "--", "RowsUser": "--"})
    n["EvNonEmpty"] = str(sum(r["victim_rows"] > 0 and r["attacker_prompts_missed"] == -(-r["victim_new_blocks"] // 4)
                              for r in plain))
    v2o = {}
    for d in sorted((ROOT / "results" / "t09_outputs").glob("2026111[7-9]*/config.yaml")):
        c = yaml.safe_load(d.read_text())
        if c.get("server_tag") == "stock":  # the stock baseline runs, compared separately
            continue
        if (ROOT / "results_raw" / "t09_outputs" / d.parent.name / "requests.jsonl.gz").exists():
            v2o[(bool(c["labeled"]), bool(c.get("reset_each")))] = d.parent.name
    if len(v2o) == 4:  # reader keys (ours_alias) vs no labels, with and without a reset per request
        o = compare_outputs(v2o[(True, False)], v2o[(False, False)])
        r = compare_outputs(v2o[(True, True)], v2o[(False, True)])
        n["OutputResetSame"], n["OutputResetN"] = f"{r['identical']:,}", f"{r['n']:,}"
        n["OutputFlip"] = pct(1 - o["rate"], 1)
    # Timing (paper_timing.csv: the main idle runs, and a background-load run when present).
    tm = list(csv.DictReader(open(ROOT / "figures" / "paper_timing.csv")))
    get = lambda L, kind, bg="0": next((r for r in tm if int(r["L"]) == L and r["kind"] == kind
                                        and r.get("bg", "0") == bg), None)
    for L, tag in ((1024, "One"), (2048, "Two")):
        r = get(L, "cold")
        n[f"Tost{tag}Lo"], n[f"Tost{tag}Hi"] = f"{float(r['diff_lo90']):+.2f}", f"{float(r['diff_hi90']):+.2f}"
        n[f"Auc{tag}"] = f"{float(r['auc']):.2f}"
    srv = [get(L, "cold") for L in (1024, 2048)]
    n["SrvLo"] = f"{min(float(r['srv_lo90']) for r in srv):+.2f}"
    n["SrvHi"] = f"{max(float(r['srv_hi90']) for r in srv):+.2f}"
    n["SrvAuc"] = f"{max(float(r['srv_auc']) for r in srv):.2f}"
    n["TimingN"] = f"{int(get(2048, 'cold')['n']):,}"
    n["TimingHit"] = f"{float(get(1024, 'allowed')['p50']):.0f}--{float(get(2048, 'allowed')['p50']):.0f}"
    for L, tag in ((1024, "One"), (2048, "Two")):
        r = get(L, "cold")
        n[f"Srv{tag}Lo"], n[f"Srv{tag}Hi"] = f"{float(r['srv_lo90']):+.2f}", f"{float(r['srv_hi90']):+.2f}"
        kp = float(r['ks_p_cold_vs_denied'])
        n[f"Ks{tag}"] = r"$<$0.001" if kp < 0.001 else f"{kp:.3f}"
    for bgtag, key in (("1", "Bg"), ("b64", "Bsf")):
        rs = [get(L, "cold", bgtag) for L in (1024, 2048)]
        ok = all(rs)
        f = lambda col, agg: f"{agg(float(r[col]) for r in rs):+.2f}" if ok else "--"
        n[f"Tost{key}Lo"], n[f"Tost{key}Hi"] = f("diff_lo90", min), f("diff_hi90", max)
        n[f"Srv{key}Lo"], n[f"Srv{key}Hi"] = f("srv_lo90", min), f("srv_hi90", max)
        n[f"Auc{key}"] = f"{max(max(float(r['auc']), float(r['srv_auc'])) for r in rs):.2f}" if ok else "--"
        for r, L in zip(rs, ("One", "Two")):
            n[f"Srv{key}{L}Lo"] = f"{float(r['srv_lo90']):+.2f}" if r else "--"
            n[f"Srv{key}{L}Hi"] = f"{float(r['srv_hi90']):+.2f}" if r else "--"
            n[f"Ks{key}{L}"] = f"{float(r['ks_p_cold_vs_denied']):.3f}" if r else "--"
    n["AucHiMax"] = f"{max(float(get(L, 'cold')['auc_hi95']) for L in (1024, 2048)):.2f}"
    # E23: 4k and ~8k tokens, and the real probe's shape (allowed prefix, then a denied vs. never-computed block).
    tl = ROOT / "figures" / "paper_timing_long.csv"
    if tl.exists():
        rs = list(csv.DictReader(open(tl)))
        full, tail = [r for r in rs if r["shape"] == "full"], [r for r in rs if r["shape"] == "tail"]
        for tag, part in (("Long", full), ("Tail", tail)):
            n[f"{tag}Lo"] = f"{min(min(float(r['diff_lo90']), float(r['srv_lo90'])) for r in part):+.2f}"
            n[f"{tag}Hi"] = f"{max(max(float(r['diff_hi90']), float(r['srv_hi90'])) for r in part):+.2f}"
        n["LongAucMax"] = f"{max(max(float(r['auc']), float(r['srv_auc'])) for r in rs):.2f}"
        n["LongAucHiMax"] = f"{max(float(r['auc_hi95']) for r in rs):.2f}"
        n["LongKsMin"] = f"{min(float(r['ks_p']) for r in rs):.2f}"
        n["LongMissMs"] = f"{max(float(r['miss_p50']) for r in full):,.0f}"
        n["LongN"] = str(min(int(r["n_miss"]) for r in rs))
    v2_numbers(n)
    return n


def v2_numbers(n: dict) -> None:
    """C3 v2 (reader-key aliases) with up labels (default: activity visible only to roles above the issuer) and
    open labels (opt-in). Up* and Open* macros; per-role keys at their best of three orders, ours label-aware."""
    W = (("hospital", "Hosp"), ("hr", "Hr"), ("liu_movies", "Mov"), ("liu_products", "Prod"))
    s4 = [r for r in best_layouts(summary("s4_seeds_rows")["results"]) if r["n_roles"] == BASE_R[r["workload"]]]
    m4 = lambda w, p: 100 * statistics.mean(r[p] for r in s4 if r["workload"] == w)
    for w, t in W:
        n[f"SaveUp{t}"], n[f"SaveOpen{t}"] = f"{m4(w, 'label_alias_up'):.0f}", f"{m4(w, 'label_alias'):.0f}"
        n[f"BaseUpRole{t}"] = f"{m4(w, 'label_alias_up') - m4(w, 'role_salt'):.1f}"
        n[f"BaseOpenRole{t}"] = f"{m4(w, 'label_alias') - m4(w, 'role_salt'):.1f}"
    n["UpNoneGapMax"] = f"{max(m4(w, 'no_defense') - m4(w, 'label_alias_up') for w, _ in W):.1f}"
    # The prefill left to compute, as a multiple of no defense's (points hide this ratio).
    n["UpComputeProd"] = f"{(100 - m4('liu_products', 'label_alias_up')) / (100 - m4('liu_products', 'no_defense')):.2f}"
    n["OpenNoneGapMax"] = f"{max(m4(w, 'no_defense') - m4(w, 'label_alias') for w, _ in W):.1f}"
    s6 = best_layouts([r for r in all_rows("s6_fair_layouts") if "label_alias_up" in r])  # the v2 runs (s6, s6b)
    n["UpSettings"] = str(len(s6))
    gap = lambda r, k="label_alias_up": 100 * (r[k] - r["role_salt"])
    for w, t in W:
        g = [gap(r) for r in s6 if r["workload"] == w]
        go = [gap(r, "label_alias") for r in s6 if r["workload"] == w]
        n[f"UpGapMed{t}"], n[f"UpGapNinety{t}"] = f"{statistics.median(g):.1f}", f"{np.percentile(g, 90):.1f}"
        n[f"OpenGapMed{t}"] = f"{statistics.median(go):.1f}"
    n["UpGapMax"] = f"{max(gap(r) for r in s6):.1f}"
    oth = [float(n[f"UpGapMed{t}"]) for _, t in W if t != "Prod"]
    n["UpGapMedOtherLo"], n["UpGapMedOtherHi"] = f"{min(oth):.1f}", f"{max(oth):.1f}"
    n["UpGapNeg"] = str(sum(gap(r) < -0.05 for r in s6))
    n["UpGapWorst"] = f"{-min(gap(r) for r in s6):.1f}"
    n["UpSameOrderMin"] = f"{min(100 * (r['label_alias_up'] - r['role_salt']) for r in all_rows('s6_fair_layouts') if 'label_alias_up' in r and r['layout'] == 'label_nopad'):.1f}"
    n["UpNoneGapMatrixMax"] = f"{max(100 * (r['no_defense'] - r['label_alias_up']) for r in s6):.1f}"
    n["OpenVsKeyMax"] = f"{max(100 * (r['label_alias'] - r['label_key']) for r in s6):.1f}"
    for nu, t in ((4, "Lo"), (16, "Mid"), (64, "Hi")):
        n[f"UpGapUsers{t}"] = f"{statistics.median(gap(r) for r in s6 if r['n_users'] == nu):.1f}"
    for ld, t in ((0.5, "Lo"), (1.0, "Mid"), (2.0, "Hi")):
        n[f"UpGapLoad{t}"] = f"{statistics.median(gap(r) for r in s6 if r['load'] == ld):.1f}"
    s2r = [r for r in summary("s2_context")["results"] if r["layout"] == "label_nopad" and r["n_roles"] == BASE_R[r["workload"]]]
    mean2 = lambda p, **c: statistics.mean(r[p] for r in s2r if all(r[k] == v for k, v in c.items()))
    n["CtxUp"] = f"{100 * (1 - mean2('label_alias_up', block=16, context_tokens=2048)):.1f}"
    n["CtxOpen"] = f"{100 * (1 - mean2('label_alias', block=16, context_tokens=2048)):.1f}"
    n["BlkUp"] = pct(mean2("label_alias_up", block=64, context_tokens=0))
    rp = [r for r in summary("e24_policy_sweep")["results"] if "label_alias_up" in r]
    for w, t in W:
        if w == "hr":
            continue
        rs = [r for r in rp if r["workload"] == w]
        n[f"RandUp{t}"] = f"{statistics.median(100 * (r['label_alias_up'] - r['role_salt']) for r in rs):.1f}"
        n[f"RandOpen{t}"] = f"{statistics.median(100 * (r['label_alias'] - r['role_salt']) for r in rs):.1f}"
    n["RandUpNeg"] = pct(sum(r["label_alias_up"] < r["role_salt"] - 0.0005 for r in rp) / len(rp))
    n["RandUpNegSame"] = str(sum(r["label_alias_up"] < r["role_salt_label_nopad"] - 0.0005 for r in rp))
    n["RandUpWorst"] = f"{100 * max(r['role_salt'] - r['label_alias_up'] for r in rp if r['workload'] != 'hr'):.1f}"
    n["RandUpChain"] = pct(sum(any(len(v) > 1 for v in r["up_sets"].values()) for r in rp) / len(rp))
    ea = [r for r in summary("e21_activity")["results"] if "label_alias_up" in r]
    am = lambda w, f, k: 100 * statistics.mean(r[k] for r in ea if r["workload"] == w and r["registered"] == f)
    for w, t in W:
        for f, ft in ((0.0, "Zero"), (0.5, "Half"), (1.0, "Full")):
            n[f"ActUp{t}{ft}"] = f"{am(w, f, 'label_alias_up') - am(w, f, 'role_salt_best'):.1f}"
            n[f"ActOpen{t}{ft}"] = f"{am(w, f, 'label_alias') - am(w, f, 'role_salt_best'):.1f}"
    fs = sorted({r["registered"] for r in ea})
    n["ActOpenNoneMax"] = f"{max(abs(am(w, f, 'label_alias') - am(w, f, 'no_defense')) for w, _ in W for f in fs):.1f}"
    # Fig. crossrole: prefill saved as a share of no defense's, per seed, then the mean (as in Fig. matrix).
    rel = lambda w, f, k: statistics.mean(100 * r[k] / r["no_defense"] for r in ea
                                          if r["workload"] == w and r["registered"] == f)
    for w, t in W:
        for f, ft in ((0.0, "Zero"), (0.5, "Half"), (1.0, "Full")):
            n[f"ActRelOurs{t}{ft}"] = f"{rel(w, f, 'label_alias_up'):.1f}"
            n[f"ActRelRole{t}{ft}"] = f"{rel(w, f, 'role_salt_best'):.1f}"
    n["ActRelHrMin"] = f"{min(rel('hr', f, k) for f in fs for k in ('label_alias_up', 'role_salt_best')):.1f}"
    cr = [am(w, 0.0, "label_alias_up_cross_req") for w, _ in W]
    n["ActUpCrossLo"], n["ActUpCrossHi"] = f"{min(cr):.0f}", f"{max(cr):.0f}"
    n["ActUpCrossProd"] = f"{am('liu_products', 0.0, 'label_alias_up_cross_req'):.0f}"
    sq = summary("e11_sql_attack")["results"]
    k = {(r["case"], r["policy"]): r["key_tpr"] or 0 for r in sq}
    n["SqlUpMax"] = pct(max(v for (c, p), v in k.items() if p == "label_alias_up"))
    n["SqlOpenActivity"] = pct(k[("activity", "label_alias")])
    n["SqlOpenTemplate"] = pct(k[("template", "label_alias")])
    # Fig. matrix: every defense against every SQL attack, and reuse as a share of no defense's (best layouts).
    n["SqlPiiAgg"], n["SqlPiiFilter"] = pct(k[("aggregate", "safekv_pii")]), pct(k[("filter_nonempty", "safekv_pii")])
    n["SqlPromptActivity"] = pct(k[("activity", "readerset_salt")])
    share = lambda w, p: statistics.mean(100 * r[p] / r["no_defense"] for r in s4 if r["workload"] == w)
    for p, t in (("label_alias_up", "Ours"), ("role_salt", "Role"), ("isolation", "User"), ("safekv_pii", "Pii"),
                 ("readerset_salt", "Prompt"), ("boundary_salt", "Bound"), ("solidarity", "Sol")):
        n[f"Mx{t}"] = f"{statistics.mean(share(w, p) for w, _ in W):.1f}"
        n[f"Mx{t}Prod"] = f"{share('liu_products', p):.1f}"
    try:
        e2 = [r for p in sorted((ROOT / "results" / "e02_vllm_baselines").glob("2*/summary.json"))
              for r in json.loads(p.read_text())["results"] if r["policy"] == "ours_alias"]
        n["AliasSimDiff"] = f"{100 * max(abs(r['rel_diff']) for r in e2):.2f}"
        n["AliasMismatch"] = str(sum(r["requests_mismatched"] for r in e2))
        n["AliasReq"] = f"{sum(r['requests'] for r in e2):,}"
    except (IndexError, ValueError):
        pass
    try:
        ad = summary("e33_adaptive_fuzz")
        n["AdaptCases"], n["AdaptPrompts"] = str(ad["cases"]), str(ad["with_prompts"])
        n["AdaptOpen"], n["AdaptStrict"], n["AdaptUp"] = (str(ad[f"{a}_violating_cases"]) for a in ("open", "strict", "up"))
        # Cases where some plan's issuer has a role above it and prompts are sent.
        n["AdaptCross"] = str(sum(r["open_prompts"] > 0 and any(len(r["up_sets"][i]) > 1 for i, _ in r["plans"])
                                  for r in ad["results"]))
    except (IndexError, KeyError):
        pass
    try:
        a2 = summary("e33b_adaptive_fuzz_two_tables")
        n["AdaptTwoCases"] = str(a2["cases"])
        n["AdaptTwoUp"] = str(a2["up_violating_cases"])
        n["AdaptTwoMulti"] = str(a2["multirole_violating_cases"])
        n["AdaptTwoPredcols"] = str(a2["up_predcols_violating_cases"])
        n["AdaptTwoAnypred"] = str(a2["up_anypred_violating_cases"])
        n["AdaptTwoOpen"] = str(a2["open_violating_cases"])
    except (IndexError, KeyError):
        pass
    try:
        ai = summary("e36_alias_insert")
        ins = [ai[f"insert_alias_{k}_us"] for k in ("absent", "one_block", "two_blocks")]
        n["AliasInsLo"], n["AliasInsHi"] = f"{min(ins):.0f}", f"{max(ins):.0f}"
        n["AliasInsVllmSpread"] = f"{max(ai[f'insert_{k}_us'] for k in ('absent', 'one_block', 'two_blocks')) - min(ai[f'insert_{k}_us'] for k in ('absent', 'one_block', 'two_blocks')):.0f}"
    except (IndexError, KeyError):
        pass
    try:
        hb = summary("e35_alias_hash")
        # Lookup path: the own key costs the same whatever the number of readers; aliases only for computed blocks.
        n["OwnKeyUs"] = f"{max(hb[f'readers{k}_2048'] for k in (1, 3, 21)) - hb['unlabeled_2048']:.1f}"
        n["AliasPerReaderUs"] = f"{hb['alias_hash_readers21_2048'] / 21:.1f}"
        n["AliasTwentyOneUs"] = f"{hb['alias_hash_readers21_2048']:.0f}"
    except (IndexError, KeyError):
        pass
    try:
        from pacache.analysis.paper_data import equivalence
        from pacache.analysis.paper_data import final_runs
        runs = [p.parent for p in final_runs(ROOT / "results" / "e34_timing_v2")]
        lo, hi, aucs, srv, al, held, aucs_h = [], [], [], [], [], [], []
        for d in runs:
            df = load_requests("e34_timing_v2", d.name)
            for L in (1024, 2048):
                x = df[df.L == L]
                e = equivalence(x[x.kind == "cold"].ttft_client_ms.values, x[x.kind == "denied"].ttft_client_ms.values)
                es = equivalence(x[x.kind == "cold"].ttft_server_ms.values, x[x.kind == "denied"].ttft_server_ms.values)
                lo += [e["diff_lo90"]]; hi += [e["diff_hi90"]]; aucs += [e["auc"]]; srv += [es["diff_lo90"], es["diff_hi90"]]
                al += [abs(x[x.kind == "alias"].ttft_server_ms.median() - x[x.kind == "allowed"].ttft_server_ms.median())]
                if (x.kind == "held").any():  # a reader of the requester's block already holds it
                    e = equivalence(x[x.kind == "cold"].ttft_client_ms.values, x[x.kind == "held"].ttft_client_ms.values)
                    held += [e["diff_lo90"], e["diff_hi90"]]; aucs_h += [e["auc"]]
                    es = equivalence(x[x.kind == "cold"].ttft_server_ms.values, x[x.kind == "held"].ttft_server_ms.values)
                    held += [es["diff_lo90"], es["diff_hi90"]]
            x = df[df.kind.isin(["cold_tail", "denied_tail"])]
            if len(x):
                e = equivalence(x[x.kind == "cold_tail"].ttft_client_ms.values, x[x.kind == "denied_tail"].ttft_client_ms.values)
                lo += [e["diff_lo90"]]; hi += [e["diff_hi90"]]; aucs += [e["auc"]]
        n["VtwoTimLo"], n["VtwoTimHi"] = f"{min(lo):+.2f}", f"{max(hi):+.2f}"
        n["VtwoSrvLo"], n["VtwoSrvHi"] = f"{min(srv):+.2f}", f"{max(srv):+.2f}"
        n["VtwoAuc"] = f"{max(aucs):.2f}"
        n["VtwoAliasHit"] = f"{max(al):.2f}"
        n["VtwoTimN"] = str(len(runs))
        if held:
            n["VtwoHeldLo"], n["VtwoHeldHi"] = f"{min(held):+.2f}", f"{max(held):+.2f}"
            n["VtwoHeldAuc"] = f"{max(aucs_h):.2f}"
    except (IndexError, KeyError, FileNotFoundError, ValueError, AttributeError):  # runs still in progress
        pass
    try:  # E37: e23's long prompts and probe shape on the final patch with reader keys
        from pacache.analysis.paper_data import equivalence
        d = sorted(p.parent for p in (ROOT / "results" / "e37_timing_long_v2").glob("2*/config.yaml"))[-1]
        df = load_requests("e37_timing_long_v2", d.name)
        lo, hi, au = [], [], []
        pairs = [(df[df.L == L], "cold", k) for L in sorted(df[df.kind == "cold"].L.unique()) for k in ("denied", "held")]
        pairs += [(df, "cold_tail", "denied_tail")]
        for x, a, b in pairs:
            for col in ("ttft_client_ms", "ttft_server_ms"):
                e = equivalence(x[x.kind == a][col].values, x[x.kind == b][col].values)
                lo.append(e["diff_lo90"]); hi.append(e["diff_hi90"]); au.append(e["auc"])
        n["LongVtwoLo"], n["LongVtwoHi"], n["LongVtwoAuc"] = f"{min(lo):+.2f}", f"{max(hi):+.2f}", f"{max(au):.2f}"
    except (IndexError, KeyError, FileNotFoundError, ValueError, AttributeError):
        pass
    try:  # E40: the refresh attack on vLLM (best slack), and E41: replays under KV pressure vs. the simulator
        rows = [r for p in sorted((ROOT / "results" / "e40_refresh_vllm").glob("2*/summary.json"))
                for r in json.loads(p.read_text())["results"]]
        best = lambda pol, mode, t="": max(r[f"tpr{t}"] - r[f"fpr{t}"] for r in rows
                                           if r["policy"] == pol and r["server_refresh"] == mode)
        n["RefVllmAll"], n["RefVllmFix"] = pct(best("ours", "all")), pct(best("ours", "label"))
        n["RefVllmAllTime"], n["RefVllmFixTime"] = pct(best("ours", "all", "_time")), pct(best("ours", "label", "_time"))
        n["RefVllmRole"], n["RefVllmNone"] = pct(best("role_salt", "label")), pct(best("no_defense", "label"))
        n["RefVllmTrials"] = str(rows[0]["n_pos"] + rows[0]["n_neg"])
        n["RefVllmSlacks"] = str(len({r["slack"] for r in rows}))
        rp = [{**r, "server_refresh": yaml.safe_load((p.parent / "config.yaml").read_text())["server_refresh"]}
              for p in sorted((ROOT / "results" / "e41_refresh_replay").glob("2*/summary.json"))
              for r in json.loads(p.read_text())["results"]]
        n["RefReplayDiff"] = f"{100 * max(abs(r['rel_diff']) for r in rp):.2f}"
        sv = {(r["workload"], r["server_refresh"]): r["vllm_saved_frac"] for r in rp}  # the latest run per cell
        cost = [100 * (sv[(w, "all")] - sv[(w, "label")]) for w, m in sv if m == "all" and (w, "label") in sv]
        n["RefVllmCostMax"] = f"{max(cost):.1f}"
    except (IndexError, KeyError, ValueError, FileNotFoundError):
        pass
    try:  # E42: the in-use pinning channel on vLLM (best flood size)
        rows = [r for p in sorted((ROOT / "results" / "e42_pinning_vllm").glob("2*/summary.json"))
                for r in json.loads(p.read_text())["results"]]
        best = lambda pol: max(r["tpr"] - r["fpr"] for r in rows if r["policy"] == pol and r.get("server_refresh") != "copy")
        n["PinVllmOurs"], n["PinVllmRole"], n["PinVllmNone"] = pct(best("ours")), pct(best("role_salt")), pct(best("no_defense"))
        n["PinVllmTrials"] = str(rows[0]["n_pos"] + rows[0]["n_neg"])
        n["PinVllmOverlap"] = pct(min(r["overlap_frac"] for r in rows))
    except (IndexError, KeyError, ValueError, FileNotFoundError):
        pass
    try:  # E38: the LRU refresh channel of reader keys and the label-scoped refresh
        rf = summary("e38_refresh")
        adv = lambda pol, sc="refresh": max(r["tpr"] - r["fpr"] for r in rf["attack"]
                                            if r["policy"] == pol and r.get("scenario", "refresh") == sc)
        n["RefAdvAlias"], n["RefAdvFix"] = pct(adv("label_alias_refreshall")), pct(adv("label_alias"))
        n["RefAdvRole"], n["RefAdvNone"] = pct(adv("role_salt")), pct(adv("no_defense"))
        n["RefTrials"] = str(rf["attack"][0]["n_pos"] + rf["attack"][0]["n_neg"])
        cells = defaultdict(list)
        for r in rf["cost"]:
            cells[(r["workload"], r["load"])].append(r["label_alias_refreshall"] - r["label_alias"])
        cost = {k: 100 * statistics.mean(v) for k, v in cells.items()}
        n["RefCostMax"] = f"{max(cost.values()):.1f}"
        n["RefCostMaxWl"] = {"hospital": "Hospital", "hr": "HR", "liu_movies": "Movies",
                             "liu_products": "Products"}[max(cost, key=cost.get)[0]]
        n["RefCostLoads"] = "--".join(f"{x:g}" for x in sorted({k[1] for k in cost}))
        n["RefCostMaxLoad"] = f"{max(cost, key=cost.get)[1]:g}"
        # The capacity scenario (the hit saves allocations) and copy-on-up-hit.
        n["CapChoiceOurs"], n["CapChoiceRole"] = pct(adv("label_alias", "capacity")), pct(adv("role_salt", "capacity"))
        n["CapChoiceCopy"], n["RefAdvCopy"] = pct(adv("label_alias_copy", "capacity")), pct(adv("label_alias_copy"))
        cc = defaultdict(list)
        for r in rf["cost"]:
            if "label_alias_copy" in r:
                cc[(r["workload"], r["load"])].append(r["label_alias"] - r["label_alias_copy"])
        cc = {k: 100 * statistics.mean(v) for k, v in cc.items()}
        n["CopyCostMax"] = f"{max(cc.values()):.1f}"
        n["CopyCostMaxLoad"] = f"{max(cc, key=cc.get)[1]:g}"
        n["CopyCostBase"] = f"{max(v for k, v in cc.items() if k[1] == 1.0):.1f}"
        n["CopyCostLow"] = f"{max(v for k, v in cc.items() if k[1] == 0.5):.1f}"
    except (IndexError, KeyError, FileNotFoundError):
        pass


def e43(n: dict) -> None:
    """Denied minus cold at the client when each trial's first request opens its own connection."""
    from scipy.stats import ks_2samp

    runs = sorted((ROOT / "results" / "e43_timing_client_check").glob("2*/config.yaml"))
    runs = [d for d in runs if (ROOT / "results_raw" / "e43_timing_client_check" / d.parent.name / "requests.jsonl.gz").exists()]
    runs = [d for d in runs if not yaml.safe_load(d.read_text()).get("client_modes")]  # interleaved runs: e45
    if not runs:
        return
    dfs = [load_requests("e43_timing_client_check", d.parent.name) for d in runs]
    for L, key in ((2048, "Two"), (7936, "Eight")):
        x = [df for df in dfs if (df.L == L).any()][-1]  # the latest run with this length
        x = x[x.L == L]
        u, v = x[x.kind == "cold"].ttft_client_ms.values, x[x.kind == "denied"].ttft_client_ms.values
        n[f"Fresh{key}Diff"] = f"{float(np.median(v) - np.median(u)):+.2f}"
        n[f"Fresh{key}Ks"] = f"{ks_2samp(u, v).pvalue:.2g}"
        n[f"Fresh{key}Reps"] = str(len(u))
    n["FreshReps"] = n["FreshTwoReps"]


def e44(n: dict) -> None:
    """What copy-on-up-hit (and recomputing instead) costs at the base setting, by KV pressure, and
    over random policies; prefill saved as a share of no defense's, per-role keys at their best of three layouts."""
    import collections
    try:
        rows = summary("e44_uphit_matrix")["results"]
        pol = summary("e44_uphit_policies")["results"]
    except (IndexError, KeyError, FileNotFoundError):
        return
    best = collections.defaultdict(dict)
    for r in rows:
        k = (r["workload"], r["n_roles"], r["load"], r["seed"])
        for p in ("no_defense", "role_salt"):
            best[k][p] = max(best[k].get(p, 0.0), r[p])
        if r["layout"] == "label_nopad":
            for p in ("label_alias_up", "label_alias_copy_up", "label_alias_recompute_up"):
                best[k][p] = r[p]
    cell = collections.defaultdict(list)
    for (w, nr, load, _), v in best.items():
        cell[(w, nr, load)].append(v)
    rel = lambda vs, p: statistics.mean(100 * v[p] / v["no_defense"] for v in vs)
    cost = {k: rel(vs, "label_alias_up") - rel(vs, "label_alias_copy_up") for k, vs in cell.items()}
    n["CopyCostFit"] = f"{max(v for k, v in cost.items() if k[2] <= 1.0):.1f}"
    n["CopyCostHigh"] = f"{max(v for k, v in cost.items() if k[2] == 2.0):.1f}"
    n["CopyCostHighWl"] = {"hospital": "Hospital", "hr": "HR", "liu_movies": "Movies",
                           "liu_products": "Products"}[max((k for k in cost if k[2] == 2.0), key=cost.get)[0]]
    gap = [rel(vs, "label_alias_copy_up") - rel(vs, "role_salt") for vs in cell.values()]
    n["CopyOverRoleMin"], n["CopyOverRoleMax"] = f"{min(gap):.1f}", f"{max(gap):.1f}"
    n["CopyBehindRole"] = f"{max(0.0, -min(gap)):.1f}"  # "between x behind and y ahead"
    rec = [rel(vs, "label_alias_recompute_up") - rel(vs, "role_salt") for vs in cell.values()]
    n["RecompUnderRoleMax"] = f"{-min(rec):.1f}"
    n["RecompBelowRole"] = str(sum(v < 0 for v in rec))
    n["CopyCells"] = str(len(cell))
    n["CopyRandSame"] = str(sum(abs(r["label_alias_copy_up"] - r["label_alias_up"]) < 5e-4 for r in pol))
    n["CopyRandN"] = str(len(pol))


def heldout_adv(u, v, seed=0, boots=1000, ordered=False):
    """One observation's advantage (TPR - FPR) with a threshold and direction fitted on half of each arm (a random half,
    or the first half in time order) and tested on the other half; 95% bootstrap interval over the test halves."""
    rng = np.random.default_rng(seed)
    if not ordered:
        u, v = rng.permutation(u), rng.permutation(v)
    (ua, ub), (va, vb) = np.array_split(u, 2), np.array_split(v, 2)
    cand = np.unique(np.concatenate([ua, va]))
    fit = [(np.mean(va > t) - np.mean(ua > t), t) for t in cand]
    hi, lo = max(fit), min(fit)
    sign, t = (1, hi[1]) if hi[0] >= -lo[0] else (-1, lo[1])
    adv = lambda x, y: sign * (np.mean(y > t) - np.mean(x > t))
    bs = [adv(rng.choice(ub, len(ub)), rng.choice(vb, len(vb))) for _ in range(boots)] or [np.nan]
    return adv(ub, vb), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def e45(n: dict) -> None:
    """The final patch with copy-on-up-hit on vLLM (memory channels), its overhead against stock vLLM
    on the same GPU, and the client-side check with shared and fresh connections interleaved."""
    from scipy.stats import ks_2samp

    for exp, key in (("e42_pinning_vllm", "Pin"), ("e40_refresh_vllm", "Ref")):
        sums = sorted((ROOT / "results" / exp).glob("2*/summary.json"))
        # The runs on the patch that releases up-hit sources before allocation, once they exist.
        r16 = [p for p in sums if yaml.safe_load((p.parent / "config.yaml").read_text()).get("patch") == "r16"
               and json.loads(p.read_text()).get("done")]
        rows = [r for p in (r16 or sums) for r in json.loads(p.read_text())["results"] if r.get("server_refresh") == "copy"]
        if rows:
            n[f"{key}VllmCopy"] = pct(max(max(r["tpr"] - r["fpr"], r["tpr_time"] - r["fpr_time"]) for r in rows))
            n[f"{key}VllmCopyTrials"] = str(rows[0]["n_pos"] + rows[0]["n_neg"])
            n[f"{key}VllmCopySlacks"] = str(len({r["slack"] for r in rows}))
    # Hit path: the latest stock run and the latest labeled final run on the same GPU.
    runs = []
    for d in sorted((ROOT / "results" / "t09_hitpath").glob("2*/config.yaml")):
        c = yaml.safe_load(d.read_text())
        env = json.loads((d.parent / "env.json").read_text())
        runs.append((d.parent.name, c, str(c.get("gpu", env.get("gpu")))))
    stock = [r for r in runs if r[1].get("server_tag") == "stock"]
    if stock:
        name_s, _, gpu = stock[-1]
        final = [r for r in runs if r[1].get("labeled") and r[2] == gpu and r[0] > "20261118"]
        if final:
            with suppress(MissingRaw):
                a, b = load_requests("t09_hitpath", name_s), load_requests("t09_hitpath", final[-1][0])
                med = lambda df, kind, col, L=2048: df[(df.L == L) & (df.kind == kind)][col].median()
                n["HitStock"], n["HitFinal"] = f"{med(a, 'allowed', 'ttft_server_ms'):.1f}", f"{med(b, 'allowed', 'ttft_server_ms'):.1f}"
                n["HitFinalDiff"] = f"{med(b, 'allowed', 'ttft_server_ms') - med(a, 'allowed', 'ttft_server_ms'):.1f}"
                n["HitFinalClientDiff"] = f"{med(b, 'allowed', 'ttft_client_ms') - med(a, 'allowed', 'ttft_client_ms'):.1f}"
                n["HitFinalOneKDiff"] = f"{med(b, 'allowed', 'ttft_server_ms', 1024) - med(a, 'allowed', 'ttft_server_ms', 1024):.1f}"
                n["ColdFinalDiff"] = f"{med(b, 'cold', 'ttft_server_ms') - med(a, 'cold', 'ttft_server_ms'):.1f}"
    # End to end, unlabeled Products traffic: patched vs stock on the same GPU, per rate (mean over repeats).
    e2e = {}
    for p in sorted((ROOT / "results" / "e46_overhead_e2e").glob("2*/summary.json")):
        c = yaml.safe_load((p.parent / "config.yaml").read_text())
        s = json.loads(p.read_text())
        if s.get("done"):
            e2e[(c["server_tag"], str(c["gpu"]))] = s["results"]  # the latest run per server and GPU
    pair = [g for (t, g) in e2e if t == "stock" and ("patched", g) in e2e]
    if pair:
        by = lambda rs, col: {rt: statistics.mean(r[col] for r in rs if r["rate"] == rt) for rt in {r["rate"] for r in rs}}
        dev = {}
        for col in ("jct_mean_s", "jct_p95_s", "ttft_p50_ms"):
            s_, p_ = by(e2e[("stock", pair[-1])], col), by(e2e[("patched", pair[-1])], col)
            dev[col] = [100 * (p_[rt] / s_[rt] - 1) for rt in s_]
        n["EtwoStockMeanMax"] = f"{max(abs(x) for x in dev['jct_mean_s']):.1f}"
        n["EtwoStockPninetyfiveMax"] = f"{max(abs(x) for x in dev['jct_p95_s']):.1f}"
        n["EtwoStockTtftMax"] = f"{max(abs(x) for x in dev['ttft_p50_ms']):.1f}"
        rates = sorted({r["rate"] for r in e2e[("stock", pair[-1])]})
        n["EtwoStockRateLo"], n["EtwoStockRateHi"] = f"{rates[0]:g}", f"{rates[-1]:g}"
    # Output flips on stock vLLM with caching on (no reset) against off (reset before every request), the baseline
    # for the labeled-vs-unlabeled flips (OutputFlip).
    so = {}
    for d in sorted((ROOT / "results" / "t09_outputs").glob("2*/config.yaml")):
        c = yaml.safe_load(d.read_text())
        raw = ROOT / "results_raw" / "t09_outputs" / d.parent.name / "requests.jsonl.gz"
        if c.get("server_tag") == "stock" and raw.exists():
            so[bool(c.get("reset_each"))] = d.parent.name
    try:
        r = compare_outputs(so[False], so[True]) if len(so) == 2 else None
    except EOFError:  # still running
        r = None
    if r:
        n["OutputFlipStock"], n["OutputStockN"] = pct(1 - r["rate"], 1), f"{r['n']:,}"
    # Client check: shared and fresh connections interleaved at matched n (the latest run with client_modes).
    runs = [d for d in sorted((ROOT / "results" / "e43_timing_client_check").glob("2*/config.yaml"))
            if yaml.safe_load(d.read_text()).get("client_modes")
            and (ROOT / "results_raw" / "e43_timing_client_check" / d.parent.name / "requests.jsonl.gz").exists()]
    try:
        df = load_requests("e43_timing_client_check", runs[-1].parent.name) if runs else None
    except EOFError:  # still running
        df = None
    if df is not None:
        diffs, ks, advs = {}, {}, []
        for mode in ("shared", "fresh"):
            x = df[df.client == mode]
            for kind in ("denied", "held"):
                for col in ("ttft_client_ms", "ttft_server_ms"):
                    u, v = x[x.kind == "cold"][col].dropna().values, x[x.kind == kind][col].dropna().values
                    diffs[(mode, kind, col)] = float(np.median(v) - np.median(u))
                    ks[(mode, kind, col)] = ks_2samp(u, v).pvalue
                    advs.append(heldout_adv(u, v))
        for mode, key in (("shared", "Shared"), ("fresh", "Fresh")):
            n[f"Mix{key}Diff"] = f"{diffs[(mode, 'denied', 'ttft_client_ms')]:+.2f}"
            n[f"Mix{key}Ks"] = f"{ks[(mode, 'denied', 'ttft_client_ms')]:.2g}"
        n["MixKsMin"] = f"{min(ks[(m, 'denied', 'ttft_client_ms')] for m in ('shared', 'fresh')):.2g}"
        n["MixReps"] = str(int(((df.kind == "cold") & (df.client == "fresh")).sum()))
        best = max(advs)
        n["HeldoutAdv"], n["HeldoutAdvHi"] = pct(best[0]), pct(max(a[2] for a in advs))


def p2_single(n: dict) -> None:
    """What one observation gives, as the best single threshold's TPR - FPR (the two-sample KS
    statistic, chosen on the same samples, so optimistic), denied (or held) against cold, over every final-C3 run."""
    from scipy.stats import ks_2samp

    from pacache.analysis.paper_data import final_runs
    best, where = 0.0, None
    held = []  # held-out advantage, threshold fitted on half of each run (random or time-ordered split)
    for exp in ("e12_timing", "e13_block64_timing", "e32_timing_batch_invariant", "e34_timing_v2", "e37_timing_long_v2",
                "e43_timing_client_check"):
        for cfg in final_runs(ROOT / "results" / exp):
            if yaml.safe_load(cfg.read_text()).get("c3") != "final":
                continue
            try:
                df = load_requests(exp, cfg.parent.name)
            except EOFError:  # still running
                continue
            groups = [df[df.client == m] for m in df.client.unique()] if "client" in df else [df]
            for g in groups:
                pairs = [(g[g.L == L], "cold", k) for L in sorted(g.L.unique()) for k in ("denied", "held")]
                pairs += [(g, "cold_tail", "denied_tail")]
                for x, a, b in pairs:
                    for col in ("ttft_client_ms", "ttft_server_ms"):
                        u, v = x[x.kind == a][col].dropna().values, x[x.kind == b][col].dropna().values
                        if len(u) > 20 and len(v) > 20:
                            d = ks_2samp(u, v).statistic
                            if d > best and exp != "e43_timing_client_check":
                                best, where = d, (exp, col)
                            h, o = max((heldout_adv(u, v, boots=0, ordered=o)[0], o) for o in (False, True))
                            held.append((h, col, len(u) // 2, exp, u, v, o))
    if where:
        n["PTwoAdv"] = pct(best)
        n["PTwoAdvSide"] = "client" if where[1] == "ttft_client_ms" else "engine"
    if held:
        top = max(held, key=lambda x: x[0])
        n["PTwoHeld"], n["PTwoHeldN"] = pct(top[0]), str(top[2])
        _, lo, hi = heldout_adv(top[4], top[5], boots=1000, ordered=top[6])  # its interval
        n["PTwoHeldLo"], n["PTwoHeldHi"] = pct(max(lo, 0)), pct(hi)
        n["PTwoHeldEngine"] = pct(max(x[0] for x in held if x[1] == "ttft_server_ms"))
        n["PTwoHeldMix"] = pct(max(x[0] for x in held if x[3] == "e43_timing_client_check"))


def e49(n: dict) -> None:
    """The allocation attack with the flood before the query (E49), the greedy outputs
    of hold and copy under KV pressure (E50), and copy replays against the simulator (E48)."""
    latest = {}
    for p in sorted((ROOT / "results" / "e49_alloc_vllm").glob("2*/summary.json")):
        sm = json.loads(p.read_text())
        if sm.get("done"):
            for r in sm["results"]:
                latest[(r["server_uphit"], r["policy"])] = latest.get((r["server_uphit"], r["policy"]), {})
                latest[(r["server_uphit"], r["policy"])][r["slack"]] = r
    tag = {("copy_pinned", "ours"): "Pinned", ("copy", "ours"): "Copy", ("copy", "role_salt"): "Role",
           ("copy", "no_defense"): "None"}
    for k, t in tag.items():
        if k in latest:
            rs = latest[k].values()
            n[f"Alloc{t}Adv"] = f"{round(100 * max(abs(r['tpr'] - r['fpr']) for r in rs)) + 0:d}"
            n[f"Alloc{t}Trials"] = str(min(r["n_pos"] + r["n_neg"] for r in rs))  # per flood size
            n["AllocSlacks"] = str(len(latest[k]))
    rel = [r["rel_diff"] for p in sorted((ROOT / "results" / "e48_copy_replay").glob("2*/summary.json"))
           for r in json.loads(p.read_text())["results"]]
    if rel:
        n["CopyReplayMax"] = f"{100 * max(abs(x) for x in rel):.2f}"
        n["CopyReplayN"] = str(len(rel))
    runs = {}
    for d in sorted((ROOT / "results" / "e50_uphit_outputs").glob("2*/config.yaml")):
        runs[yaml.safe_load(d.read_text())["server_uphit"]] = d.parent.name
    if {"hold", "copy"} <= set(runs):
        with suppress(MissingRaw):
            a, b = (load_requests("e50_uphit_outputs", runs[m]) for m in ("hold", "copy"))
            # Up to the first request whose cached tokens differ, both runs reuse the same blocks computed by the same
            # prompts, so any output difference there would come from the copies, not from bf16 numerics (Sec. outputs).
            diff = (a.cached_tokens.values != b.cached_tokens.values).nonzero()[0]
            k = int(diff[0]) if len(diff) else len(a)
            n["UphitOutPrefixN"] = str(k)
            n["UphitOutPrefixSame"] = str(int((a.text.values[:k] == b.text.values[:k]).sum()))


def e19_saved(n: dict) -> None:
    """Prefill saved under load on vLLM, Products with every query ad hoc and no context
    (the final-patch runs, every rate and repeat), as the prefill left to compute by ours against no defense's."""
    sv = {}
    for p in sorted((ROOT / "results" / "e19_throughput").glob("2*/summary.json")):
        c = yaml.safe_load((p.parent / "config.yaml").read_text())
        if c.get("patch") != "r16" or not json.loads(p.read_text()).get("done"):
            continue
        for r in json.loads(p.read_text())["results"]:
            if (r["workload"] == "liu_products" and r.get("context_tokens") == 0
                    and not (r["policy"] == "ours_alias" and r.get("activity") == "open")):
                sv.setdefault(r["policy"], []).append(r["saved_frac"])
    if {"no_defense", "ours_alias"} <= set(sv):
        none, ours = statistics.mean(sv["no_defense"]), statistics.mean(sv["ours_alias"])
        n["LoadComputeProd"] = f"{(1 - ours) / (1 - none):.2f}"


def e47(n: dict) -> None:
    """Denied against cold, and two controls that clear the cache right before the timed
    request (cold_same: the same tokens were just sent; cold_reset: other tokens), at 1k and 2k, client and engine."""
    from scipy.stats import ks_2samp

    runs = sorted((ROOT / "results" / "e47_timing_cold_same").glob("2*/config.yaml"))
    if not runs:
        return
    df = load_requests("e47_timing_cold_same", runs[-1].parent.name)
    side = {"ttft_client_ms": "Client", "ttft_server_ms": "Engine"}
    for col, tag in side.items():
        adv, ps, diffs = [], [], []
        ctl = []
        for L in sorted(df.L.unique()):
            g = df[df.L == L]
            u, v = g[g.kind == "cold"][col].values, g[g.kind == "denied"][col].values
            adv.append(max(heldout_adv(u, v, boots=0, ordered=o)[0] for o in (False, True)))
            ps.append(ks_2samp(u, v).pvalue)
            diffs.append(np.median(v) - np.median(u))
            w = g[g.kind == "cold_reset"][col].values
            ctl.append(max(heldout_adv(u, w, boots=0, ordered=o)[0] for o in (False, True)))
        n[f"CsDenied{tag}Adv"] = f"{round(100 * max(adv)) + 0:d}"
        n[f"CsDenied{tag}P"] = f"{min(ps):.2g}"
        n[f"CsDenied{tag}Diff"] = f"{max(diffs, key=abs):+.2f}".replace("-", "$-$")
        n[f"CsReset{tag}Adv"] = f"{round(100 * max(ctl)) + 0:d}"
    n["CsReps"] = str(int((df.kind == "cold").sum() // df.L.nunique()))


def p2_overall(n: dict) -> None:
    """The widest denied-minus-miss interval and the largest AUC over every P2 condition (client and engine)."""
    if not {"VtwoTimLo", "LongVtwoLo"} <= set(n):
        return  # without every condition the extremes would be wrong
    f = lambda v: float(str(v).replace("$-$", "-"))
    lo = [f(n[k]) for k in n if re.match(r"^(SrvOne|SrvTwo|TostOne|TostTwo|TostBg|TostBsf|TostTail|Long|VtwoTim|VtwoSrv|VtwoHeld|LongVtwo)Lo$", k)]
    hi = [f(n[k]) for k in n if re.match(r"^(SrvOne|SrvTwo|TostOne|TostTwo|TostBg|TostBsf|TostTail|Long|VtwoTim|VtwoSrv|VtwoHeld|LongVtwo)Hi$", k)]
    auc = [f(n[k]) for k in ("AucOne", "AucTwo", "AucBg", "AucBsf", "LongAucMax", "VtwoAuc", "VtwoHeldAuc", "LongVtwoAuc") if k in n]
    for name in ("paper_timing", "paper_timing_long"):  # engine-side intervals of the loaded and 64-block runs too
        for r in csv.DictReader(open(ROOT / "figures" / f"{name}.csv")):
            lo.append(float(r["srv_lo90"])); hi.append(float(r["srv_hi90"])); auc.append(float(r["srv_auc"]))
    n["PTwoLo"], n["PTwoHi"], n["PTwoAuc"] = f"{min(lo):+.2f}", f"{max(hi):+.2f}", f"{max(auc):.2f}"


def jitter(n: dict) -> None:
    """Synthetic network jitter on the measured attack latencies (jitter_analysis.py), Gaussian per request."""
    rows = [r for r in csv.DictReader(open(ROOT / "figures" / "jitter.csv")) if r["jitter"] == "gauss"]
    adv = {(r["path"], r["case"], r["policy"], float(r["sigma_ms"])): 100 * float(r["advantage"]) for r in rows}
    n["JitAdvZero"] = f"{adv[('vllm', 'diagnosis', 'no_defense', 0)]:.0f}"
    n["JitAdvFive"] = f"{adv[('vllm', 'diagnosis', 'no_defense', 5)]:.0f}"
    n["JitAdvTwenty"] = f"{adv[('vllm', 'diagnosis', 'no_defense', 20)]:.0f}"
    n["JitFullTwoKHundred"] = f"{adv[('full_L2048', 'hit_vs_miss', 'no_defense', 100)]:.0f}"
    n["JitOursMax"] = f"{max(abs(v) for (p, _, pol, _), v in adv.items() if pol == 'ours'):.0f}"


def collect() -> dict:
    n = numbers()
    p2_overall(n)
    for part in (p2_single, e43, e44, e45, e47, e49, e19_saved, jitter):
        with suppress(MissingRaw):
            part(n)
    # A leading minus is typeset as a math minus, not a hyphen.
    return {k: "$-$" + str(v)[1:] if re.match(r"^-\d", str(v)) else str(v) for k, v in n.items()}


def check(n: dict, old: dict) -> int:
    """Compare recomputed numbers with paper/numbers.tex; returns the number of mismatches."""
    tex = (ROOT / "paper" / "main.tex").read_text()
    used = {k for k in old if re.search(rf"\\n{k}(?![A-Za-z])", tex)}
    same = {k for k in old if n.get(k) == old[k]}
    diff = sorted(k for k in old if k in n and n[k] != old[k])
    raw = sorted(k for k in old if k not in n)
    print(f"{'':24}{'all macros':>12}{'in main.tex':>14}")
    for name, ks in (("match", same), ("mismatch", set(diff)), ("needs raw logs", set(raw)), ("total", set(old))):
        print(f"{name:24}{len(ks):>12}{len(ks & used):>14}")
    for k in diff:
        print(f"  mismatch {k}: numbers.tex {old[k]}, recomputed {n[k]}")
    print("needs raw logs, in main.tex: " + (", ".join(k for k in raw if k in used) or "none"))
    return len(diff)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare with paper/numbers.tex and write nothing")
    args = ap.parse_args()
    out = ROOT / "paper" / "numbers.tex"
    old = dict(re.findall(r"\\newcommand\{\\n(\w+)\}\{(.*)\}", out.read_text())) if out.exists() else {}
    n = collect()
    if args.check:
        raise SystemExit(1 if check(n, old) else 0)
    if lost := sorted(set(old) - set(n)):
        raise SystemExit(f"{len(lost)} numbers need raw logs (results_raw/) that are not here; {out} is unchanged. "
                         "Use --check to verify the rest.")
    lines = ["% Generated by python -m pacache.analysis.paper_numbers from results/. Do not edit."]
    lines += [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(n.items())]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(n)} macros)")


if __name__ == "__main__":
    main()
