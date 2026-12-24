import gzip
import json
import pathlib

import numpy as np
import pandas as pd

from pacache import ROOT
FIG = ROOT / "figures"


def latest_run(exp: str) -> pathlib.Path:
    runs = sorted(p for p in (ROOT / "results" / exp).iterdir() if p.is_dir() and not p.name.startswith("_"))
    return runs[-1]


class MissingRaw(FileNotFoundError):
    """A run's per-request log (results_raw/) is not here; the repository ships only the summaries in results/."""


def raw_records(exp: str, run_id: str) -> list[dict]:
    path = ROOT / "results_raw" / exp / run_id / "requests.jsonl.gz"
    if not path.exists():
        raise MissingRaw(path)
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def load_requests(exp: str, run_id: str) -> pd.DataFrame:
    return pd.DataFrame(raw_records(exp, run_id))


def compare_outputs(a: str, b: str) -> dict:
    """How many greedy outputs of two t09_outputs runs (same prompts, same order) are identical."""
    x, y = raw_records("t09_outputs", a), raw_records("t09_outputs", b)
    same = sum(i["text"] == j["text"] for i, j in zip(x, y))
    return {"n": len(x), "identical": same, "rate": same / len(x)}


def median_ci(x, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(x, size=(n_boot, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


ATTACK_KEY = ["scenario", "mode", "delay_s", "bg_qps", "known_after", "labels"]


def merged_attack(exp: str) -> tuple[pd.DataFrame, list[str]]:
    """All runs of an attack experiment; for a repeated condition the later run wins."""
    rows, ids = [], []
    for d in sorted(p for p in (ROOT / "results" / exp).iterdir() if (p / "summary.json").exists()):
        res = json.loads((d / "summary.json").read_text()).get("results", [])
        for r in res:
            rows.append({**r, "labels": bool(r.get("labels")), "run_id": d.name})
        if res:
            ids.append(d.name)
    df = pd.DataFrame(rows).drop_duplicates(subset=ATTACK_KEY, keep="last")
    return df.sort_values(["scenario", "mode", "known_after", "delay_s", "bg_qps"], ascending=[True, False, True, True, True]), ids
