"""Shared colors for the paper figures (sampled from the NeuPIMs and Pimba figures in the style gallery)."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Labels (reader sets), broad to narrow.
L_ALL = "#A8DADC"      # every role
L_MID = "#457B9C"      # {Doctor, Nurse}
L_NARROW = "#1D3557"   # {Doctor}
L_USER = "#E9C369"     # a user's own literal (attacker guess)

OURS = "#1D3557"       # ours: dark navy
OURS_MID = "#457B9C"
HIT = "#2A9192"        # cached (reused) block
PALE_DB = "#E5E8EE"    # DB side region
PALE_LAYOUT = "#E7F3D9"
PALE_VLLM = "#DCEFF0"
BAD = "#B03A2E"        # leak / attack success

# Policies, baselines light to dark gray, ours navy.
POLICY = {
    "no_defense": ("No defense", "white"),
    "isolation": ("Per-user", "#D9D9D9"),
    "boundary_salt": ("Boundary salt", "#BFBFBF"),
    "role_salt": ("Per-role", "#8C8C8C"),
    "readerset_salt": ("Per-prompt label", "#595959"),
    "label_key": ("Ours", OURS),
    "ours": ("Ours", OURS),
}


def latest(exp: str, where=lambda d: True) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted((ROOT / "results" / exp).glob("2*/summary.json"))]
    return [d for d in runs if where(d)][-1]


def csv_rows(name: str) -> list[dict]:
    """Rows of figures/<name>.csv (written by src/pacache/analysis from results/)."""
    import csv
    with open(ROOT / "figures" / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def runs(exp: str) -> list[dict]:
    """Result rows of every run of an experiment, oldest first (for experiments split over servers)."""
    out = []
    for p in sorted((ROOT / "results" / exp).glob("2*/summary.json")):
        out += json.loads(p.read_text()).get("results", [])
    return out


WORKLOAD = {"hospital": "Hospital", "hr": "HR", "liu_movies": "Movies", "liu_products": "Products"}


def latest_rows(exp: str) -> list[dict]:
    """Result rows of the latest run only (simulator experiments are rerun in full)."""
    return latest(exp)["results"]


def runs_where(exp: str, **cfg_match) -> list[dict]:
    """Result rows of the runs whose config.yaml has the given values (e.g. rates=[0.5, 1.0, 2.0])."""
    import re
    out = []
    for p in sorted((ROOT / "results" / exp).glob("2*/summary.json")):
        text = (p.parent / "config.yaml").read_text()
        # Flat top-level keys only (no YAML package in the drawing toolkit's environment).
        cfg = {}
        for m in re.finditer(r"^(\w+):[ \t]*(.*)\n((?:- .*\n?)*)", text, re.M):
            if m[1] not in cfg_match:
                continue
            # Flat keys only: an inline JSON-compatible value, or a block list of "- item" lines.
            raw = m[2].strip()
            cfg[m[1]] = json.loads(raw) if raw else [json.loads(x[2:].strip()) for x in m[3].splitlines()]
        if all(k in cfg and cfg[k] == v for k, v in cfg_match.items()):
            out += json.loads(p.read_text()).get("results", [])
    return out
