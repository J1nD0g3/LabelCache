import datetime as dt
import pathlib
import re

import pandas as pd

from pacache.workload.common import Template, Workload
from pacache import ROOT

CSV_DIR = ROOT / "data" / "synthea" / "output" / "csv"
ROLES = ["Doctor", "Nurse", "Receptionist", "Billing"]
REF_DATE = dt.date(2026, 11, 10)  # Synthea run date
FLAG_TERMS = ("smok", "alcohol", "drug", "substance")


def _clean(s) -> str:
    return re.sub(r"\d+", "", str(s)).strip()


def load_rows(csv_dir: pathlib.Path = CSV_DIR, max_conditions: int = 5, max_notes: int = 3) -> list[dict]:
    pats = pd.read_csv(csv_dir / "patients.csv")
    pats = pats[pats.DEATHDATE.isna()] if "DEATHDATE" in pats else pats
    conds = pd.read_csv(csv_dir / "conditions.csv")
    encs = pd.read_csv(csv_dir / "encounters.csv")
    payers = pd.read_csv(csv_dir / "payers.csv") if (csv_dir / "payers.csv").exists() else None
    payer_name = dict(zip(payers.Id, payers.NAME)) if payers is not None else {}
    active = conds[conds.STOP.isna()].sort_values("START")
    cond_by = active.groupby("PATIENT").DESCRIPTION.apply(lambda s: list(dict.fromkeys(s))[-max_conditions:])
    dis = active[active.DESCRIPTION.str.endswith("(disorder)")]
    diag_by = dis.groupby("PATIENT").DESCRIPTION.last().str.replace(r"\s*\(disorder\)$", "", regex=True)
    encs = encs.sort_values("START")
    rows = []
    for i, p in enumerate(pats.itertuples(index=False)):
        e = encs[encs.PATIENT == p.Id]
        notes = []
        for x in e.tail(max_notes).itertuples(index=False):
            reason = f" for {x.REASONDESCRIPTION}" if isinstance(x.REASONDESCRIPTION, str) else ""
            notes.append(f"{str(x.START)[:10]} {x.ENCOUNTERCLASS}: {x.DESCRIPTION}{reason}.")
        last = e.iloc[-1] if len(e) else None
        birth = dt.date.fromisoformat(str(p.BIRTHDATE)[:10])
        rows.append({
            "_id": p.Id, "_idx": i,
            "name": f"{_clean(p.FIRST)} {_clean(p.LAST)}",
            "age": (REF_DATE - birth).days // 365,
            "gender": p.GENDER, "city": p.CITY,
            "conditions": ", ".join(cond_by.get(p.Id, [])) or "none recorded",
            "diagnosis": diag_by.get(p.Id, "none"),
            "notes": " ".join(notes) or "no encounters",
            "account": p.Id.split("-")[0],
            "payer": payer_name.get(last.PAYER, "unknown") if last is not None else "unknown",
            "last_claim_cost": f"{last.TOTAL_CLAIM_COST:.2f}" if last is not None else "0.00",
            "coverage": f"{last.PAYER_COVERAGE:.2f}" if last is not None else "0.00",
        })
    return rows


def diagnosis_vocab(csv_dir: pathlib.Path = CSV_DIR) -> list[str]:
    c = pd.read_csv(csv_dir / "conditions.csv", usecols=["DESCRIPTION"]).DESCRIPTION
    c = c[c.str.endswith("(disorder)")].str.replace(r"\s*\(disorder\)$", "", regex=True)
    return sorted(c.unique())


def workload(rows: list[dict] | None = None) -> Workload:
    rows = rows if rows is not None else load_rows()
    D, N, R, B = ROLES
    col = {"name": frozenset({D, N, R}), "age": frozenset({D, N, R}), "gender": frozenset({D, N}),
           "city": frozenset({D, N}), "conditions": frozenset({D, N}), "diagnosis": frozenset({D, N}), "notes": frozenset({D}),
           "account": frozenset({D, N, B}), "payer": frozenset({D, N, B}),
           "last_claim_cost": frozenset({D, N, B}), "coverage": frozenset({D, N, B})}
    summary_cols = {D: ["name", "age", "gender", "city", "conditions", "notes"],
                    N: ["name", "age", "gender", "city", "conditions"],
                    R: ["name", "age"]}
    reminder = "Write a short, friendly appointment reminder for the patient below."
    tpls = [
        Template("summary", "Summarize this patient for the next shift handover.", summary_cols, [D, N, R]),
        Template("chronic_filter", "Does the patient below have a chronic condition? Answer yes or no.",
                 ["age", "gender", "conditions"], [D, N]),
        Template("reminder", reminder, ["name", "age"], [D, N, R]),
        Template("reminder_flagged", reminder, ["name", "age"], [D], filter_column="notes",
                 filter_fn=lambda r: any(t in r["notes"].lower() for t in FLAG_TERMS)),
        Template("billing_review", "You are a billing auditor. Say whether the claim below looks unusual.",
                 ["account", "payer", "last_claim_cost", "coverage"], [D, N, B]),
    ]
    return Workload("hospital", rows, col, ROLES, tpls)
