from pacache.sim.prefix_cache import Request
from pacache.workload.common import read_trace, to_ids
from pacache.workload.make_trace import make, trace_path


SENSITIVE_WORDS = ("diagnos", "condition", "note", "salary", "review", "layoff", "rating", "cost", "coverage",
                   "payer", "text", "content")


def sensitive_start(spans: list[dict], ends: list[int]) -> int | None:
    """SafeKV-style detector: guesses sensitivity from column names and dollar-like values, not from the policy."""
    start = 1
    for s, end in zip(spans, ends):
        col = s.get("column") or ""
        if s["kind"] == "data" and (any(w in col.lower() for w in SENSITIVE_WORDS) or "$" in s["text"]):
            return start
        start = end
    return None


# What a PII detector (e.g. Presidio: PERSON, LOCATION) flags in these tables; it does not know the policy.
PII_COLUMNS = ("name", "manager", "city")


def pii_start(spans: list[dict], ends: list[int]) -> int | None:
    """SafeKV-style with a PII detector: private from the first person name or location on."""
    start = 1
    for s, end in zip(spans, ends):
        if s["kind"] == "data" and s.get("column") in PII_COLUMNS:
            return start
        start = end
    return None


def to_requests(trace: list[dict]) -> list[Request]:
    out = []
    for r in trace:
        ids, ends, instr_end = to_ids(r["spans"])
        labels = [frozenset(s["label"]) for s in r["spans"]]
        out.append(Request(ids, r["user"], r["role"], ends, labels, instr_end, sensitive_start(r["spans"], ends),
                           pii_start(r["spans"], ends)))
    return out


def load_or_make(w: dict) -> list[dict]:
    path = trace_path(w["name"], w["gen"])
    if path.exists():
        return read_trace(path)
    return make(w["name"], w["gen"], w.get("params"))[0]
