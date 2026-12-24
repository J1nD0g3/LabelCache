import pathlib

from pacache import ROOT
from pacache.workload.common import generate, write_trace


def load_workload(name: str, params: dict):
    if name == "hospital":
        from pacache.workload import hospital
        return hospital.workload()
    if name == "hr":
        from pacache.workload import hr
        return hr.workload(**params)
    if name.startswith("liu_"):
        from pacache.workload import liu
        return liu.workload(name[4:], **params)
    raise ValueError(name)


def trace_path(name: str, gen: dict) -> pathlib.Path:
    tag = "_".join(f"{k}{v}" for k, v in sorted(gen.items()))
    return ROOT / "data" / "traces" / f"{name}_{tag}.jsonl"


def make(name: str, gen: dict, params: dict | None = None) -> tuple[list[dict], pathlib.Path]:
    wl = load_workload(name, params or {})
    trace = generate(wl, **gen)
    path = trace_path(name, gen)
    write_trace(trace, path)
    return trace, path
