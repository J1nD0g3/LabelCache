import datetime as dt
import gzip
import json
import pathlib
import platform
import re
import subprocess

import yaml

from pacache import ROOT

SERVER_FLAGS = ["--enable-prefix-caching", "--block-size 16", "--gpu-memory-utilization 0.90",
                "--max-model-len 8192", "--enable-prompt-tokens-details",
                "--enable-per-request-metrics", "--seed 0"]


def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:
        return ""


def git_short() -> str:
    return _sh("git rev-parse --short HEAD") or "nogit"


def new_run_id() -> str:
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{git_short()}"


def num_gpu_blocks(metrics_text: str) -> int | None:
    m = re.search(r'vllm:cache_config_info\{[^}]*num_gpu_blocks="(\d+)"', metrics_text)
    return int(m.group(1)) if m else None


def env_info(metrics_text: str | None = None, gpu: str | None = None) -> dict:
    import torch
    import vllm
    gpu_q = _sh("nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader")
    info = {
        "git_commit": _sh("git rev-parse HEAD"),
        "git_dirty": bool(_sh("git status --porcelain --untracked-files=no")),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "gpu_index": gpu,
        "gpus": gpu_q.splitlines(),
        "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "server_flags": SERVER_FLAGS,
    }
    if metrics_text:
        info["num_gpu_blocks"] = num_gpu_blocks(metrics_text)
    return info


class Run:
    def __init__(self, exp: str, config: dict, run_id: str | None = None):
        self.exp, self.config = exp, config
        base = run_id or new_run_id()
        # Two runs started in the same second (one per GPU) must not share a directory.
        for suffix in [""] + [f"-{c}" for c in "bcdefgh"]:
            self.run_id = base + suffix
            self.dir = ROOT / "results" / exp / self.run_id
            try:
                self.dir.mkdir(parents=True, exist_ok=bool(run_id))
                break
            except FileExistsError:
                continue
        self.raw = ROOT / "results_raw" / exp / self.run_id
        self.raw.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        self._log = None

    def write_env(self, env: dict):
        (self.dir / "env.json").write_text(json.dumps(env, indent=2))

    def log(self, record: dict):
        if self._log is None:
            self._log = gzip.open(self.raw / "requests.jsonl.gz", "at")
        self._log.write(json.dumps({"run_id": self.run_id, **record}) + "\n")

    def summary(self, s: dict):
        (self.dir / "summary.json").write_text(json.dumps(s, indent=2))

    def close(self):
        if self._log:
            self._log.close()
            self._log = None


def load_config(path: str) -> dict:
    return yaml.safe_load(pathlib.Path(path).read_text())
