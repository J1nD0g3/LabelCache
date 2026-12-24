import argparse
import hashlib
import json

from pacache.client.runlog import Run, load_config
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import Request, simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate
from pacache.workload.make_trace import load_workload

SALT_BASE = 128010  # Llama-3 reserved special tokens


def narrowest(trace: list[dict]) -> list[dict]:
    """C1 off: without propagation the DB can only label the whole prompt with its narrowest label."""
    out = []
    for r in trace:
        lab = None
        for s in r["spans"]:
            lab = set(s["label"]) if lab is None else lab & set(s["label"])
        out.append({**r, "spans": [dict(s, label=sorted(lab)) for s in r["spans"]]})
    return out


def salt_token_requests(reqs: list[Request]) -> list[Request]:
    """C3 variant: a label-specific token is inserted where the prefix label changes; plain prefix caching."""
    out = []
    for q in reqs:
        readers = q.prefix_readers()
        toks, prev = [], None
        for t, r in zip(q.tokens, readers):
            if r != prev:
                h = int(hashlib.sha256("|".join(sorted(r or [])).encode()).hexdigest(), 16)
                toks.append(SALT_BASE + h % 200)
                prev = r
            toks.append(t)
        out.append(Request(toks, q.user, q.role, [len(toks)], [readers[-1]], 0))
    return out


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    results = []
    for w in cfg["workloads"]:
        wl = load_workload(w["name"], {})
        label_tr = generate(wl, **w["gen"], layout="label_nopad")
        pol = cfg.get("policy", "label_key")  # the C3 under test (label_alias_norefresh: the final patch)
        variants = {
            "full": (to_requests(label_tr), pol),
            "c1_off": (to_requests(narrowest(label_tr)), pol),
            "c2_off": (to_requests(generate(wl, **w["gen"], layout="original")), pol),
            "c2_pad": (to_requests(generate(wl, **w["gen"], layout="label")), pol),
            "c3_salt_token": (salt_token_requests(to_requests(label_tr)), "no_defense"),
            "oracle_block": (to_requests(label_tr), "oracle_block"),
        }
        row = {"workload": w["name"]}
        base_tokens = sum(len(q.tokens) for q in variants["c2_off"][0])
        # Either a fixed KV capacity or one relative to the working set of the original layout (load).
        cap = cfg.get("capacity_blocks") or max(16, int(unique_blocks(variants["c2_off"][0]) / cfg["load"]))
        row["capacity_blocks"] = cap
        for name, (reqs, pol) in variants.items():
            s = simulate(reqs, pol, cap)
            row[name] = 1 - (s["prompt_tokens"] - s["cached_tokens"]) / base_tokens
            row[f"{name}_computed_tokens"] = s["prompt_tokens"] - s["cached_tokens"]
            row[f"{name}_prompt_tokens"] = s["prompt_tokens"]
        results.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()
                          if not k.endswith("_tokens")}), flush=True)
    run.summary({"results": results})
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
