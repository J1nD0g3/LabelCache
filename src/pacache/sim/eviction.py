"""E05: the capacity (eviction) channel that label keys do not close, and a label-partitioned cache that does.

Prime+probe: the attacker fills the cache with its own prompts, the victim runs one query of n rows, and the
attacker re-sends its prompts and counts misses. Label keys keep the attacker from hitting the victim's blocks,
but the victim's new blocks still evict the attacker's, so the miss count reveals how much the victim computed.
A cache that gives each prefix label its own LRU pool removes the channel; the reuse experiment measures what
that costs on the workload traces.
"""
import argparse
import json
import random
from collections import OrderedDict

from pacache.client.runlog import Run, load_config
from pacache.sim.matrix import unique_blocks
from pacache.sim.prefix_cache import BLOCK, AliasCache, PrefixCache, Request, simulate
from pacache.sim.run_sim import to_requests
from pacache.workload.common import generate
from pacache.workload.make_trace import load_workload

ATT = frozenset({"attacker"})


class PartitionedCache(PrefixCache):
    """label_key, but each block's prefix label has its own LRU pool of capacity // n_pools blocks."""

    def __init__(self, capacity_blocks: int, n_pools: int):
        super().__init__("label_key", capacity_blocks)
        self.pool_cap = max(1, capacity_blocks // n_pools)
        self.pools: dict = {}

    def access(self, req: Request) -> dict:
        readers = req.prefix_readers()
        keys = self._keys(req, readers)
        labs = [readers[(i + 1) * BLOCK - 1] for i in range(len(keys))]
        hit = 0
        for i in range((len(req.tokens) - 1) // BLOCK):
            if keys[i] not in self.pools.get(labs[i], {}):
                break
            hit += 1
        for k, lab in zip(reversed(keys), reversed(labs)):
            pool = self.pools.setdefault(lab, OrderedDict())
            pool.pop(k, None)
            while len(pool) >= self.pool_cap:
                pool.popitem(last=False)
            pool[k] = True
        return {"prompt_tokens": len(req.tokens), "cached_tokens": hit * BLOCK, "violating_tokens": 0}


def label_blocks(reqs: list[Request], only_labels=None) -> int:
    """Distinct label-keyed blocks the requests compute, optionally only those under the given labels."""
    keyer = PrefixCache("label_key", 1)
    out = set()
    for q in reqs:
        r = q.prefix_readers()
        for i, k in enumerate(keyer._keys(q, r)):
            if only_labels is None or r[(i + 1) * BLOCK - 1] in only_labels:
                out.add(k)
    return len(out)


def rand_req(rng, n_tokens, user, role, label):
    toks = [128000] + [rng.randrange(1000, 120000) for _ in range(n_tokens - 1)]
    return Request(toks, user, role, [len(toks)], [label], 0)


def prime_probe(victim_rows: list[Request], capacity: int, partitioned: bool, seed: int, n_pools: int,
                att_labels: list) -> dict:
    """Attacker misses after the victim's query, with the attacker's prompts filling the whole cache first. The
    attacker primes under every label it can produce that the victim's queries also use (e.g. the template and
    name/age labels), so with per-label pools it sits in the pools it shares with the victim."""
    rng = random.Random(seed)
    per = 4 * BLOCK + 1  # 4 cacheable blocks per attacker prompt
    att = [rand_req(rng, per, "att", "Receptionist", att_labels[i % len(att_labels)]) for i in range(capacity // 4)]
    cache = PartitionedCache(capacity, n_pools) if partitioned else PrefixCache("label_key", capacity)
    for q in att:
        cache.access(q)
    for q in victim_rows:
        cache.access(q)
    # Probe newest first: misses then re-insert over the victim's (older) blocks instead of cascading through
    # attacker prompts that are still cached.
    missed = 0
    for q in reversed(att):
        missed += cache.access(q)["cached_tokens"] < 4 * BLOCK
    return {"attacker_prompts_missed": missed, "victim_rows": len(victim_rows),
            "victim_tokens": sum(len(q.tokens) for q in victim_rows),
            "victim_new_blocks": label_blocks(victim_rows),
            "victim_new_blocks_shared_labels": label_blocks(victim_rows, set(att_labels))}


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    out = {"channel": [], "reuse": []}
    pol = cfg.get("policy", "label_key")
    if pol != "label_key":
        cfg = {**cfg, "channel": None}  # the prime+probe channel sim keys by whole labels; E18 measures it on vLLM
    if cfg["channel"]:
        _channel(cfg, out)
    for w in cfg["reuse"]["workloads"]:
        wl = load_workload(w["name"], {})
        reqs = to_requests(generate(wl, **w["gen"], layout="label_nopad"))
        # Same memory definition as the other experiments: the working set of the original layout.
        ws = unique_blocks(to_requests(generate(wl, **w["gen"], layout="original")))
        labels = {tuple(sorted(q.prefix_readers()[(i + 1) * BLOCK - 1] or ()))
                  for q in reqs for i in range(len(q.tokens) // BLOCK)}
        for load in cfg["reuse"]["load"]:
            cap = max(16, int(ws / load))
            plain = simulate(reqs, pol, cap)
            if pol == "label_key":
                pc = PartitionedCache(cap, len(labels))
            else:
                pc = AliasCache(cap, refresh="all" if pol == "label_alias_refreshall" else "label",
                                pool_cap=max(1, cap // len(labels)))
            got = [pc.access(q) for q in reqs]
            row = {"workload": w["name"], "load": load, "capacity_blocks": cap, "pools": len(labels), "policy": pol,
                   "label_key": plain["saved_frac"],
                   "partitioned": sum(x["cached_tokens"] for x in got) / sum(x["prompt_tokens"] for x in got)}
            out["reuse"].append(row)
            print(json.dumps(row), flush=True)
    run.summary(out)
    print("run dir:", run.dir)


def _channel(cfg, out):
    wl = load_workload(cfg["channel"]["workload"], {})
    trace = to_requests(generate(wl, **cfg["channel"]["gen"]))
    victims = [q for q in trace if q.role == cfg["channel"]["victim_role"]]
    # One pool per prefix label the victim's queries produce, plus the attacker's own.
    victim_labels = {lab for q in victims for lab in q.prefix_readers()}
    n_pools = 1 + len(victim_labels)
    att_labels = sorted((lab for lab in victim_labels if lab and "Receptionist" in lab), key=sorted)
    for part in (False, True):
        for n in cfg["channel"]["rows"]:
            for seed in range(cfg["channel"]["seeds"]):
                rng = random.Random(seed)
                start = rng.randrange(0, len(victims) - n + 1)
                r = prime_probe(victims[start:start + n], cfg["channel"]["capacity_blocks"], part, seed, n_pools,
                                att_labels)
                r.update({"partitioned": part, "seed": seed})
                out["channel"].append(r)
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
