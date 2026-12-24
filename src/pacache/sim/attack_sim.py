import argparse
import json
import random

from pacache.attack.run_attack import Diagnosis, Layoff
from pacache.client.runlog import Run, load_config
from pacache.sim.prefix_cache import Request, make_cache

SENSITIVE_DIAG = 3  # segment index of the diagnosis line; SafeKV-style flags it (and notes) by column name


class PrefixLabeled(Request):
    """Request whose labels are already prefix labels (opaque ids), as sent to the patched vLLM: the key is the
    label id alone, exactly as in the patch (the requester's role is not added)."""

    def prefix_readers(self):
        out, offs = [], [o for o, _ in self.entries] + [len(self.tokens)]
        for (o, lid), nxt in zip(self.entries, offs[1:]):
            out.extend([frozenset({lid})] * (nxt - o))
        return out


def to_req(ids, labels_entries, user, role, sens_start=None, instr_end=0, pii_start=None) -> Request:
    r = PrefixLabeled(list(ids), user, role, [], [], instr_end, sens_start, pii_start)
    r.entries = labels_entries
    return r


def _req(sc, scenario, ids, labs, user, role, row, guess=None):
    """Request with the start points the SafeKV-style detectors would find in this prompt."""
    sens = None
    if scenario == "diagnosis":
        d = row["diagnosis"] if guess is None else guess
        sens = sum(len(t) for t, _ in sc._upto_secret(row, d, guess is not None)[:SENSITIVE_DIAG])
    # A PII detector flags the person name, the first data line in both scenarios.
    return to_req(ids, labs, user, role, sens, len(sc.head), pii_start=len(sc.head))


def run_scenario(sc, scenario: str, policy: str, cap: int, mode: str) -> dict:
    """fresh: a new cache per guess (the attacker is the first other user to touch the victim's prefix);
    sequential: one cache, the victim's batch once, then every guess once in order (single-shot attack);
    benign: as sequential, but a colleague with the victim's role reruns the batch before the attacker."""
    victim_role = "Doctor" if scenario == "diagnosis" else "HR"
    pos, neg = [], []
    cache = None
    for row in sc.targets:
        for guess, truth in sc.candidates(row):
            if cache is None or mode == "fresh":
                cache = make_cache(policy, cap)
                victims = sc.rows if scenario == "diagnosis" else [r for r in sc.rows
                                                                    if mode != "fresh" or r is not row or row["layoff"]]
                for who in (["victim", "colleague"] if mode == "benign" else ["victim"]):
                    for vrow in victims:
                        ids, labs = sc.victim(vrow)
                        cache.access(_req(sc, scenario, ids, labs, who, victim_role, vrow))
            ids, labs, meta = sc.probe(row, guess)
            r = cache.access(_req(sc, scenario, ids, labs, "attacker", "Receptionist", row, guess if scenario == "diagnosis" else None))
            (pos if truth else neg).append(r["cached_tokens"] >= meta["boundary"])
    return {"tpr": sum(pos) / len(pos), "fpr": sum(neg) / len(neg) if neg else None, "n_pos": len(pos), "n_neg": len(neg)}


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    results = []
    for scenario in ("diagnosis", "layoff"):
        for policy in cfg["policies"]:
            labeled = policy == "label_key"
            for mode in cfg.get("modes", ["fresh"]):
                rng = random.Random(cfg["seed"])
                params = {**cfg, "known_after": 15}
                sc = Diagnosis(params, rng) if scenario == "diagnosis" else Layoff(params, rng)
                if not labeled:
                    sc = _Unlabeled(sc)
                res = {"scenario": scenario, "policy": policy, "mode": mode,
                       **run_scenario(sc, scenario, policy, cfg["capacity_blocks"], mode)}
                results.append(res)
                print(json.dumps(res), flush=True)
    run.summary({"results": results})
    print("run dir:", run.dir)


class _Unlabeled:
    """Same prompts with one shared label, so only the policy under test separates users."""

    def __init__(self, sc):
        self.sc = sc

    def __getattr__(self, k):
        return getattr(self.sc, k)

    def victim(self, row):
        ids, _ = self.sc.victim(row)
        return ids, [[0, "any"]]

    def probe(self, row, guess):
        ids, _, meta = self.sc.probe(row, guess)
        return ids, [[0, "any"]], meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
