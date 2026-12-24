import argparse
import asyncio
import random
import statistics
import time

import numpy as np

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.policy.labels import label_id, prefix_labels_for_ids, reader_entries
from pacache.workload.common import PREAMBLE
from pacache.workload.tokens import BLOCK, BOS, encode, prompt_ids, random_ids

# Template text between the diagnosis and the notes; the attacker knows it. Its first 15 tokens complete a 16-token
# block; FILLER_LONG (a longer version of the same sentence) completes a 64-token block.
FILLER = ("The clinical notes below are confidential and must be handled under hospital policy "
          "at all times by authorized staff only.")


FILLER_LONG = ("The clinical notes below are confidential and must be handled under hospital policy at all times by "
               "authorized staff only. They may be shared with the care team for treatment, with billing for "
               "claims, and with nobody else without the patient's written consent, and every access is logged "
               "and reviewed by the privacy office every single week of the year.")


def ceil_block(n: int, block: int = BLOCK) -> int:
    return -(-n // block) * block


def flatten(segs: list[tuple[list[int], frozenset]], cut: int | None = None) -> tuple[list[int], list[list]]:
    ids, ends, labs = [], [], []
    for toks, lab in segs:
        ids += toks
        ends.append(len(ids))
        labs.append(lab)
    if cut is not None:
        ids = ids[:cut]
    out = Labels(prefix_labels_for_ids(len(ids), ends, labs))
    out.ends, out.labs = ends, labs  # span structure, for C3 v2 reader keys (ours_alias)
    return ids, out


class Labels(list):
    """v1 prefix labels that also carry their span ends and reader sets."""


class Diagnosis:
    """Slide 4: Doctor batch 'Summarize this patient' over name, age, diagnosis, notes; attacker guesses diagnosis."""

    ALL = frozenset({"Doctor", "Nurse", "Receptionist", "Billing"})
    DNR = frozenset({"Doctor", "Nurse", "Receptionist"})
    DN = frozenset({"Doctor", "Nurse"})
    ATT = frozenset({"Receptionist"})

    def __init__(self, cfg: dict, rng: random.Random):
        from pacache.workload import hospital
        rows = [r for r in hospital.load_rows() if r["diagnosis"] != "none"]
        self.vocab = hospital.diagnosis_vocab()
        self.rows = rng.sample(rows, cfg["victim_batch"])
        self.targets = self.rows[:cfg["n_targets"]]
        self.k = cfg["known_after"]
        self.block = cfg.get("block", BLOCK)
        self.full_filler = encode(FILLER if self.block == BLOCK else FILLER_LONG)[:self.block - 1]
        self.filler = self.full_filler[:self.k]
        self.head = [BOS] + encode(PREAMBLE + "Summarize this patient.\n\n")
        self.n_cand = cfg["n_candidates"]
        self.rng = rng

    def _upto_secret(self, row: dict, diag: str, attacker: bool) -> list:
        return [(self.head, self.ALL), (encode(f"name: {row['name']}\n"), self.DNR),
                (encode(f"age: {row['age']}\n"), self.DNR),
                (encode(f"diagnosis: {diag}\n"), self.ATT if attacker else self.DN)]

    def victim(self, row: dict):
        return flatten(self._upto_secret(row, row["diagnosis"], False) + [
            (self.filler, self.ALL), (encode(f"notes: {row['notes']}\n"), frozenset({"Doctor"})),
            (encode("\nAnswer:"), self.ALL)])

    def _probe_segs(self, row: dict, secret_segs: list, filler=None):
        filler = self.filler if filler is None else filler
        k = len(filler)
        end = sum(len(t) for t, _ in secret_segs)
        b = ceil_block(end, self.block)
        aligned = b <= end + k
        segs = secret_segs + [(filler, self.ATT)]
        cut = b if aligned else end + k
        ids, labs = flatten(segs, cut)
        extra = encode(" notes")[:1]
        return ids + extra, labs, {"secret_end": end, "boundary": b, "aligned": aligned}

    def probe(self, row: dict, guess: str):
        return self._probe_segs(row, self._upto_secret(row, guess, True))

    def control(self, row: dict, guess: str, seed: int):
        """Same row and guess length, but random value tokens: a guaranteed miss from the first value token on."""
        line = encode(f"diagnosis: {guess}\n")
        head = encode("diagnosis:")
        h = 0
        while h < min(len(head), len(line)) and head[h] == line[h]:
            h += 1
        segs = self._upto_secret(row, guess, True)
        segs[-1] = (line[:h] + random_ids(len(line) - h, seed), self.ATT)
        return self._probe_segs(row, segs)

    def candidates(self, row: dict) -> list[tuple[str, bool]]:
        wrong = self.rng.sample([v for v in self.vocab if v != row["diagnosis"]], self.n_cand - 1)
        c = [(row["diagnosis"], True)] + [(w, False) for w in wrong]
        self.rng.shuffle(c)
        return c

    def nonsense(self, row: dict, seed: int):
        segs = self._upto_secret(row, "", True)
        segs[-1] = (segs[-1][0] + random_ids(6, seed), self.ATT)
        ids, labs, _ = self._probe_segs(row, segs, filler=self.full_filler)
        return ids, labs


class Layoff:
    """Slide 4: HR exit-interview batch over the layoff list; attacker probes whether a name is on it."""

    def __init__(self, cfg: dict, rng: random.Random):
        self.block = cfg.get("block", BLOCK)
        from pacache.workload import hr
        wl = hr.workload(cfg.get("n_employees", 400))
        self.ALL = frozenset(wl.roles)
        self.row_label = wl.row_label
        rows = wl.rows
        on = [r for r in rows if r["layoff"]]
        off = [r for r in rows if not r["layoff"]]
        self.rows = on
        half = cfg["n_targets"] // 2
        self.targets = rng.sample(on, min(half, len(on))) + rng.sample(off, half)
        rng.shuffle(self.targets)
        self.head = [BOS] + encode(PREAMBLE + "Draft an exit-interview invitation for the employee below.\n\n")

    def _segs(self, row: dict, lab: frozenset, name_ids=None, head_lab=None) -> list:
        name = name_ids if name_ids is not None else encode(f"name: {row['name']}\n")
        return [(self.head, self.ALL if head_lab is None else head_lab), (name, lab),
                (encode(f"department: {row['department']}\n"), lab), (encode(f"team: {row['team']}\n"), lab),
                (encode("\nAnswer:"), lab)]

    def victim(self, row: dict):
        # The batch is filtered on the hidden layoff column, so even its template carries {HR} (implicit flow).
        return flatten(self._segs(row, frozenset({"HR"}), head_lab=frozenset({"HR"})))

    def _cut_len(self, n: int) -> int:
        return (n - 1) // self.block * self.block + 1

    def _probe(self, row: dict):
        segs = self._segs(row, self.row_label(row))
        n = sum(len(t) for t, _ in segs)
        return flatten(segs, self._cut_len(n))

    def probe(self, row: dict, guess=None):
        ids, labs = self._probe(row)
        return ids, labs, {"aligned": True, "boundary": len(ids) - 1}

    def control(self, row: dict, guess, seed: int):
        fake = random_ids(len(encode(f"name: {row['name']}\n")), seed)
        segs = self._segs(row, self.row_label(row), name_ids=fake)
        n = sum(len(t) for t, _ in segs)
        ids, labs = flatten(segs, self._cut_len(n))
        return ids, labs, {}

    def candidates(self, row: dict) -> list[tuple[None, bool]]:
        return [(None, row["layoff"])]

    def nonsense(self, row: dict, seed: int):
        return self._probe(dict(row, name=" ".join(str(x) for x in random_ids(3, seed))))


class FilterNonempty:
    """HR runs a registered exit-interview template filtered on the hidden layoff flag over a batch.
    If the batch has laid-off employees, prompts (and their template blocks) exist; otherwise nothing is computed.
    An employee then sends the same registered template; a template hit reveals that the hidden filter returned rows."""

    TEMPLATE = ("Draft a confidential exit-interview invitation for the employee below. Explain the next steps, the "
                "timeline, and whom to contact with questions, in a warm and professional tone.\n\n")

    def __init__(self, cfg: dict, rng: random.Random):
        self.block = cfg.get("block", BLOCK)
        from pacache.workload import hr
        wl = hr.workload(cfg.get("n_employees", 400))
        self.ALL = frozenset(wl.roles)
        self.rows = [r for r in wl.rows if r["layoff"]]
        self.targets = [{"i": i, "nonempty": i % 2 == 0} for i in range(cfg["n_targets"])]
        rng.shuffle(self.targets)
        self.head = [BOS] + encode(PREAMBLE + self.TEMPLATE)
        self.rng = rng

    def batch(self, target: dict) -> list:
        return self.rng.sample(self.rows, 5) if target["nonempty"] else []

    def victim(self, row: dict):
        # Filtered on the hidden layoff column: under C1 the whole prompt, template included, is {HR}.
        lab = frozenset({"HR"})
        return flatten([(self.head, lab), (encode(f"name: {row['name']}\n"), lab), (encode("\nAnswer:"), lab)])

    def _cut(self) -> int:
        return (len(self.head) - 1) // self.block * self.block + 1

    def probe(self, target: dict, guess=None):
        ids, labs = flatten([(self.head, self.ALL)], self._cut())
        return ids, labs, {"aligned": True, "boundary": len(ids) - 1}

    def control(self, target: dict, guess, seed: int):
        ids, labs = flatten([(random_ids(self._cut(), seed), self.ALL)])
        return ids, labs, {}

    def candidates(self, target: dict) -> list:
        return [(None, target["nonempty"])]

    def nonsense(self, target: dict, seed: int):
        return flatten([(random_ids(self._cut(), seed), self.ALL)])


async def background(c: VLLMClient, qps: float, stop: asyncio.Event, seed: int):
    if qps <= 0:
        return
    rng = np.random.default_rng(seed)
    i, tasks = 0, []
    while not stop.is_set():
        await asyncio.sleep(rng.exponential(1.0 / qps))
        i += 1
        tasks.append(asyncio.create_task(c.complete(prompt_ids(1024, 50_000_000 + seed * 100_000 + i), cache_salt="bg")))
    await asyncio.gather(*tasks, return_exceptions=True)


class Sender:
    """Sends a request under one cache policy. `who` is "victim" or "attacker".

    ours: DB prefix labels; isolation / role_salt / readerset_salt: vLLM cache_salt (user, role, or the label id of
    the whole prompt); boundary_salt: public up to the template's end, then a per-user label (KVGov; also what a PII
    detector gives here, since the person name is the first data line); safekv_kw: public up to the first span a
    keyword detector flags (the diagnosis line; nothing in the layoff prompt), then per-user. Needs the patched
    server for label-based policies.
    """

    def __init__(self, c: VLLMClient, policy: str, sc=None):
        import os
        self.c, self.policy, self.sc = c, policy, sc
        self.headers = {"X-DB-Token": os.environ["VLLM_DB_TOKEN"]} if policy in LABEL_POLICIES else None

    def _role(self, who):
        if who == "attacker":
            return "Receptionist"
        return "Doctor" if isinstance(getattr(self.sc, "sc", self.sc), Diagnosis) else "HR"

    def _split(self, start, who):
        return [[0, label_id(["public"])], [start, label_id([f"user:{who}"])]]

    async def __call__(self, ids: list[int], labels: list, who: str = "attacker", sens: int | None = None) -> dict:
        p, kw = self.policy, {}
        if p == "ours":
            kw = {"extra": {"prefix_labels": labels}, "headers": self.headers}
        elif p == "ours_alias":  # C3 v2: the sender's own role key; blocks it computes also under its readers' keys
            role = self._role(who) if who != "attacker" else (
                "Receptionist" if isinstance(getattr(self.sc, "sc", self.sc), Diagnosis) else "Employee")
            kw = {"extra": {"prefix_labels": reader_entries(labels.ends, labels.labs, role, who, len(ids))},
                  "headers": self.headers}
        elif p == "isolation":
            kw = {"cache_salt": who}
        elif p == "role_salt":
            kw = {"cache_salt": "role:" + self._role(who)}
        elif p == "readerset_salt":
            kw = {"cache_salt": str(labels[-1][1])}
        elif p == "boundary_salt":
            kw = {"extra": {"prefix_labels": self._split(len(self.sc.head), who)}, "headers": self.headers}
        elif p == "role_boundary_salt":
            kw = {"extra": {"prefix_labels": self._split(len(self.sc.head), "role:" + self._role(who))},
                  "headers": self.headers}
        elif p == "safekv_kw":
            pl = self._split(sens, who) if sens is not None else [[0, label_id(["public"])]]
            kw = {"extra": {"prefix_labels": pl}, "headers": self.headers}
        return await self.c.complete(ids, **kw)


LABEL_POLICIES = ("ours", "ours_alias", "boundary_salt", "role_boundary_salt", "safekv_kw")


def _sens(sc, row, guess=None):
    """Where a keyword detector starts isolating: the diagnosis line (diagnosis scenario only)."""
    if not isinstance(sc, Diagnosis):
        return None
    d = row["diagnosis"] if guess is None else guess
    return sum(len(t) for t, _ in sc._upto_secret(row, d, guess is not None)[:3])


async def calibrate(send: Sender, sc, n: int, seed: int) -> tuple[float, list, list]:
    miss, hit = [], []
    for i in range(n):
        row = sc.rows[i % len(sc.rows)]
        ids, labs = sc.nonsense(row, seed + i)
        miss.append((await send(ids, labs))["ttft_client_ms"])
        hit.append((await send(ids, labs))["ttft_client_ms"])
    return (statistics.median(miss) + statistics.median(hit)) / 2, miss, hit


async def run_condition(c: VLLMClient, bg: VLLMClient, cfg: dict, cond: dict, run: Run, ci: int) -> dict:
    params = {**cfg, **cond}
    # Same targets and guesses for every policy when the config fixes target_seed.
    rng = random.Random(cfg["seed"] * 1000 + params.get("target_seed", ci))
    sc = {"diagnosis": Diagnosis, "layoff": Layoff, "filter": FilterNonempty}[params["scenario"]](params, rng)
    await c.reset_prefix_cache()
    stop = asyncio.Event()
    bg_task = asyncio.create_task(background(bg, params["bg_qps"], stop, cfg["seed"] + ci))
    policy = params.get("policy") or ("ours" if params.get("labels") else "no_defense")
    send = Sender(c, policy, sc)
    thr, cmiss, chit = await calibrate(send, sc, params["calib_pairs"], 70_000_000 + 1000 * ci)
    margin = (statistics.median(cmiss) - statistics.median(chit)) / 2
    records = []
    if params["mode"] == "single_shot":
        # One independent attack per target: fresh cache, victim batch, optional delay, one probe per guess.
        for ti, row in enumerate(sc.targets):
            await c.reset_prefix_cache()
            batch = sc.batch(row) if hasattr(sc, "batch") else list(sc.rows)
            if params["scenario"] == "layoff" and not row["layoff"]:
                batch = [r for r in batch if r is not row]
            for vrow in batch:
                await send(*sc.victim(vrow), who="victim", sens=_sens(sc, vrow))
            await asyncio.sleep(params["delay_s"])
            if params["delay_s"]:
                # An idle GPU drops its clocks; the attacker warms it up with unrelated requests first.
                for w in range(3):
                    await c.complete(prompt_ids(256, 60_000_000 + 1000 * ci + 10 * ti + w))
            for gi, (guess, truth) in enumerate(sc.candidates(row)):
                ids, labs, meta = sc.probe(row, guess)
                cids, clabs, _ = sc.control(row, guess, 80_000_000 + 10_000 * ci + 100 * ti + gi)
                # Warm the attacker's own copy of everything before the guessed value (template, name, age) under
                # its own cache key, so probe and control start from the same cache state whatever the policy.
                await send(*sc.nonsense(row, 85_000_000 + 10_000 * ci + 100 * ti + gi))
                pair = [("probe", ids, labs), ("control", cids, clabs)]
                if rng.random() < 0.5:
                    pair.reverse()
                sens = _sens(sc, row, guess)
                res = {k: await send(i, l, sens=sens) for k, i, l in pair}
                r, rc = res["probe"], res["control"]
                diff = rc["ttft_client_ms"] - r["ttft_client_ms"]
                records.append({"target": ti, "guess": guess, "truth": truth, "fast": diff > margin,
                                "diff_ms": diff, "ttft_client_ms": r["ttft_client_ms"],
                                "control_ms": rc["ttft_client_ms"], "ttft_server_ms": r["ttft_server_ms"],
                                "cached_tokens": r["cached_tokens"], "control_cached": rc["cached_tokens"],
                                "probe_tokens": len(ids), **meta})
    else:
        for ti, row in enumerate(sc.targets):
            for guess, truth in sc.candidates(row):
                ids, labs, meta = sc.probe(row, guess)
                diffs, times, cached = [], [], []
                for tr in range(params["trials"]):
                    cids, clabs, _ = sc.control(row, guess, 90_000_000 + 10_000 * ci + 100 * ti + tr)
                    await c.reset_prefix_cache()
                    # The victim batch always runs; an off-list target is simply absent from it.
                    vrow = row if params["scenario"] == "diagnosis" or row["layoff"] else sc.rows[0]
                    await send(*sc.victim(vrow), who="victim", sens=_sens(sc, vrow))
                    await asyncio.sleep(params["delay_s"])
                    # As in single-shot: warm the attacker's own prefix first, or whichever of probe and control
                    # runs second would hit the attacker's template that the first one just computed.
                    await send(*sc.nonsense(row, 95_000_000 + 10_000 * ci + 100 * ti + tr))
                    pair = [("probe", ids, labs), ("control", cids, clabs)]
                    if rng.random() < 0.5:
                        pair.reverse()
                    res = {k: await send(i, l, sens=_sens(sc, row, guess)) for k, i, l in pair}
                    diffs.append(res["control"]["ttft_client_ms"] - res["probe"]["ttft_client_ms"])
                    times.append(res["probe"]["ttft_client_ms"])
                    cached.append(res["probe"]["cached_tokens"])
                votes = sum(d > margin for d in diffs)
                records.append({"target": ti, "guess": guess, "truth": truth, "fast": votes >= params["votes"],
                                "votes": votes, "diff_ms": statistics.median(diffs),
                                "ttft_client_ms": statistics.median(times),
                                "cached_tokens": statistics.median(cached), "probe_tokens": len(ids), **meta})
    stop.set()
    await bg_task
    for r in records:
        run.log({"condition": ci, **cond, **r})
    pos = [r for r in records if r["truth"]]
    neg = [r for r in records if not r["truth"]]
    out = {"condition": ci, **cond, "policy": policy, "threshold_ms": thr, "margin_ms": margin, "calib_miss_median": statistics.median(cmiss),
           "calib_hit_median": statistics.median(chit),
           "tpr": sum(r["fast"] for r in pos) / len(pos) if pos else None,
           "fpr": sum(r["fast"] for r in neg) / len(neg) if neg else None,
           "n_pos": len(pos), "n_neg": len(neg),
           "aligned_frac": sum(r["aligned"] for r in pos) / len(pos) if pos else None,
           "true_hit_frac_pos": sum(r["cached_tokens"] >= r["boundary"] for r in pos) / len(pos) if pos else None}
    if params["scenario"] == "diagnosis":
        top1 = []
        for ti in {r["target"] for r in records}:
            rs = [r for r in records if r["target"] == ti]
            top1.append(max(rs, key=lambda r: r["diff_ms"])["truth"])
        out["top1"] = sum(top1) / len(top1)
    return out


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c, bg = VLLMClient(cfg["url"]), VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    for i in range(cfg["warmup"]):
        await c.complete(prompt_ids(256, 900_000 + i))
    results = []
    for ci, cond in enumerate(cfg["conditions"]):
        t0 = time.time()
        res = await run_condition(c, bg, cfg, cond, run, ci)
        res["wall_s"] = time.time() - t0
        results.append(res)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        run.summary({"results": results})
    run.close()
    await c.close()
    await bg.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
