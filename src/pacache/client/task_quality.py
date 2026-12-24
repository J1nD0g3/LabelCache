"""E20: task accuracy against ground truth under the original, GGR, and label-aware column orders."""
import argparse
import asyncio
import json
import random
import re

from scipy.stats import binomtest

from pacache.client.runlog import Run, env_info, load_config
from pacache.client.vllm_client import VLLMClient
from pacache.layout.layout import column_order
from pacache.workload import liu
from pacache.workload.common import Template, Workload, build_spans, to_ids

# Each task hides its ground-truth column from the prompt; the reader is the role that may read the review.
TASKS = {
    "movies": {"truth": "reviewtype", "role": "Analyst", "per_class": 300,
               "instruction": "Is the critic's review below positive or negative? Answer positive or negative.",
               "parse": lambda t: {"positive": "Fresh", "negative": "Rotten"}.get(first_word(t))},
    "products": {"truth": "rating", "role": "Moderator", "per_class": 120,
                 "instruction": "How many stars (1 to 5) did the reviewer below give the product? Answer with the number.",
                 "parse": lambda t: (lambda m: f"{m.group(0)}.0" if m else None)(re.search(r"[1-5]", t))},
}


def first_word(t: str) -> str:
    w = t.strip().split()
    return w[0].strip(".,:;!").lower() if w else ""


def task_workload(name: str):
    spec, task = liu.SPECS[name], TASKS[name]
    rows = liu.load_rows(name, max_rows=20000)
    everyone = frozenset(spec["roles"])
    col = {c: frozenset(spec["labels"].get(c, everyone)) for c in spec["columns"]}
    cols = [c for c in spec["columns"] if task["role"] in col[c] and c != task["truth"]]
    tpl = Template(f"{name}_task", task["instruction"], cols, [task["role"]])
    return Workload(f"liu_{name}", rows, col, spec["roles"], [tpl]), tpl


def mcnemar(a: list[bool], b: list[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    return binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0


async def main(cfg_path: str):
    cfg = load_config(cfg_path)
    run = Run(cfg["exp"], cfg)
    c = VLLMClient(cfg["url"])
    run.write_env(env_info(await c.metrics_text(), cfg["gpu"]))
    sem = asyncio.Semaphore(cfg["concurrency"])
    out = {}
    for name in cfg["tasks"]:
        task = TASKS[name]
        wl, tpl = task_workload(name)
        rng = random.Random(cfg["seed"])
        by_class = {}
        for r in wl.rows:
            if r[task["truth"]] and r[tpl.columns[0]]:
                by_class.setdefault(r[task["truth"]], []).append(r)
        sample = [r for k in sorted(by_class) for r in rng.sample(by_class[k], min(task["per_class"], len(by_class[k])))]
        orders = {lay: column_order(wl, tpl.columns, lay) for lay in cfg["layouts"]}

        async def one(i, row, lay):
            spans = build_spans(wl, tpl, row, task["role"], column_order=orders[lay])
            async with sem:  # a fresh salt per request: no reuse, so only the column order differs
                r = await c.complete(to_ids(spans)[0], max_tokens=cfg["max_tokens"], cache_salt=f"{name}-{lay}-{i}")
            return i, lay, r["text"]

        res = await asyncio.gather(*(one(i, row, lay) for i, row in enumerate(sample) for lay in cfg["layouts"]))
        texts = {(i, lay): t for i, lay, t in res}
        correct = {lay: [task["parse"](texts[(i, lay)]) == row[task["truth"]] for i, row in enumerate(sample)]
                   for lay in cfg["layouts"]}
        parsed = {lay: sum(task["parse"](texts[(i, lay)]) is not None for i in range(len(sample))) for lay in cfg["layouts"]}
        for i, row in enumerate(sample):
            run.log({"task": name, "i": i, "truth": row[task["truth"]],
                     "outputs": {lay: texts[(i, lay)] for lay in cfg["layouts"]}})
        out[name] = {"n": len(sample), "orders": orders,
                     "accuracy": {lay: sum(v) / len(v) for lay, v in correct.items()},
                     "parsed": parsed,
                     "same_answer_vs_original": {lay: sum(task["parse"](texts[(i, lay)]) == task["parse"](texts[(i, "original")])
                                                          for i in range(len(sample))) / len(sample)
                                                 for lay in cfg["layouts"] if lay != "original"},
                     "mcnemar_p_vs_original": {lay: mcnemar(correct["original"], correct[lay])
                                               for lay in cfg["layouts"] if lay != "original"}}
        if name == "products":
            def mae(lay):
                errs = [abs(float(task["parse"](texts[(i, lay)]) or 3.0) - float(row["rating"])) for i, row in enumerate(sample)]
                return sum(errs) / len(errs)
            out[name]["mae"] = {lay: mae(lay) for lay in cfg["layouts"]}
        print(name, json.dumps(out[name]))
    run.summary(out)
    run.close()
    await c.close()
    print("run dir:", run.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    asyncio.run(main(ap.parse_args().config))
