"""Who leaks and who shares (full width): every defense against every attack, next to the reuse it keeps.

Data: figures/paper_attack.csv (single-shot timing on vLLM, results/e08_attack_policies; CacheSolidarity simulated,
attacker the first to reuse), results/e11_sql_attack (the attacker writes SQL through C1; a cell is the advantage of
"the probe's key equals the victim block's key"), results/s4_seeds_rows (prefill saved at the base setting, five trace
seeds, every baseline at its best of three orders). SafeKV (PII) splits these prompts where boundary salts do, so it
shares their vLLM row.
Form: a matrix (attacker's advantage, TPR - FPR in points; red = the attack succeeds) with a dot column (reuse as %
of no defense's: circle = mean of four workloads, diamond = Products, where the policies differ most). The row groups
(leaks / safe), what a cell holds, and ours' row are named on the figure so the caption need not explain them.
"""
import statistics

from archfig import Figure, Rect

from style import BAD, OURS, csv_rows, latest_rows

ROWS = [  # label, savings key, vLLM attack key, SQL attack key
    ("No defense", "no_defense", "no_defense", "no_defense"),
    ("CacheSolidarity", "solidarity", "solidarity_first", "solidarity"),
    ("SafeKV (PII)", "safekv_pii", "boundary_salt", "safekv_pii"),
    ("Boundary salt", "boundary_salt", "boundary_salt", "boundary_salt"),
    ("Per-prompt label", "readerset_salt", "readerset_salt", "readerset_salt"),
    ("Ours, open labels", "label_alias", None, "label_alias"),
    ("Per-user", "isolation", "isolation", "isolation"),
    ("Per-role", "role_salt", "role_salt", "role_salt"),
    ("**Ours**", "label_alias_up", "ours", "label_alias_up"),
]
SAFE_FROM = 6  # rows from here on: no attack succeeds
COLS = [("Diagnosis", "vllm", ("diagnosis",)), ("Layoff", "vllm", ("layoff",)),
        ("Value", "sql", ("diagnosis", "layoff", "rls")), ("Aggregate", "sql", ("aggregate",)),
        ("Filter", "sql", ("filter_nonempty",)), ("Activity", "sql", ("activity", "template"))]

vllm = {(r["policy"], r["scenario"]): 100 * float(r["advantage"]) for r in csv_rows("paper_attack")}
sql = {(r["case"], r["policy"]): 100 * (r["key_tpr"] - r["key_fpr"]) for r in latest_rows("e11_sql_attack")}


def adv(row, col):
    _, src, cases = col
    key = row[2] if src == "vllm" else row[3]
    if key is None:
        return None
    return max(vllm[(key, c)] if src == "vllm" else sql[(c, key)] for c in cases)


R = {"hospital": 4, "hr": 4, "liu_movies": 3, "liu_products": 3}
_all = [r for r in latest_rows("s4_seeds_rows") if r["n_roles"] == R[r["workload"]]]
seeds = []
for r in _all:
    if r["layout"] == "label_nopad":
        same = [x for x in _all if x["workload"] == r["workload"] and x["seed"] == r["seed"]]
        seeds.append({**r, **{p: max(x[p] for x in same if not p.startswith("label_") or x["layout"] == "label_nopad")
                              for p in r if isinstance(r[p], float) and not p.endswith(("_raw_frac", "_viol"))}})
share = {p: {w: statistics.mean(100 * r[p] / r["no_defense"] for r in seeds if r["workload"] == w) for w in R}
         for _, p, _, _ in ROWS}

fig = Figure("text")
row_h, head_h, lab_w = 8.6, 19, 66
body = Rect(fig.area.x, fig.area.y, fig.area.w, head_h + row_h * len(ROWS) + 3)
labs, rest = body.cols([lab_w, body.w - lab_w], gap=4)
grid_r, bar_r = rest.cols([6 * 31, rest.w - 6 * 31], gap=12)
top = body.y + head_h
# Column groups and names.
gv, gs = Rect(grid_r.x, body.y, 2 * 31, 9), Rect(grid_r.x + 2 * 31, body.y, 4 * 31, 9)
fig.text(gv.cx, gv.cy - 1, "**Timing on vLLM**", size=6.5)
fig.text(gs.cx, gs.cy - 1, "**Attack written in SQL**", size=6.5)
for g in (gv, gs):
    fig.line((g.x + 2, g.b), (g.r - 2, g.b), sw=0.5)
for j, (name, _, _) in enumerate(COLS):
    fig.text(grid_r.x + 31 * j + 15.5, body.y + 13.8, name, size=6.5)
LO, HI, num_w = 40, 100, 22
track = Rect(bar_r.x + 4, bar_r.y, bar_r.w - num_w - 10, bar_r.h)
X = lambda v: track.x + track.w * (v - LO) / (HI - LO)
fig.text(bar_r.x, body.y + 4.5, "**Prefill saved, % of no defense's**", size=6.5, anchor="start")
fig.legend([("marker", "o:#8C8C8C", "mean of 4 workloads"), ("marker", "d:white", "Products")],
           track.r + num_w + 6, body.y + 0.2, anchor="ne", frame=False, gap=5)
for v in range(LO, HI + 1, 20):
    fig.text(X(v), body.y + 14.5, f"{v}", size=6.5)
    fig.line((X(v), top), (X(v), top + row_h * len(ROWS)), sw=0.4, color="#BBBBBB", dash="dot", decor=True)
fills, texts = [], []
for row in ROWS:
    fr, tr = [], []
    for col in COLS:
        v = adv(row, col)
        if v is None:
            fr.append("gray1"); tr.append("–")
        elif v >= 25:
            fr.append(BAD if v >= 75 else "red2"); tr.append(f"{{white|**{v:.0f}**}}" if v >= 75 else f"**{v:.0f}**")
        else:
            fr.append("white"); tr.append(f"{round(v):d}".replace("-", "−") if round(v) else "0")  # signed: below chance shows
    fills.append(fr); texts.append(tr)
grid = Rect(grid_r.x, top, grid_r.w, row_h * len(ROWS))
fig.cells(grid, len(ROWS), len(COLS), fills=fills, labels=texts, size=6.5)

for i, row in enumerate(ROWS):
    y = top + row_h * i
    ours = row[1] == "label_alias_up"
    fig.text(labs.r, y + row_h / 2, row[0], size=6.5, anchor="end")
    s = share[row[1]]
    mean, cy = statistics.mean(s.values()), y + row_h / 2
    color = OURS if ours else ("#8C8C8C" if i >= SAFE_FROM else "#D9D9D9")
    fig.line((X(LO), cy), (X(mean), cy), sw=0.6, color="#999999", decor=True)
    fig.marker(X(s["liu_products"]), cy, "d", d=3.6, fill="white")
    fig.marker(X(mean), cy, "o", d=4.0, fill=color)
    fig.text(track.r + num_w + 6, cy, f"**{mean:.1f}**" if ours else f"{mean:.1f}", size=6.5, anchor="end")
# Separator between defenses that leak and those no attack breaks; ours outlined.
ysep = top + row_h * SAFE_FROM
fig.line((labs.x + 12, ysep), (bar_r.r, ysep), sw=0.9, decor=True)
fig.box(Rect(labs.x + 12, top + row_h * (len(ROWS) - 1), bar_r.r - labs.x - 12, row_h), fill=None, stroke=OURS, sw=1.0, r=0.6)
# Row groups named on the figure: defenses some attack breaks, and those none does.
for y0, y1, name, color in ((top, ysep, "**Leaks**", BAD), (ysep, top + row_h * len(ROWS), "**Safe**", "ink")):
    fig.line((labs.x + 6.5, y0 + 1.2), (labs.x + 6.5, y1 - 1.2), sw=0.6, color=color, decor=True)
    fig.text(labs.x + 2.2, (y0 + y1) / 2, name, size=6.5, color=color, rotate=-90)
# What a cell holds.
fig.text(labs.r, body.y + 4.5, "**Hit attacks** (pts)", size=6.5, anchor="end")
fig.legend([("box", BAD, "attack succeeds")], labs.r, body.y + 14.5, anchor="e", frame=False)
fig.ignore.add("box-overlap")  # the outline around ours' row crosses the matrix on purpose
fig.ignore.add("text-near-line")  # the leaks/safe separator runs just under the last leaking row's label
fig.save("out/matrix")
