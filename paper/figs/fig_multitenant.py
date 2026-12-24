"""Multi-tenant LLM-in-SQL on vLLM (full width): p95 query latency against arrival rate, at the scheduled shares of
Fig. crossrole. Ours (reader keys, up labels) follows no defense on Hospital; on Products it pays for up labels when
every query is ad hoc, and the cost goes away as more queries are scheduled, while per-role keys stay slower
(their p95 over ours at the lowest rate, printed per panel, with 0.1-0.2 q/s added on Products).

Data: results/e19_throughput runs with policies interleaved within every (rate, repeat) (earlier
sequential runs are not included), and results/e39_sched_e2e (Products with 50% and 100% of queries
scheduled, same server and rates). Patched vLLM, 16 users, Poisson arrivals with the same arrival times for every policy,
label-aware layout; mean of 3 repeats of the p95 latency, whiskers from the smallest to the largest repeat.
Form: one panel per setting, log x and log y, a thin solid 2 s target line (gridlines are dashed).
"""
from archfig import Figure, Rect

from style import OURS, csv_rows

p95, rng = {}, {}
for r in csv_rows("multitenant"):  # src/pacache/analysis/paper_data.py multitenant()
    k = (r["setting"], int(r["context_tokens"]), r["policy"], float(r["rate"]))
    p95[k] = float(r["p95_mean"])
    rng[k] = (float(r["p95_min"]), float(r["p95_max"]), int(r["n"]))
# Hospital (the cache fits), then Products at Fig. crossrole's scheduled shares (results/e39_sched_e2e); HR and the
# 10-row Products trace are in the text.
SETTINGS = [("hospital", 1024), ("liu_products", 0), ("liu_products_sched50", 0), ("liu_products_sched100", 0),
            ("liu_products", 1024), ("liu_products_sched100", 1024)]
settings = [s for s in SETTINGS if any(k[:2] == s for k in p95)]
NAMES = {"hospital": "Hospital", "hr": "HR", "liu_products": "Products", "liu_products_10rows": "Products, 10 rows",
         "liu_products_sched50": "Products", "liu_products_sched100": "Products"}
SCHED = lambda w: int(w.split("sched")[1]) if "sched" in w else 0
POL = [("no_defense", "No defense", "#BFBFBF", "o"), ("isolation", "Per-user", "#8C8C8C", "s"),
       ("role_salt", "Per-role", "#404040", "^"), ("ours_open", "Ours, open labels", OURS, None),
       ("ours", "**Ours**", OURS, "o")]

fig = Figure("text")
strip, body = fig.area.take("top", 11, gap=3)
body = Rect(body.x, body.y, body.w, 64)
panels = body.cols(len(settings), gap=6)
X0, X1 = 0.085, 2.4  # one log rate axis for all panels, so the 0.1-0.25 q/s points on Products do not overlap
legend = None
for i, (rect, (w, c)) in enumerate(zip(panels, settings)):
    rates = sorted({k[3] for k in p95 if k[:2] == (w, c)})
    lo, hi = min(rates), max(rates)
    ax = fig.axes(rect.inset(t=15), x=(X0, X1), xlog=True, xticks=[0.1, 0.5, 1, 2], xfmt=lambda v: f"{v:g}",
                  y=(0.1, 90), ylog=True, yticks=[1, 10],
                  yfmt=(lambda v: f"{v:g}") if i == 0 else (lambda v: ""),
                  ylabel="p95 latency (s)" if i == 0 else None, xlabel="Queries/s")
    ax.hline(2.0, color="gray3", dash=None, sw=0.9)  # under the series
    for pol, name, color, mk in POL:
        xs = sorted(r for (w2, c2, p2, r) in p95 if (w2, c2, p2) == (w, c, pol))
        for x in xs if mk else ():  # open labels: line only, no whiskers
            vlo, vhi, n = rng[(w, c, pol, x)]
            if n > 1:
                fig.line((ax.X(x), ax.Y(max(vlo, 0.2))), (ax.X(x), ax.Y(min(vhi, 90))), color=color, sw=0.6,
                         decor=True)
        ax.line(xs, [p95[(w, c, pol, x)] for x in xs], color=color, marker=mk, ms=2.8, dash=None if mk else "long",
                sw=1.4 if pol == "ours" else 1.0, label=name, mfill="white" if pol == "no_defense" else None)
    ratio = p95[(w, c, "role_salt", lo)] / p95[(w, c, "ours", lo)]  # at the lowest rate, not a median
    fig.text(ax.X(X1) - 1.5, ax.Y(0.21), f"per-role = {{{OURS}|**{ratio:.1f}×**}} ours", size=6,
             anchor="end", valign="middle", bg="auto")
    x0 = rect.cx + (5 if i == 0 else 0)
    fig.text(x0, rect.t + 2.2, f"**{NAMES[w]}**" + (", 1k context" if c else ""), size=7, valign="middle")
    fig.text(x0, rect.t + 10.9, "all ad hoc" if not SCHED(w) else f"{SCHED(w)}% scheduled", size=6.5, valign="middle")
    legend = legend or ax.legend_items
fig.legend(legend + [("line", "gray3", "2 s target")], fig.width / 2, strip.y)
fig.save("out/multitenant")
