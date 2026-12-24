"""What hiding query activity costs and what sharing across roles gains (column), as more queries are scheduled.

Data: results/e21_activity, five trace seeds per point at the base setting; every label from C1; per-role keys at
their best of three orders. Prefill saved is a share of no defense's, as in Fig. matrix (0% scheduled is its setting).
Ours with open labels matches no defense within 0.1 points, so the no-defense line is also the most any role-aware key
can reach without revealing which rows an ad-hoc query chose.
Form: one panel per workload where roles share (Products, Hospital), same y scale; three policies as lines; the band
between ours and per-role is the gain from sharing across roles, the band above ours is the cost of hiding ad-hoc
queries. Both are named on the figure.
"""
import statistics

from archfig import Figure, Rect

from style import OURS, latest_rows

rows = latest_rows("e21_activity")
fs = sorted({r["registered"] for r in rows})
xs = [100 * f for f in fs]
GAIN, COST, ROLE = "#B7C6DB", "#E3E3E3", "#7F7F7F"


def share(w, key):
    return [statistics.mean(100 * r[key] / r["no_defense"] for r in rows
                            if r["workload"] == w and r["registered"] == f) for f in fs]


def band(ax, top, bottom, color):
    pts = [ax.px(x, y) for x, y in zip(xs, top)] + [ax.px(x, y) for x, y in reversed(list(zip(xs, bottom)))]
    fig.raw(f'<path d="M{" L".join(f"{a:.2f},{b:.2f}" for a, b in pts)} Z" fill="{color}" stroke="none"/>')


fig = Figure("column")
strip, body = fig.area.take("top", 20, gap=3)
body = Rect(body.x, body.y, body.w - 4, 92)
panels = body.cols([1.13, 1], gap=6)
LO, HI = 76, 101
for i, (rect, w, name) in enumerate(zip(panels, ("liu_products", "hospital"), ("Products", "Hospital"))):
    ours, role = share(w, "label_alias_up"), share(w, "role_salt_best")
    ax = fig.axes(rect.inset(t=9), x=(-4, 104), xticks=[0, 50, 100], y=(LO, HI), yticks=[80, 90, 100],
                  yfmt=(lambda v: f"{v:g}") if i == 0 else (lambda v: ""),
                  ylabel="Saved, % of no defense" if i == 0 else None, xlabel="Scheduled queries (%)")
    band(ax, [100] * len(xs), ours, COST)
    band(ax, ours, role, GAIN)
    ax.hline(100, color="ink", dash="dash", sw=0.8)
    ax.line(xs, role, color=ROLE, marker="^", ms=3.0)
    ax.line(xs, ours, color=OURS, marker="o", ms=3.0, sw=1.4)
    fig.text(rect.cx + (6 if i == 0 else 0), rect.t + 3, f"**{name}**", size=7)
    gains = [o - r for o, r in zip(ours, role)]  # the gain band's height, printed where it fits
    for j in ((0, -1) if i == 0 else (-1,)):
        x = xs[j] + (9 if j == 0 else -9)
        fig.text(ax.X(x), ax.Y((ours[j] + role[j]) / 2), f"**+{gains[j]:.0f}**", size=6.5, color=OURS)
    if i == 0:  # name the bands where they are widest
        fig.text(ax.X(50), ax.Y((ours[2] + role[2]) / 2 - 0.6), "gain from\nsharing", size=6.5)
        fig.text(ax.X(-2), ax.Y(99.2), "cost of hiding", size=6, anchor="start", valign="top")
fig.legend([("dash", "ink", "No defense"), ("line", OURS, "**Ours**"), ("line", ROLE, "Per-role")],
           fig.width / 2, strip.y)
fig.legend([("box", GAIN, "gain from sharing across roles"), ("box", COST, "cost of hiding ad-hoc queries")],
           fig.width / 2, strip.y + 10.5, frame=False)
fig.save("out/crossrole")
