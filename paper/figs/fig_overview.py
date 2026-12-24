"""System overview (full width): the DB labels every prompt span (C1), lays the prompt out so labels
narrow late (C2), and vLLM caches each block under the key of every reader of its prefix (C3).

Claim: a user reuses a cached prefix only if they may read it; the receptionist's guess of a
diagnosis misses exactly like a cold prefill, while the nurse reuses the shared part and the diagnosis.
Concrete instance: Hospital row (name, age, diagnosis); roles Doctor, Nurse, Receptionist.
Colors: label = reader set, broad (pale teal) to narrow (slate); the receptionist's own literal gold;
reused blocks teal with the word "hit" (identity never by color alone).
"""
from archfig import GAP, SIZE, Figure, Rect
from archfig.geom import row_of

from style import HIT, L_ALL, L_MID, L_USER, OURS, PALE_DB, PALE_LAYOUT, PALE_VLLM

S = SIZE["small"]
fig = Figure("text")
A = fig.area
strip, body = A.take("top", 11, gap=4)
body = Rect(body.x, body.y, body.w, 100)
panels_r, _ = body.take("bottom", 12, gap=2)
p1r, p2r, p3r = panels_r.cols([1.2, 0.95, 1.25], gap=24)
row_h = 11

# (1) DB engine with C1
fig.panel(p1r, fill=PALE_DB)
inner = p1r.inset(GAP["inset"] + 1)
users_r, rest = inner.take("left", 30, gap=12)
pol_r, eng_r = rest.rows([1.3, 1], gap=9)
u1 = fig.icon("person", users_r.cx, pol_r.cy - 4, 12, label="Doctor")
u2 = fig.icon("person", users_r.cx, eng_r.cy - 4, 12, label="Recept.")
fig.table(pol_r, [["Role", "Readable columns"], ["Doctor", "all"], ["Nurse", "all but notes"],
                  ["Recept.", "name, age"]], widths=[0.8, 1.6])
w_rw = fig.fit("Query\nrewrite", size=S)[0] + 4
w_lp = fig.fit("**Label**\n**propagation**", size=S)[0] + 4
rw_r, lp_r = row_of(eng_r, [w_rw, w_lp], gap=14, align="w")
rw = fig.box(Rect(rw_r.x, eng_r.y, rw_r.w, eng_r.h), "Query\nrewrite", fill="white", size=S)
lp = fig.box(Rect(lp_r.x, eng_r.y, lp_r.w, eng_r.h), "**Label**\n**propagation**", fill=OURS, size=S)
fig.connect(rw, lp)
xj = rw.rect.l - 6
fig.arrow(u1.e, (xj, u1.e[1]), (xj, rw.rect.cy - 4), (rw.rect.l, rw.rect.cy - 4))
fig.arrow((u2.e[0], rw.rect.cy + 4), (rw.rect.l, rw.rect.cy + 4))
fig.caption(p1r.cx, p1r.b + 3, "DB: policies and span labels (C1)", number=1)

# (2) layout, C2
fig.panel(p2r, fill=PALE_LAYOUT)
i2 = p2r.inset(GAP["inset"] + 2)
rows = i2.rows(["8", f"{row_h}", 1, "8", f"{row_h}", "11"], gap=2)
fig.text(i2.l, rows[0].cy, "Column order as written", size=S, weight=600, anchor="start")
fig.cells(rows[1], 1, 4, fills=[[L_ALL, L_MID, L_ALL, L_ALL]], labels=[["Instr.", "dx", "name", "age"]], size=S)
fig.arrow((i2.l + 8, rows[1].b + 2), (i2.l + 8, rows[3].t - 2), label="broad labels first", label_side="right")
fig.text(i2.l, rows[3].cy, "Label-aware order", size=S, weight=600, anchor="start")
lay = fig.cells(rows[4], 1, 4, fills=[[L_ALL, L_ALL, L_ALL, L_MID]], labels=[["Instr.", "name", "age", "dx"]],
                size=S)
c0, c2 = lay.cell(0, 0), lay.cell(0, 2)
fig.brace(c0.l, rows[4].b + 1, c2.r, rows[4].b + 1, side="down", label="shared by every role")
fig.caption(p2r.cx, p2r.b + 3, "Label-aware layout (C2)", number=2)

# (3) vLLM, C3
fig.panel(p3r, fill=PALE_VLLM)
i3 = p3r.inset(GAP["inset"] + 2)
name_w = 34
r3 = i3.rows(["8", f"{row_h}", f"{row_h}", f"{row_h}", 1], gap=3)
fig.text(i3.cx, r3[0].cy, "cached under every **reader's key**; lookup: own key", size=S)


def req_row(r, who, fills, labels):
    fig.text(r.l + name_w - 3, r.cy, who, size=S, weight=600, anchor="end")
    return fig.cells(Rect(r.l + name_w, r.y, r.w - name_w, r.h), 1, 4, fills=[fills], labels=[labels], size=S)


req_row(r3[1], "Cached", [L_ALL, L_ALL, L_ALL, L_MID], ["B0", "B1", "B2", "B3: dx"])
req_row(r3[2], "Nurse", [HIT] * 4, ["hit"] * 4)
req_row(r3[3], "Recept.", [HIT, HIT, HIT, L_USER], ["hit", "hit", "hit", "miss"])
fig.text(i3.cx, r3[4].cy, "B3 has no Recept. key: **a cold miss**", size=S)
fig.caption(p3r.cx, p3r.b + 3, "Reader-keyed prefix cache (C3)", number=3)

fig.arrow((p1r.r + 2, lp.rect.cy), (p2r.l - 2, lp.rect.cy), sw=1.0)
fig.arrow((p2r.r + 2, p2r.cy), (p3r.l - 2, p2r.cy), sw=1.0)

fig.legend([("box", L_ALL, "All roles"), ("box", L_MID, "Doctor, Nurse"), ("box", L_USER, "Recept. literal"),
            ("box", HIT, "Reused block")], A.cx, strip.y)
fig.ignore.add("grayscale")  # reused cells also say "hit"; every cell names its column
fig.save("out/overview")
