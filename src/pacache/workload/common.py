import json
import pathlib
import random
from collections import Counter
from dataclasses import dataclass, field

from pacache.workload.tokens import BOS, encode


PREAMBLE = ("You are an assistant inside a SQL engine. The row below is given as 'column: value' lines. "
            "Use only the row, do not invent values, and answer briefly in plain English.\n\n")


@dataclass
class Template:
    name: str
    instruction: str
    columns: list[str] | dict[str, list[str]]
    roles: list[str]
    filter_column: str | None = None
    filter_fn: object = None
    suffix: str = "Answer:"

    def columns_for(self, role: str) -> list[str]:
        return self.columns[role] if isinstance(self.columns, dict) else self.columns


@dataclass
class Workload:
    name: str
    rows: list[dict]
    column_labels: dict[str, frozenset]
    roles: list[str]
    templates: list[Template]
    row_label: object = None
    row_visible: object = None
    extra: dict = field(default_factory=dict)


def fmt_value(v) -> str:
    return str(v).replace("\n", " ").strip()


def few_shot_context(wl: Workload, tpl: Template, n_tokens: int) -> str:
    """Worked examples written into the query template (public columns only), about n_tokens long."""
    if n_tokens <= 0:
        return ""
    everyone = frozenset(wl.roles)
    cols = [c for c in wl.column_labels if wl.column_labels[c] == everyone and c in wl.rows[0]]
    rows = random.Random(f"{wl.name}/{tpl.name}").sample(wl.rows, min(len(wl.rows), 400))
    parts, used = ["Worked examples of the expected format:\n\n"], 0
    for i, r in enumerate(rows):
        ex = f"Example {i + 1}:\n" + "".join(f"{c}: {fmt_value(r[c])[:300]}\n" for c in cols) + "Answer: (omitted)\n\n"
        parts.append(ex)
        used += len(encode(ex))
        if used >= n_tokens:
            break
    return "".join(parts) + "Now the actual row.\n\n"


def scope_label(wl: Workload, role: str) -> frozenset:
    """The engine's policy-only row label: roles that see every row (no row predicate), plus the issuer."""
    key = ("scope", role)
    if key not in wl.extra:
        if wl.row_visible is None:
            lab = frozenset(wl.roles)
        else:
            lab = frozenset(r for r in wl.roles if all(wl.row_visible(x, r) for x in wl.rows)) | {role}
        wl.extra[key] = lab
    return wl.extra[key]


def up_roles(wl: Workload, role: str) -> frozenset:
    """Roles that may read everything `role` may read (every column it is granted, and every row: no row predicate
    of their own), plus the role itself. A choice the role makes can encode only what it may read, so these roles
    learn nothing from its activity (information flows up, never down)."""
    key = ("up", role)
    if key not in wl.extra:
        mine = [lab for c, lab in wl.column_labels.items() if role in lab and c in wl.rows[0]]
        allrows = scope_label(wl, role) - {role} if wl.row_visible is not None else frozenset(wl.roles)
        wl.extra[key] = frozenset(r for r in wl.roles if r == role or (r in allrows and all(r in lab for lab in mine)))
    return wl.extra[key]


def apply_activity(trace: list[dict], wl: Workload, activity: str) -> list[dict]:
    """activity="up": every span of an ad-hoc query is readable only by roles above its issuer (up_roles), so a hit
    reveals another role's activity only to roles that may read all it may read. Scheduled queries keep their labels:
    no issuer chose them. "open" leaves labels as they are (queries are public)."""
    if activity == "open":
        return trace
    assert activity == "up", activity
    out = []
    for rec in trace:
        if not rec.get("registered"):
            up = up_roles(wl, rec["role"])
            rec = dict(rec, spans=[dict(s, label=sorted(set(s["label"]) & up)) for s in rec["spans"]])
        out.append(rec)
    return out


def build_spans(wl: Workload, tpl: Template, row: dict, role: str, column_order=None, context: str = "") -> list[dict]:
    universe = sorted(wl.roles)
    implicit = wl.column_labels[tpl.filter_column] if tpl.filter_column else frozenset(universe)
    scope = scope_label(wl, role)
    rl = scope  # policy-only row label (see scope_label)
    # A prompt exists only if its row passed the template's filter, so the template carries that implicit flow too.
    spans = [{"text": PREAMBLE + tpl.instruction.rstrip() + "\n\n" + context, "label": sorted(implicit & scope),
              "kind": "instruction"}]
    for col in column_order or tpl.columns_for(role):
        lab = wl.column_labels[col] & rl & implicit
        spans.append({"text": f"{col}: {fmt_value(row[col])}\n", "label": sorted(lab), "kind": "data", "column": col})
    spans.append({"text": "\n" + tpl.suffix, "label": sorted(implicit & rl), "kind": "suffix"})
    return spans


def generate(wl: Workload, n_users: int, n_roles: int, overlap: float, rows_per_query: int,
             queries_per_user: int, seed: int, row_order: str = "original",
             sampling: str = "random", layout: str = "original", context_tokens: int = 0,
             registered: float = 0.0, sched_hot: bool = True, activity: str = "open") -> list[dict]:
    """Each query reads rows_per_query rows; an overlap fraction comes from one hot pool shared by all users."""
    rng = random.Random(seed)
    roles = wl.roles[:n_roles]
    users = [(f"u{i:03d}", roles[i % len(roles)]) for i in range(n_users)]
    hot = rng.sample(wl.rows, min(len(wl.rows), 4 * rows_per_query))
    # "partition": a query selects every row of one range of a public key (like a date range), so the selection is
    # a predicate any role may evaluate rather than a hand-picked id list; overlap is the chance of a popular range.
    key = wl.extra.get("partition_key")
    if key:  # a public column with natural groups (HR's team)
        groups = {}
        for r in wl.rows:
            groups.setdefault(r[key], []).append(r)
        parts = [groups[k] for k in sorted(groups)]
    else:
        parts = [wl.rows[i:i + rows_per_query] for i in range(0, len(wl.rows), rows_per_query)]
    prng = random.Random(f"{seed}/partition")  # separate stream: the other sampling modes' traces stay as they were
    hot_parts = prng.sample(range(len(parts)), min(4, len(parts)))
    queries = []
    for ui, (user, role) in enumerate(users):
        allowed = [t for t in wl.templates if role in t.roles]
        visible = [r for r in wl.rows if wl.row_visible is None or wl.row_visible(r, role)]
        for qi in range(queries_per_user):
            tpl = allowed[(qi + ui // len(roles)) % len(allowed)]
            cand = [r for r in visible if tpl.filter_fn is None or tpl.filter_fn(r)]
            # A registered fraction of queries are jobs the administrator scheduled over the current ranges
            # (the popular partitions), so no issuer chose their rows or template.
            sched = registered > 0 and prng.random() < registered
            if sampling == "partition" or sched:
                vis = {r["_id"] for r in cand}
                ok = [i for i in range(len(parts)) if any(r["_id"] in vis for r in parts[i])]
                hot_ok = [i for i in hot_parts if i in set(ok)]
                # sched_hot=False: scheduled jobs draw ranges like ad-hoc partition queries, so a
                # larger scheduled share does not also mean more popular rows.
                if sched and hot_ok and sched_hot:
                    pi = prng.choice(hot_ok)
                else:
                    pi = prng.choice(hot_ok) if hot_ok and prng.random() < overlap else prng.choice(ok)
                picked = [r for r in parts[pi] if r["_id"] in vis]
                from pacache.layout.layout import column_order, order_rows
                cols = column_order(wl, tpl.columns_for(role), layout, role)
                picked = order_rows(picked, cols, "ggr" if layout == "original" and row_order != "original" else layout)
                queries.append((user, role, f"{user}-q{qi}", tpl, picked, cols, sched))
                continue
            cand_ids = {r["_id"] for r in cand}
            hot_c = [r for r in hot if r["_id"] in cand_ids][:rows_per_query]
            n_hot = min(round(overlap * rows_per_query), len(hot_c))
            picked = hot_c[:n_hot]
            ids = {r["_id"] for r in picked}
            rest = [r for r in cand if r["_id"] not in ids]
            k = min(rows_per_query - n_hot, len(rest))
            if sampling == "contiguous":
                start = rng.randrange(max(1, len(rest) - k + 1))
                picked += rest[start:start + k]
            else:
                picked += rng.sample(rest, k)
            from pacache.layout.layout import column_order, order_rows
            cols = column_order(wl, tpl.columns_for(role), layout, role)
            if layout == "original" and row_order != "original":
                picked = order_rows(picked, cols, "ggr")
            else:
                picked = order_rows(picked, cols, layout)
            queries.append((user, role, f"{user}-q{qi}", tpl, picked, cols, False))
    rng.shuffle(queries)
    trace = []
    from pacache.layout.layout import mark_alignment
    contexts = {}
    for user, role, qid, tpl, batch, cols, sched in queries:
        if tpl.name not in contexts:
            contexts[tpl.name] = few_shot_context(wl, tpl, context_tokens)
        for row in batch:
            spans = build_spans(wl, tpl, row, role, column_order=cols, context=contexts[tpl.name])
            if layout == "label":
                spans = mark_alignment(spans)
            trace.append({"user": user, "role": role, "query_id": qid, "template": tpl.name,
                          "row_id": row["_id"], "spans": spans, **({"registered": True} if sched else {})})
    return apply_activity(trace, wl, activity)


def to_ids(spans: list[dict]) -> tuple[list[int], list[int], int]:
    """Token ids with BOS, cumulative span ends, and end of the instruction span."""
    ids, ends, instr_end = [BOS], [], 0
    for s in spans:
        if s.get("align") and len(ids) % 16:
            ids += encode("\n")[:1] * (16 - len(ids) % 16)
            ends[-1] = len(ids)
        ids += encode(s["text"])
        ends.append(len(ids))
        if s["kind"] == "instruction":
            instr_end = len(ids)
    return ids, ends, instr_end


def write_trace(trace: list[dict], path: pathlib.Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in trace:
            f.write(json.dumps(r) + "\n")


def read_trace(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def trace_stats(trace: list[dict], with_tokens: bool = True) -> dict:
    labels = Counter()
    for r in trace:
        for s in r["spans"]:
            if s["kind"] == "data":
                labels["|".join(s["label"]) or "(none)"] += 1
    out = {"requests": len(trace), "users": len({r["user"] for r in trace}),
           "roles": dict(Counter(r["role"] for r in trace)),
           "templates": dict(Counter(r["template"] for r in trace)),
           "data_span_labels": dict(labels.most_common())}
    if with_tokens:
        lens = [len(to_ids(r["spans"])[0]) for r in trace]
        out["mean_tokens"] = sum(lens) / len(lens) if lens else 0
        out["max_tokens"] = max(lens) if lens else 0
        out["total_tokens"] = sum(lens)
    return out


def meet(cur, lab: frozenset) -> frozenset:
    """Prefix reader set after one more span: roles intersect; user: tags (the fail-closed key) accumulate."""
    if cur is None:
        return lab
    return (cur & lab) | frozenset(t for t in cur | lab if t.startswith("user:"))
