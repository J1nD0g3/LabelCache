from pacache.workload.common import meet

PAD_TEXT = "\n"
LAYOUTS = ("original", "ggr", "label_nopad", "label")


_CACHE: dict[tuple, dict[str, float]] = {}


def _scores(wl, rows) -> dict[str, float]:
    """GGR-style column score: value repetition times squared value length (Liu et al.)."""
    out = {}
    n = len(rows)
    for c in wl.column_labels:
        vals = [str(r.get(c, "")) for r in rows]
        dup = 1 - len(set(vals)) / max(n, 1)
        avg = sum(len(v) for v in vals) / max(n, 1)
        out[c] = dup * avg * avg
    return out


def scores(wl, role=None) -> dict[str, float]:
    """Scores over all rows, or (role given) over the rows that role may see."""
    rows = wl.rows if role is None or wl.row_visible is None else [r for r in wl.rows if wl.row_visible(r, role)]
    # Keyed by content, not id(wl): a garbage-collected workload's id can be reused by another one.
    key = (wl.name, len(wl.rows), tuple(sorted(wl.column_labels)), role if rows is not wl.rows else None,
           hash(tuple(str(r.get("_id", i)) for i, r in enumerate(rows))))
    if key not in _CACHE:
        _CACHE[key] = _scores(wl, rows)
    return _CACHE[key]


def column_order(wl, cols: list[str], layout: str, role=None) -> list[str]:
    if layout == "original":
        return list(cols)
    if layout == "ggr":
        sc = scores(wl)
        return sorted(cols, key=lambda c: -sc[c])
    # The order decides which roles can reuse the next block, so it may depend only on what every reader of the
    # affected blocks may read: ties between different labels are broken by the labels;
    # columns with the same label by scores over the issuer's own rows, which every other reader of that label
    # (roles that see every row scanned) may read as well.
    sc = scores(wl, role)
    return sorted(cols, key=lambda c: (-len(wl.column_labels[c]), sorted(wl.column_labels[c]), -sc[c]))


def order_rows(batch: list[dict], cols: list[str], layout: str) -> list[dict]:
    if layout == "original":
        return sorted(batch, key=lambda r: r["_idx"])
    return sorted(batch, key=lambda r: tuple(str(r[c]) for c in cols))


def mark_alignment(spans: list[dict]) -> list[dict]:
    """Flag spans where the prefix reader set narrows; to_ids pads before them to a block boundary."""
    cur = None
    for s in spans:
        lab = frozenset(s["label"])
        new = meet(cur, lab)
        if cur is not None and new != cur:
            s["align"] = True
        cur = new
    return spans
