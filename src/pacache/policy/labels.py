import hashlib
import hmac
import os

from pacache.workload.common import meet, to_ids


def _secret() -> bytes:
    key = os.environ.get("LABEL_SECRET")
    if not key:
        raise RuntimeError("LABEL_SECRET is not set; label ids need the database's secret key")
    return key.encode()


def label_id(readers) -> str:
    """Opaque id for a reader set under the current policy epoch; only the DB side holds the secret.

    The epoch (LABEL_EPOCH) must change whenever a policy changes, so blocks cached under the old policy are never
    reused under the new one (they age out of the LRU). Labels do not depend on data, so data updates keep it.
    """
    epoch = os.environ.get("LABEL_EPOCH", "0")
    msg = (epoch + "\x1e" + "\x1f".join(sorted(readers))).encode()
    return hmac.new(_secret(), msg, hashlib.sha256).hexdigest()[:24]


def prefix_labels(spans: list[dict]) -> tuple[list[int], list[list]]:
    """Token ids plus [offset, label_id] entries where the prefix reader set changes."""
    ids, ends, _ = to_ids(spans)
    out, cur, start = [], None, 0
    for end, s in zip(ends, spans):
        lab = frozenset(s["label"])
        new = meet(cur, lab)
        if new != cur:
            out.append([start, label_id(new)])
            cur = new
        start = end
    if out:
        out[0][0] = 0
    return ids, out


def prefix_labels_for_ids(ids_len: int, span_ends: list[int], span_labels: list) -> list[list]:
    out, cur, start = [], None, 0
    for end, lab in zip(span_ends, span_labels):
        new = meet(cur, frozenset(lab))
        if new != cur:
            out.append([start, label_id(new)])
            cur = new
        start = end
    if out:
        out[0][0] = 0
    return [x for x in out if x[0] < ids_len]


def reader_id(principal: str) -> str:
    """Key id of one reader (a role, or user:<id> where a prompt is keyed to one user) under the policy epoch."""
    return label_id(["reader\x1d" + principal])


def reader_entries(span_ends: list[int], span_labels: list, role: str, user: str, ids_len: int) -> list[list]:
    """v2 labels: [offset, own key, reader keys] where the prefix reader set changes. The request looks up its own
    principal's key (its role, or itself where the prefix is keyed to one user); a block it computes is also cached
    under the key of every other role in the prefix label."""
    out, cur, start = [], None, 0
    for end, lab in zip(span_ends, span_labels):
        new = meet(cur, frozenset(lab))
        if new != cur:
            tags = sorted(t for t in new if t.startswith("user:"))
            if tags or role not in new:
                out.append([start, reader_id("|".join(tags) or f"user:{user}"), []])
            else:
                out.append([start, reader_id(role), sorted(reader_id(r) for r in new if r != role)])
            cur = new
        start = end
    if out:
        out[0][0] = 0
    return [x for x in out if x[0] < ids_len]


def reader_labels(spans: list[dict], role: str, user: str) -> tuple[list[int], list[list]]:
    ids, ends, _ = to_ids(spans)
    return ids, reader_entries(ends, [s["label"] for s in spans], role, user, len(ids))
