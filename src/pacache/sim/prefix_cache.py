from collections import OrderedDict
from dataclasses import dataclass, field

from pacache.workload.common import meet

BLOCK = 16
POLICIES = ("no_defense", "isolation", "boundary_salt", "label_key", "oracle_block", "oracle_token",
            "safekv", "safekv_pii", "solidarity", "role_salt", "readerset_salt", "role_boundary_salt", "label_alias",
            "label_alias_norefresh", "label_alias_refreshall", "label_alias_copy", "label_alias_recompute")


@dataclass
class Request:
    tokens: list[int]
    user: str
    role: str
    span_ends: list[int] = field(default_factory=list)
    span_labels: list[frozenset | None] = field(default_factory=list)
    instr_end: int = 0
    sens_start: int | None = None
    pii_start: int | None = None

    def prefix_readers(self) -> list[frozenset | None]:
        """readers[t] = intersection of span labels over tokens [0, t]; None means unrestricted."""
        out, cur, start = [], None, 0
        for end, lab in zip(self.span_ends, self.span_labels):
            if lab is not None:
                cur = meet(cur, lab)
            out.extend([cur] * (end - start))
            start = end
        out.extend([cur] * (len(self.tokens) - start))
        return out[:len(self.tokens)]


def _first(a, b):
    return min(x for x in (a, b) if x is not None) if (a is not None or b is not None) else None


def _union(a, b):
    return None if a is None or b is None else a | b


def _allowed(role: str, readers) -> bool:
    return readers is None or role in readers


class PrefixCache:
    """Block-level APC model: full blocks only, last prompt token never hit, LRU eviction.

    Each cached block remembers the union of prefix readers of the requests that produced it;
    the policy rule hit(u, p) => role(u) in readers(p) is checked against that stored set.
    """

    def __init__(self, policy: str, capacity_blocks: int, block: int = BLOCK):
        assert policy in POLICIES
        self.policy = policy
        # capacity_blocks is always in 16-token units, so a block-size sweep keeps the KV memory fixed.
        self.block = 1 if policy == "oracle_token" else block
        self.capacity = capacity_blocks * BLOCK // self.block
        self.lru: OrderedDict = OrderedDict()
        self.user_role: dict[str, str] = {}

    def _keys(self, req: Request, readers: list) -> list:
        b, keys, parent = self.block, [], None
        for i in range(len(req.tokens) // b):
            toks = tuple(req.tokens[i * b:(i + 1) * b])
            end = (i + 1) * b
            extra = None
            if self.policy == "isolation" and i == 0:
                extra = ("salt", req.user)
            elif self.policy == "role_salt" and i == 0:
                extra = ("salt", req.role)
            elif self.policy == "readerset_salt" and i == 0:
                # One label for the whole prompt: the reader set of the full prompt (C1 without per-span labels).
                r = readers[-1]
                extra = ("salt", None if r is None else tuple(sorted(r)))
            elif self.policy == "boundary_salt" and end > req.instr_end:
                extra = ("salt", req.user)
            elif self.policy == "role_boundary_salt" and end > req.instr_end:
                # Shared template, then a per-role key: per-role keys with the boundary-salt layout.
                extra = ("salt", req.role)
            elif self.policy == "safekv" and req.sens_start is not None and end > req.sens_start:
                extra = ("salt", req.user)
            elif self.policy == "safekv_pii" and _first(req.sens_start, req.pii_start) is not None \
                    and end > _first(req.sens_start, req.pii_start):
                extra = ("salt", req.user)
            elif self.policy == "label_key":
                r = readers[end - 1]
                extra = ("label", None if r is None else tuple(sorted(r)))
            parent = hash((parent, toks, extra))
            keys.append(parent)
        return keys

    def access(self, req: Request) -> dict:
        readers = req.prefix_readers()
        keys = self._keys(req, readers)
        b = self.block
        self.user_role[req.user] = req.role
        hit, violating, cross, cross_data = 0, 0, 0, 0
        for i in range((len(req.tokens) - 1) // b):
            entry = self.lru.get(keys[i], False)
            if entry is False:
                break
            stored, users = entry
            ok = _allowed(req.role, stored)
            if self.policy.startswith("oracle") and not ok:
                break
            violating += not ok
            hit += 1
            # Only other roles computed this block: the hit reveals their activity (per-role keys never allow it).
            if req.role not in {self.user_role[u] for u in users}:
                cross += 1
                cross_data += (i + 1) * b > req.instr_end
        new_vals = []
        for i, k in enumerate(keys):
            own = readers[(i + 1) * b - 1]
            old = self.lru.pop(k, False)
            if old is False:
                new_vals.append((own, frozenset({req.user})))
            else:
                new_vals.append((_union(old[0], own), old[1] | {req.user}))
        while len(self.lru) + len(keys) > self.capacity and self.lru:
            self.lru.popitem(last=False)
        # Later blocks of a request are evicted first, matching vLLM's reversed free order.
        for k, v in zip(reversed(keys), reversed(new_vals)):
            self.lru[k] = v
        return {"prompt_tokens": len(req.tokens), "cached_tokens": hit * b,
                "violating_tokens": violating * b, "cross_role_tokens": cross * b, "cross_role_data": cross_data > 0}


class SolidarityCache(PrefixCache):
    """CacheSolidarity (Pennas et al., arXiv 2603.10726) with its activator always on.

    Every public entry has an owner (its creator) and an attack flag. A non-owner's hit on an unflagged entry
    flags it and continues; on a flagged entry the non-owner reuses that entry and continues only if the next
    block is its own. Blocks recomputed after such a stop become the requester's private copies: the requester
    reuses them later, but a path that has entered private copies never returns to other users' entries, so a
    copy cannot bypass a flag (once the entry before a secret is flagged, other users' probes miss).
    """

    def __init__(self, capacity_blocks: int, block: int = BLOCK):
        super().__init__("solidarity", capacity_blocks, block)

    def access(self, req: Request) -> dict:
        readers = req.prefix_readers()
        keys = self._keys(req, readers)
        b, u = self.block, req.user
        hit, violating, used = 0, 0, []
        n = (len(req.tokens) - 1) // b
        private = False
        for i in range(n):
            k = keys[i]
            if private or ("pub", k) not in self.lru:
                ent = ("priv", k, u)
                if ent not in self.lru:
                    break
                private = True
            else:
                ent = ("pub", k)
            stored, owner, flag = self.lru[ent]
            violating += not _allowed(req.role, stored)
            hit += 1
            used.append(ent)
            if ent[0] == "pub" and owner != u:
                if not flag:
                    self.lru[ent] = (stored, owner, True)
                elif i + 1 >= n or not (self._own_pub(keys[i + 1], u) or ("priv", keys[i + 1], u) in self.lru):
                    break
        # Recomputed blocks: public if nobody has them yet and the path is still public, else private copies.
        new, private = [], private or (len(used) < n and used and used[-1][0] == "pub" and self.lru[used[-1]][2]
                                       and self.lru[used[-1]][1] != u)
        for k in keys[len(used):]:
            private = private or ("pub", k) in self.lru
            new.append(("priv", k, u) if private else ("pub", k))
        while len(self.lru) + len(new) > self.capacity and self.lru:
            self.lru.popitem(last=False)
        for j, ent in zip(reversed(range(len(keys))), reversed(used + new)):
            own = readers[(j + 1) * b - 1]
            old = self.lru.pop(ent, None)
            self.lru[ent] = (_union(old[0], own), old[1], old[2]) if old else (own, u, False)
        return {"prompt_tokens": len(req.tokens), "cached_tokens": hit * b, "violating_tokens": violating * b}

    def _own_pub(self, k, u) -> bool:
        e = self.lru.get(("pub", k))
        return e is not None and e[1] == u


class AliasCache(PrefixCache):
    """C3 with reader keys (the patch's second version): every principal (a role, or a user where the prompt is
    keyed to one user) has its own hash chain, and a request looks up one key per block, its own principal's. A
    block a request computes is inserted under its own key and, as aliases of the same KV block, under the key of
    every other role in the prefix label at that block. A role hits a block only if some request that computed it had
    the role in its prefix label there. Hits add no aliases; LRU evicts whole KV blocks with all their keys.

    refresh="label": a hit moves a block to the LRU tail only if every principal holding a key to
    the block is in the hitting request's prefix label there, i.e. may see that request's activity; otherwise the
    block keeps its place, so whether it survives does not reveal the hit.

    refresh="recompute": such a hit is a miss from that block on, and the requester's keys move to
    the blocks it computes, so an up-hit neither pins, refreshes, nor saves the requester compute or memory.

    refresh="copy" (copy-on-up-hit): such a hit instead moves the requester's keys for the block to a
    fresh copy, allocated as on a miss. Prefill is still saved, but the lower role's block is neither refreshed nor
    pinned and the requester allocates as many blocks as on a miss, so its activity shows neither in what survives
    nor in how much memory it takes."""

    def __init__(self, capacity_blocks: int, block: int = BLOCK, refresh: str = "label", pool_cap: int | None = None):
        super().__init__({"all": "label_alias_refreshall", "copy": "label_alias_copy",
                          "recompute": "label_alias_recompute"}.get(refresh, "label_alias"),
                         capacity_blocks, block)
        self.refresh = refresh
        self.pool_cap = pool_cap  # per-label LRU pools (E05): each prefix label holds at most pool_cap blocks
        self.blocks: OrderedDict = OrderedDict()  # block id -> [keys, users]
        self.index: dict = {}  # key -> block ids in insertion order; a lookup takes the first (as vLLM's map does)
        self.next_id = 0

    def _chains(self, req: Request, readers: list):
        b, main, aliases, names = self.block, [], [], []
        parent, chain = None, {}
        for i in range(len(req.tokens) // b):
            toks = tuple(req.tokens[i * b:(i + 1) * b])
            r = readers[(i + 1) * b - 1]
            tags = sorted(t for t in (r or ()) if t.startswith("user:"))
            roles = set() if (r is None or tags) else {t for t in r if not t.startswith("user:")}
            if r is not None and not tags and req.role not in roles:
                tags = [f"user:{req.user}"]  # fail closed: the request's role must be in its own prefix label
                roles = set()
            chain = {q: hash((chain.get(q), toks, ("p", q))) for q in roles if q in chain or i == 0}
            principal = tuple(tags) if tags else req.role
            parent = chain[req.role] if not tags and req.role in chain else hash((parent, toks, ("p", principal)))
            main.append(parent)
            aliases.append(set(chain.values()) | {parent})
            names.append(set(chain) | (set(tags) if tags else {req.role}))
        return main, aliases, names

    def access(self, req: Request) -> dict:
        readers = req.prefix_readers()
        main, aliases, names = self._chains(req, readers)
        b = self.block
        self.user_role[req.user] = req.role
        hit, cross, cross_data, used, still, copies = 0, 0, 0, [], [], []
        for i in range((len(req.tokens) - 1) // b):
            bids = self.index.get(main[i])
            if not bids:
                break
            bid = bids[0]
            hit += 1
            r = readers[(i + 1) * b - 1]
            if self.refresh == "recompute" and r is not None and not self.blocks[bid][2] <= set(r):
                hit -= 1
                break  # computed again from here, as a miss; the original is left as it was
            if self.refresh == "copy" and r is not None and not self.blocks[bid][2] <= set(r):
                copies.append((i, bid))  # served from a copy; the original is left as it was
            elif self.refresh == "label" and r is not None and not self.blocks[bid][2] <= set(r):
                still.append(bid)  # hit without refresh: keeps its LRU place (but is not evicted while in use)
            else:
                used.append(bid)
            if req.role not in {self.user_role[u] for u in self.blocks[bid][1]}:
                cross += 1
                cross_data += (i + 1) * b > req.instr_end
        new = len(main) - hit + len(copies)
        if self.refresh == "recompute":  # the requester's keys move to the blocks it computes
            copies = [(i, self.index[main[i]][0]) for i in range(hit, len(main)) if self.index.get(main[i])]
        for i, bid in copies:  # the requester's keys move to the copy
            keys, _, holders = self.blocks[bid]
            for k in aliases[i] & keys:
                self.index[k].remove(bid)
                if not self.index[k]:
                    del self.index[k]
            keys -= aliases[i]
            holders -= names[i]
        held = {bid: self.blocks.pop(bid) for bid in used}  # in use by this request: not evictable (vLLM ref counts)
        if self.pool_cap:
            self._evict_pools(names[hit:], held, set(still))
            new = 0  # each pool made room for its own new blocks
        kept, pinned = [], set(still)
        while len(self.blocks) + len(kept) + len(held) + new > self.capacity and self.blocks:
            old, val = self.blocks.popitem(last=False)
            if old in pinned:
                kept.append((old, val))
                continue
            keys = val[0]
            for k in keys:
                lst = self.index.get(k)
                if lst is not None:
                    lst.remove(old)
                    if not lst:
                        del self.index[k]
        for old, val in kept:  # back to the head, in their order
            self.blocks[old] = val
        for old, _ in reversed(kept):
            self.blocks.move_to_end(old, last=False)
        for bid in still:
            self.blocks[bid][1].add(req.user)
        ids = []
        for i in ([] if self.refresh == "recompute" else [i for i, _ in copies]) + list(range(hit, len(main))):
            bid, self.next_id = self.next_id, self.next_id + 1
            for k in aliases[i]:
                self.index.setdefault(k, []).append(bid)
            ids.append((bid, [set(aliases[i]), {req.user}, names[i]]))
        for bid in used:
            held[bid][1].add(req.user)
        # Later blocks of a request are evicted first, matching vLLM's reversed free order.
        for bid, val in reversed([(x, held[x]) for x in used] + ids):
            self.blocks[bid] = val
        return {"prompt_tokens": len(req.tokens), "cached_tokens": hit * b, "violating_tokens": 0,
                "cross_role_tokens": cross * b, "cross_role_data": cross_data > 0}


def _drop(cache, old):
    for k in cache.blocks.pop(old)[0]:
        lst = cache.index.get(k)
        if lst is not None:
            lst.remove(old)
            if not lst:
                del cache.index[k]


def _evict_pools_impl(cache, new_names, held, pinned):
    """Per-label pools: before inserting new blocks, evict the oldest unused blocks of each new block's label."""
    from collections import Counter
    need = Counter(frozenset(n) for n in new_names)
    for lab, k in need.items():
        members = [bid for bid, val in cache.blocks.items() if frozenset(val[2]) == lab]
        count = len(members) + sum(frozenset(v[2]) == lab for v in held.values())
        for old in [bid for bid in members if bid not in pinned]:
            if count + k <= cache.pool_cap:
                break
            _drop(cache, old)
            count -= 1


AliasCache._evict_pools = _evict_pools_impl


def make_cache(policy: str, capacity_blocks: int, block: int = BLOCK) -> PrefixCache:
    # label_alias is the final C3 (label-scoped refresh, as the vLLM patch); label_alias_norefresh is its older name.
    # label_alias_refreshall refreshes on every hit (E38, E41).
    if policy in ("label_alias", "label_alias_norefresh"):
        return AliasCache(capacity_blocks, block, refresh="label")
    if policy == "label_alias_refreshall":
        return AliasCache(capacity_blocks, block, refresh="all")
    if policy == "label_alias_copy":
        return AliasCache(capacity_blocks, block, refresh="copy")
    if policy == "label_alias_recompute":
        return AliasCache(capacity_blocks, block, refresh="recompute")
    return SolidarityCache(capacity_blocks, block) if policy == "solidarity" else PrefixCache(policy, capacity_blocks, block)


def simulate(requests: list[Request], policy: str, capacity_blocks: int, keep_per_request: bool = False,
             block: int = BLOCK) -> dict:
    cache = make_cache(policy, capacity_blocks, block)
    per = [cache.access(r) for r in requests]
    p = sum(x["prompt_tokens"] for x in per)
    c = sum(x["cached_tokens"] for x in per)
    v = sum(x["violating_tokens"] for x in per)
    out = {"policy": policy, "requests": len(per), "prompt_tokens": p, "cached_tokens": c,
           "saved_frac": c / p if p else 0.0, "violating_tokens": v,
           "violating_frac_of_cached": v / c if c else 0.0,
           "requests_with_violation": sum(x["violating_tokens"] > 0 for x in per),
           "cross_role_frac": sum(x.get("cross_role_tokens", 0) for x in per) / p if p else 0.0,
           "requests_cross_role_data": sum(x.get("cross_role_data", False) for x in per) / len(per) if per else 0.0}
    if keep_per_request:
        out["per_request"] = per
    return out
