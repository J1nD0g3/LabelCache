import numbers
from collections import defaultdict
from dataclasses import dataclass

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from pacache.workload.common import PREAMBLE, fmt_value

AGGS = {exp.Avg: "avg", exp.Sum: "sum", exp.Count: "count", exp.Min: "min", exp.Max: "max"}
# Scalar functions whose inputs are exactly their Column children (lineage = the columns they mention).
SCALARS = (exp.Lower, exp.Upper, exp.RegexpLike, exp.Length, exp.Abs, exp.Round, exp.Coalesce, exp.Cast, exp.Case, exp.If)
CONSTANTS = (exp.Literal, exp.Boolean, exp.Null)
NUMERIC_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "FLOAT",
                 "DOUBLE"}
FETCH_TYPES = NUMERIC_TYPES | {"BOOLEAN", "VARCHAR"}
# Allow-list over the whole AST: node types C1 labels, and for some the only arguments they may carry. Anything
# else (PIVOT, SAMPLE, USING, set operations, ...) is rejected, so a forgotten construct fails closed.
ALLOWED_NODES = (exp.Select, exp.From, exp.Join, exp.Table, exp.TableAlias, exp.Identifier, exp.Column, exp.Alias,
                 exp.Where, exp.Group, exp.Anonymous, exp.Star, exp.DataType, exp.Paren, exp.Not, exp.Neg,
                 exp.And, exp.Or, exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Is, exp.In, exp.Between,
                 exp.Like, exp.ILike, exp.Add, exp.Sub, exp.Mul, exp.Div, exp.DPipe) + CONSTANTS + SCALARS + tuple(AGGS)
ALLOWED_ARGS = {exp.Select: {"expressions", "from_", "from", "where", "joins", "group"},
                exp.From: {"this"}, exp.Table: {"this", "alias"}, exp.TableAlias: {"this"},
                exp.Join: {"this", "on"}, exp.Column: {"this", "table"}, exp.In: {"this", "expressions"},
                exp.Group: {"expressions"}, exp.Count: {"this", "big_int"}, exp.Anonymous: {"this", "expressions"}}


class PolicyError(Exception):
    pass


@dataclass
class Policy:
    role: str
    table: str
    row_predicate: str | None
    allowed_columns: list[str] | str


class PolicyDB:
    """RLS-style policies over DuckDB tables, with label propagation for LLM(...) calls (C1)."""

    def __init__(self, tables: dict[str, pd.DataFrame], policies: list[Policy], roles: list[str],
                 templates=(), strict_selection: bool = False, registered_queries=(), activity: str | None = None,
                 user_roles: dict | None = None):
        """templates: instruction texts registered by the administrator (like views); by default none is, so
        every instruction is text the issuer wrote and carries the issuer's role (None registers every instruction:
        the broadest labels, for tests of data flow only).
        strict_selection: predicates the issuer wrote (e.g. a hand-picked list of row ids) also carry the issuer's
        role, for issuers whose choices may encode what they read in earlier queries; registered_queries are whole
        queries the administrator scheduled (normalized SQL), whose selection no issuer chose.
        activity: "open" (queries are public: any reader of a prompt may hit it), "strict" (as strict_selection), or
        "up" (every span of an ad-hoc query is also limited to roles that may read all its issuer may read).
        user_roles: every role each user may assume (default: only the role it acts under). A user's choices may use
        anything any of its roles may read, so up labels take the roles above all of them."""
        self.templates = None if templates is None else set(templates)
        self.activity = activity or ("strict" if strict_selection else "open")
        self.user_roles = {u: list(rs) for u, rs in (user_roles or {}).items()}
        self.registered_queries = {self.normalize(q) for q in registered_queries}
        self.mutants: frozenset = frozenset()  # labeling rules switched off, only to test the tests (E22)
        self.roles = list(roles)
        self.tables = {}
        self.con = duckdb.connect(config={"threads": 2})  # small tables; keeps parallel checks light on the CPU
        for name, df in tables.items():
            df = df.copy()
            if "_rid" not in df.columns:
                df.insert(0, "_rid", range(len(df)))
            self.tables[name] = df
            # Loaded once into a native table, so converting a stored value can fail only here, never in a query.
            self.con.register("__load", df)
            self.con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM __load')
            self.con.unregister("__load")
        self.pol = {(p.role, p.table): p for p in policies}
        for p in policies:
            self._check_row_predicate(p)
        self._row_labels = {}
        self._visible = {}

    @property
    def strict_selection(self) -> bool:
        return self.activity == "strict"

    @strict_selection.setter
    def strict_selection(self, on: bool) -> None:
        if on:
            self.activity = "strict"
        elif self.activity == "strict":
            self.activity = "open"

    def up_roles(self, role: str) -> frozenset:
        """Roles whose view contains `role`'s whole view, from the policies alone: on every table `role` may read,
        a superset of its columns and of its row predicate's columns (which decide the rows it sees), and no row
        predicate of their own (or the same one). Whatever `role` chooses can depend only on what it may read, so its
        activity tells these roles nothing they may not read."""
        out = {role}
        m = self.mutants
        pcols = lambda p: set() if "up_predcols" in m else {c.name for c in (
            sqlglot.parse_one(p.row_predicate, read="duckdb").find_all(exp.Column) if p.row_predicate else ())}
        mine = [(t, p, self.allowed(role, t) | pcols(p)) for (r, t), p in self.pol.items() if r == role]
        for r in self.roles:
            if all((q := self.pol.get((r, t))) is not None and need <= self.allowed(r, t)
                   and (not q.row_predicate or q.row_predicate == p.row_predicate or "up_anypred" in m)
                   for t, p, need in mine):
                out.add(r)
        return frozenset(out)

    def allowed(self, role: str, table: str) -> set[str]:
        p = self.pol.get((role, table))
        if p is None:
            return set()
        cols = set(self.tables[table].columns) - {"_rid"}
        return cols if p.allowed_columns == "*" else set(p.allowed_columns)

    def col_label(self, table: str, col: str) -> frozenset:
        if col == "_rid":
            return frozenset(r for r in self.roles if (r, table) in self.pol)
        return frozenset(r for r in self.roles if col in self.allowed(r, table))

    def row_labels(self, table: str) -> dict[int, frozenset]:
        if table not in self._row_labels:
            members = defaultdict(set)
            for r in self.roles:
                p = self.pol.get((r, table))
                if p is None:
                    continue
                where = f" WHERE {p.row_predicate}" if p.row_predicate else ""
                for (rid,) in self.con.execute(f"SELECT _rid FROM {table}{where}").fetchall():
                    members[rid].add(r)
            self._row_labels[table] = {rid: frozenset(v) for rid, v in members.items()}
        return self._row_labels[table]

    @staticmethod
    def _ancestors(node):
        p = node.parent
        while p is not None:
            yield p
            p = p.parent

    def _aliases(self, q: exp.Select) -> dict[str, str]:
        return {t.alias_or_name: t.name for t in q.find_all(exp.Table)}

    def _resolve(self, col: exp.Column, aliases: dict[str, str]) -> tuple[str, str]:
        if col.table:
            if col.table not in aliases:
                raise PolicyError(f"unknown table alias {col.table}")
            return col.table, col.name
        owners = [a for a, t in aliases.items() if col.name in self.tables[t].columns]
        if len(owners) != 1:
            raise PolicyError(f"ambiguous or unknown column {col.name}")
        return owners[0], col.name

    PREDICATE_NODES = (exp.Column, exp.Identifier, exp.Paren, exp.Not, exp.Neg, exp.And, exp.Or, exp.EQ, exp.NEQ,
                       exp.LT, exp.LTE, exp.GT, exp.GTE, exp.Is, exp.In, exp.Between, exp.Like, exp.ILike, exp.Add,
                       exp.Sub, exp.Mul, exp.Div, exp.DPipe, exp.Lower, exp.Upper, exp.Length, exp.Abs, exp.Coalesce,
                       exp.DataType) + CONSTANTS

    def _check_row_predicate(self, p: Policy) -> None:
        """Row predicates must be deterministic functions of their own row: no subqueries, no
        other tables, no session or volatile functions, so the rows a role sees, and which roles see all of them,
        follow from the predicate's columns alone (the row label, rls flow, and up labels rely on it)."""
        if not p.row_predicate:
            return
        q = sqlglot.parse_one(p.row_predicate, read="duckdb")
        cols = set(self.tables[p.table].columns)
        for n in q.walk():
            if type(n) not in self.PREDICATE_NODES:
                raise PolicyError(f"row predicate of {p.role} on {p.table}: unsupported {type(n).__name__}")
            if isinstance(n, exp.Column) and ((n.table and n.table != p.table) or n.name not in cols):
                raise PolicyError(f"row predicate of {p.role} on {p.table}: column {n.sql()} is not of {p.table}")

    def visible_table(self, role: str, table: str) -> str:
        """The rows of a table the role may see, materialized before any user expression runs (a security barrier):
        a user's predicate, join condition or argument is never evaluated on a row outside its view, so whether a
        query fails, and what it returns, cannot depend on such rows."""
        if (role, table) not in self._visible:
            name = f"__vis_{len(self._visible)}"
            p = self.pol[(role, table)]
            where = f" WHERE {p.row_predicate}" if p.row_predicate else ""
            self.con.execute(f'CREATE TEMP TABLE {name} AS SELECT * FROM "{table}"{where}')
            self._visible[(role, table)] = name
        return self._visible[(role, table)]

    def rewrite(self, sql: str, role: str) -> exp.Select:
        """Reject disallowed column references and AND in the role's row predicates."""
        q = sqlglot.parse_one(sql, read="duckdb")
        self._check_fragment(q)
        aliases = self._aliases(q)
        for col in q.find_all(exp.Column):
            alias, name = self._resolve(col, aliases)
            if name != "_rid" and name not in self.allowed(role, aliases[alias]):
                raise PolicyError(f"role {role} may not read {aliases[alias]}.{name}")
            col.set("table", exp.to_identifier(alias))
        preds = []
        for alias, table in aliases.items():
            p = self.pol.get((role, table))
            if p is None:
                raise PolicyError(f"role {role} has no access to {table}")
            if p.row_predicate:
                pred = sqlglot.parse_one(p.row_predicate, read="duckdb")
                for c in pred.find_all(exp.Column):
                    c.set("table", exp.to_identifier(alias))
                preds.append(pred)
        for pred in preds:
            q = q.where(pred, copy=False)
        return q

    @staticmethod
    def _check_fragment(q) -> None:
        """Fail closed outside select / project / join / filter / aggregate: these constructs are not labeled."""
        if not isinstance(q, exp.Select):
            raise PolicyError("only single SELECT queries are supported")
        for n in q.walk():
            if type(n) not in ALLOWED_NODES:
                raise PolicyError(f"unsupported construct: {type(n).__name__}")
            allowed = ALLOWED_ARGS.get(type(n))
            extra = {k for k, v in n.args.items() if v not in (None, False, [], "")} - (allowed or set(n.args))
            if extra:
                raise PolicyError(f"unsupported {type(n).__name__} clause: {sorted(extra)}")
        for key in ("order", "limit", "offset", "distinct", "having", "qualify"):
            if q.args.get(key):
                raise PolicyError(f"unsupported clause: {key}")
        if len(list(q.find_all(exp.Select))) > 1 or q.find(exp.Union) or q.find(exp.Window):
            raise PolicyError("subqueries, set operations, and window functions are not supported")
        # Every input column must appear as a Column node, or the grant check and lineage miss it.
        top = q.args.get("joins") or []
        for j in q.find_all(exp.Join):
            if not any(j is t for t in top):
                raise PolicyError("only flat joins are supported (no parenthesized or nested joins)")
            if j.args.get("using") or j.args.get("method"):
                raise PolicyError("joins must use explicit ON conditions (no USING or NATURAL)")
        src = q.args.get("from_") or q.args.get("from")
        if not isinstance(src, exp.From) or not all(isinstance(x, exp.Table) for x in [src.this] + [j.this for j in top]):
            raise PolicyError("FROM and JOIN must name plain tables")
        for t in q.find_all(exp.Table):
            if not isinstance(t.this, exp.Identifier):
                raise PolicyError("FROM items must be plain tables")
        for ta in q.find_all(exp.TableAlias):
            if ta.args.get("columns"):
                raise PolicyError("table aliases may not rename columns")
        for n in q.walk():
            if isinstance(n, exp.Star) and not isinstance(n.parent, exp.Count):
                raise PolicyError("* is only supported in COUNT(*)")
            if isinstance(n, exp.Func) and not (isinstance(n, SCALARS + (exp.Connector, exp.Binary)) or type(n) in AGGS
                                                or (isinstance(n, exp.Anonymous) and n.name.upper() == "LLM")):
                raise PolicyError(f"unsupported function: {n.sql(dialect='duckdb')[:40]}")

    @staticmethod
    def _fail_closed(spans: list[dict], role: str, user: str) -> tuple[list[dict], bool]:
        """Invariant behind P1: the requester's role is in every prefix label of its own prompt. Where it is not
        (or the label is empty), key the rest of the prompt to this user alone."""
        lab, out, hit = None, [], False
        for sp in spans:
            lab = set(sp["label"]) if lab is None else lab & set(sp["label"])
            if hit or role not in lab:
                hit = True
                # A user: tag survives the prefix intersection (labels.meet), so the key is this user's alone.
                sp = dict(sp, label=sorted({role, f"user:{user}"}))
            out.append(sp)
        return out, hit

    def static_row_label(self, role: str, aliases: dict[str, str]) -> frozenset:
        """Who may see a row the query returns, from the policies alone: roles with no row predicate on every
        table involved (they see all rows), plus the issuer (its predicate defines its own view). Labels must not
        depend on data: a row label computed from hidden predicate columns would let a cross-role hit reveal them."""
        lab = frozenset(self.roles)
        for table in aliases.values():
            lab &= frozenset(r for r in self.roles if (r, table) in self.pol and not self.pol[(r, table)].row_predicate)
        return lab | {role}

    def scope_label(self, role: str, aliases: dict[str, str]) -> frozenset:
        """Roles that see every row the query may scan; a prompt's existence and an aggregate's value may depend on
        any of them. Same policy-only rule as the row label."""
        return self.static_row_label(role, aliases)

    def _label_of(self, e: exp.Expression, aliases, role: str) -> frozenset:
        """Static label of an LLM argument, before row and implicit-flow labels."""
        if isinstance(e, exp.Column):
            alias, name = self._resolve(e, aliases)
            return self.col_label(aliases[alias], name)
        if isinstance(e, CONSTANTS):
            return frozenset({role})
        if isinstance(e, exp.Anonymous) and e.name.upper() == "LLM":
            lab = frozenset(self.roles)
            for a in e.expressions[1:]:
                lab &= self._label_of(a, aliases, role)
            if self.templates is not None and e.expressions[0].name not in self.templates:
                lab &= frozenset({role})  # a nested instruction the issuer wrote
            return lab
        lab = frozenset(self.roles)
        for c in e.find_all(exp.Column):
            alias, name = self._resolve(c, aliases)
            lab &= self.col_label(aliases[alias], name)
        for lit in e.find_all(*CONSTANTS):
            lab &= frozenset({role})  # a constant the issuer wrote
        return lab

    @staticmethod
    def normalize(sql: str) -> str:
        return sqlglot.parse_one(sql, read="duckdb").sql(dialect="duckdb")

    def llm_requests(self, sql: str, role: str, user: str, scheduled: bool = False) -> list[dict]:
        """Run an LLM-SQL query for a user and return T03-format labeled trace records, one per LLM call.
        scheduled: the administrator's scheduler submitted this query (matching the text of a
        registered query is not enough, since an issuer could type it by hand at a moment of its choosing)."""
        scheduled = scheduled and self.normalize(sql) in self.registered_queries
        strict = self.activity == "strict" and not scheduled
        q = self.rewrite(sql, role)
        aliases = self._aliases(q)
        def is_llm(n):
            return isinstance(n, exp.Anonymous) and n.name.upper() == "LLM"

        calls = [f for f in q.find_all(exp.Anonymous) if is_llm(f) and not any(is_llm(p) for p in self._ancestors(f))]
        if len(calls) != 1:
            raise PolicyError("a query must have exactly one top-level LLM(...) call")
        llm = calls[0]
        if not (isinstance(llm.expressions[0], exp.Literal) and llm.expressions[0].is_string):
            raise PolicyError("the first LLM(...) argument must be the instruction string")
        instr = llm.expressions[0].name
        args = llm.expressions[1:]
        user_q = sqlglot.parse_one(sql, read="duckdb")
        where = user_q.args.get("where")
        implicit = frozenset(self.roles)
        # GROUP BY keys decide which groups (and so which prompts) exist, like filters do.
        ugroup = user_q.args.get("group")
        m = self.mutants
        flow_exprs = ([where.this] if where and "where_flow" not in m else []) \
            + [j.args.get("on") for j in user_q.args.get("joins") or [] if j.args.get("on") and "on_flow" not in m] \
            + (list(ugroup.expressions) if ugroup and "group_flow" not in m else [])
        for fe in flow_exprs:
            for c in fe.find_all(exp.Column):
                alias, name = self._resolve(c, aliases)
                implicit &= self.col_label(aliases[alias], name)
            if strict:
                implicit &= frozenset({role})  # any predicate the issuer wrote may encode what it read
        # The issuer's own row predicate decides which rows get prompts. Other roles must be able to read its
        # columns to share them; the issuer itself may (the predicate defines its own view), so it stays in.
        rls = frozenset(self.roles)
        for alias, table in aliases.items():
            p = self.pol.get((role, table))
            if p is not None and p.row_predicate:
                for c in sqlglot.parse_one(p.row_predicate, read="duckdb").find_all(exp.Column):
                    rls &= self.col_label(table, c.name)
        if "rls_flow" not in m:
            implicit &= rls | {role}
        group = q.args.get("group")
        group_cols = list(group.expressions) if group else []
        prov = q.copy()
        prov.set("group", None)
        sel = [exp.alias_(exp.column("_rid", table=a), f"__rid_{a}") for a in aliases]
        arg_exprs = []
        grouped_q = bool(group_cols) or any(isinstance(x, tuple(AGGS)) for x in args)
        if any(isinstance(g, CONSTANTS) for g in group_cols):
            raise PolicyError("GROUP BY must name columns or expressions, not positions")
        for i, a in enumerate(args):
            agg = next((k for k in AGGS if isinstance(a, k)), None)
            inner = a.this if agg else a
            if any(c.name == "_rid" for c in a.find_all(exp.Column)):
                raise PolicyError("_rid may select rows but not appear in a prompt")  # gaps reveal hidden rows
            if grouped_q and not agg and not is_llm(inner) and not isinstance(inner, CONSTANTS) \
                    and inner.sql() not in {g.sql() for g in group_cols} \
                    and not (isinstance(inner, exp.Alias) and inner.this.sql() in {g.sql() for g in group_cols}):
                raise PolicyError("a grouped query's LLM arguments must be aggregates or GROUP BY keys")
            if is_llm(inner) or any(is_llm(n) for n in inner.find_all(exp.Anonymous)):
                raise PolicyError("nested LLM(...) calls are not supported")
            static = frozenset(self.roles) if isinstance(inner, exp.Star) else self._label_of(inner, aliases, role)
            plain = inner.this if isinstance(inner, exp.Alias) else inner
            if not isinstance(plain, (exp.Column, exp.Star) + CONSTANTS) and "error_flow" not in m:
                # Evaluating a computed argument can fail on some values (a cast, an overflow), and a failed query
                # sends no prompt at all: whether any prompt exists depends on its inputs, as on a filter's.
                for c in plain.find_all(exp.Column):
                    alias, name = self._resolve(c, aliases)
                    implicit &= self.col_label(aliases[alias], name)
                if strict:
                    implicit &= frozenset({role})
            if strict and not (isinstance(plain, (exp.Column, exp.Star)) or is_llm(plain)):
                static &= frozenset({role})  # a computed value may encode which rows the issuer picked
            if is_llm(inner):
                inner = exp.Literal.string("[LLM output]")
            if isinstance(inner, exp.Star):
                inner = exp.Literal.number(1)
            arg_exprs.append((a, agg, inner, static))
            sel.append(exp.alias_(inner.copy(), f"__arg_{i}"))
        for gi, g in enumerate(group_cols):
            sel.append(exp.alias_(g.copy(), f"__grp_{gi}"))
        prov.set("expressions", sel)
        if "barrier" not in m:
            for t in list(prov.find_all(exp.Table)):
                t.replace(exp.Table(this=exp.to_identifier(self.visible_table(role, t.name)),
                                    alias=exp.TableAlias(this=exp.to_identifier(t.alias_or_name))))
        # Fetching must not fail on a value (a DATE 'infinity' has no pandas form): every column whose type pandas
        # may not represent is fetched as text, a total cast; sums and averages need numbers, decided by type alone.
        types = {r[0]: r[1] for r in self.con.execute(f"DESCRIBE {prov.sql(dialect='duckdb')}").fetchall()}
        for e in prov.expressions:
            if types.get(e.alias) not in FETCH_TYPES:
                e.set("this", exp.cast(e.this, "VARCHAR"))
        for i, (a, agg, inner, static) in enumerate(arg_exprs):
            if agg in (exp.Avg, exp.Sum) and types.get(f"__arg_{i}") not in NUMERIC_TYPES:
                raise PolicyError("SUM and AVG need a numeric argument")
        df = self.con.execute(prov.sql(dialect="duckdb")).fetchdf()
        static_rows = frozenset(self.roles) if "row_label" in m else self.static_row_label(role, aliases)

        def rowlab(r) -> frozenset:
            return static_rows

        df["__rowlab"] = [rowlab(r) for _, r in df.iterrows()]
        grouped = bool(group_cols) or any(agg for _, agg, _, _ in arg_exprs)
        if grouped:
            keys = [f"__grp_{i}" for i in range(len(group_cols))]
            groups = df.groupby(keys, sort=True, dropna=False) if keys else [((), df)]  # SQL keeps NULL groups
        else:
            groups = [((), df.iloc[[i]]) for i in range(len(df))]
        scope = frozenset(self.roles) if "scope" in m else self.scope_label(role, aliases)
        group_label = frozenset(self.roles)
        for g in group_cols:
            group_label &= self._label_of(g, aliases, role)
        out = []
        for _, g in groups:
            contrib = frozenset(self.roles)
            for lab in g["__rowlab"]:
                contrib &= lab
            # An aggregate depends on every row its filter was evaluated over, not only the rows that passed.
            base = contrib & implicit & (group_label & scope if grouped and "agg_scope" not in m else frozenset(self.roles))
            # A prompt exists only if its row passed the filters, so even the template carries their implicit flow.
            # A prompt exists only if its row passed the filters over the scanned rows, so even the template
            # carries the filters' implicit flow and the scan scope.
            instr_lab = scope if "template_flow" in m else implicit & scope
            if self.templates is not None and instr not in self.templates and not scheduled:
                instr_lab &= frozenset({role})
            spans = [{"text": PREAMBLE + instr.rstrip() + "\n\n", "label": sorted(instr_lab),
                      "kind": "instruction"}]
            for i, (a, agg, inner, static) in enumerate(arg_exprs):
                vals = g[f"__arg_{i}"]
                if agg:
                    v = {"avg": vals.mean, "sum": vals.sum, "count": vals.count, "min": vals.min, "max": vals.max}[AGGS[agg]]()
                    name = f"{AGGS[agg]}_{inner.name if isinstance(inner, exp.Column) else 'value'}"
                    v = round(float(v), 2) if isinstance(v, numbers.Number) else v  # numpy scalars included
                else:
                    v = vals.iloc[0]
                    name = (a.alias if isinstance(a, exp.Alias) else a.name if isinstance(a, exp.Column)
                            else "llm_output" if isinstance(a, exp.Anonymous) else f"arg{i}")
                lab = static & base
                if isinstance(a, exp.Alias) and not (isinstance(a.this, exp.Column) and a.alias == a.this.name):
                    lab &= frozenset({role})  # the alias text is the issuer's own writing
                spans.append({"text": f"{name}: {fmt_value(v)}\n", "label": sorted(lab), "kind": "data", "column": name})
            spans.append({"text": "\nAnswer:", "label": sorted(base), "kind": "suffix"})
            row_ids = {a: [int(x) for x in g[f"__rid_{a}"]] for a in aliases}
            if self.activity == "up" and not scheduled and "up_flow" not in m:
                up = frozenset(self.roles)
                for r in set(self.user_roles.get(user, [])) | {role}:
                    up &= self.up_roles(r)
                spans = [dict(s, label=sorted(set(s["label"]) & up)) for s in spans]
            spans, fallback = self._fail_closed(spans, role, user)
            out.append({"user": user, "role": role, "query_id": None, "template": instr, "fallback": fallback,
                        "row_id": row_ids, "spans": spans})
        return out
