"""SQL guard: decide whether a model-written query may run, *before* it runs.

Instead of trusting the model (or scanning the text with regexes), the query is parsed by
DuckDB's own parser (``json_serialize_sql``) and the resulting syntax tree is checked:

1. exactly one statement, and it must be a SELECT (a ``WITH`` is a SELECT with CTEs),
   so DDL/DML/``COPY``/``ATTACH``/``PRAGMA`` are rejected by construction;
2. every table the tree touches must be on the tool's allow-list (CTE names excluded);
3. no table functions that reach outside the database (``read_csv``, ``glob`` ...);
4. optionally: two tables must never be combined with ``UNION`` (see ``Policy``).

Table names come from the parser, so a table mentioned inside a comment or a string
literal can neither trigger a false block nor slip past the check.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field

import duckdb

_PARSER = duckdb.connect()          # in-memory, used only to parse
_PARSER_LOCK = threading.Lock()

SAFE_TABLE_FUNCTIONS = {"generate_series", "range", "unnest"}


@dataclass(frozen=True)
class Policy:
    """What one tool is allowed to touch."""

    name: str
    tables: frozenset[str]
    # sets of tables that must not appear together under one UNION / INTERSECT / EXCEPT
    no_union: tuple[frozenset[str], ...] = ()
    hints: dict[str, str] = field(default_factory=dict)   # blocked table -> hint for the model


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    tables: set[str] = field(default_factory=set)


def _walk(node, visit) -> None:
    if isinstance(node, dict):
        visit(node)
        for v in node.values():
            _walk(v, visit)
    elif isinstance(node, list):
        for v in node:
            _walk(v, visit)


def _function_name(node) -> str | None:
    if isinstance(node, dict):
        if node.get("function_name"):
            return str(node["function_name"]).lower()
        for v in node.values():
            found = _function_name(v)
            if found:
                return found
    return None


def parse(sql: str) -> dict:
    """Return {tables, functions, set_ops} or {"error": message}."""
    try:
        with _PARSER_LOCK:
            raw = _PARSER.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
        root = json.loads(raw)
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"Could not parse the SQL ({type(exc).__name__})."}

    if root.get("error"):
        return {"error": "Only a single SELECT / WITH query can be run."}
    statements = root.get("statements") or []
    if len(statements) != 1:
        return {"error": "Only one statement can be run at a time."}
    node = statements[0]["node"]
    if node.get("type") not in ("SELECT_NODE", "SET_OPERATION_NODE"):
        return {"error": "Only SELECT / WITH queries can be run."}

    ctes: set[str] = set()
    tables: set[str] = set()
    functions: set[str] = set()
    set_ops: list[set[str]] = []

    def collect_ctes(n):
        cmap = n.get("cte_map")
        if isinstance(cmap, dict):
            ctes.update(str(e.get("key", "")).lower() for e in cmap.get("map", []))

    def collect_tables(n, into):
        if n.get("type") == "BASE_TABLE":
            into.add((n.get("table_name") or "").lower())

    def collect_all(n):
        t = n.get("type")
        if t == "TABLE_FUNCTION":
            name = _function_name(n.get("function") or n)
            if name:
                functions.add(name)
        elif t == "SET_OPERATION_NODE":
            under: set[str] = set()
            _walk(n, lambda m: collect_tables(m, under))
            set_ops.append(under)

    _walk(node, collect_ctes)
    _walk(node, lambda n: collect_tables(n, tables))
    _walk(node, collect_all)
    return {"tables": tables - ctes, "functions": functions, "set_ops": [s - ctes for s in set_ops]}


def check(sql: str, policy: Policy) -> Verdict:
    if not isinstance(sql, str) or not sql.strip():
        return Verdict(False, "Empty query.")
    parsed = parse(sql)
    if "error" in parsed:
        return Verdict(False, parsed["error"])

    tables: set[str] = parsed["tables"]
    forbidden = tables - policy.tables
    if forbidden:
        hint = " ".join(policy.hints[t] for t in sorted(forbidden) if t in policy.hints)
        return Verdict(
            False,
            f"Tool '{policy.name}' cannot access: {', '.join(sorted(forbidden))}. "
            f"Allowed tables: {', '.join(sorted(policy.tables))}. {hint}".strip(),
            tables,
        )

    external = parsed["functions"] - SAFE_TABLE_FUNCTIONS
    if external:
        return Verdict(False, f"External table functions are not allowed: {', '.join(sorted(external))}.", tables)

    for group in policy.no_union:
        if any(group <= members for members in parsed["set_ops"]):
            return Verdict(False, f"{' and '.join(sorted(group))} cannot be combined with UNION/INTERSECT/EXCEPT. "
                                  "Use a JOIN, or answer from each table separately.", tables)

    return Verdict(True, "", tables)
