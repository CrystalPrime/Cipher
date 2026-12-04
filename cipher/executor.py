"""Runs guarded SQL on a read-only DuckDB connection and records what happened.

One ``Run`` object lives for one chat request. It owns:

* the *captured result* — the SELECT is executed exactly once and its rows are stored, so the
  table, chart and Excel export are built from the very rows the model saw (this matters for
  ``ORDER BY random()``: re-running the query would show the user a different list);
* the *trace* — every tool call, guard verdict and timing, shown in the UI;
* the text of every tool result the model saw, used by the invented-ID check.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import duckdb

from . import guard

MAX_LLM_CHARS = 4_000        # characters of a result the model gets to read
MAX_STORED_ROWS = 50_000     # rows kept for the table / export
QUERY_TIMEOUT_S = 20


@dataclass
class Run:
    steps: list[dict] = field(default_factory=list)
    sql: str | None = None
    cols: list[str] | None = None
    rows: list[tuple] | None = None
    truncated: bool = False
    seen: list[str] = field(default_factory=list)       # raw tool-result text the model saw


def _clip(value, n=300):
    return value[:n] + "…" if isinstance(value, str) and len(value) > n else value


def execute(con: duckdb.DuckDBPyConnection, run: Run, policy: guard.Policy, sql: str) -> str:
    """Guard, run, record. Always returns text for the model (errors included)."""
    started = time.perf_counter()
    step = {"tool": policy.name, "sql": sql, "status": "ok", "detail": "", "ms": 0, "rows": None}
    run.steps.append(step)

    verdict = guard.check(sql, policy)
    if not verdict.ok:
        step.update(status="blocked", detail=verdict.reason, ms=round((time.perf_counter() - started) * 1000))
        return f"Error: {verdict.reason}"

    cur = con.cursor()
    timer = threading.Timer(QUERY_TIMEOUT_S, cur.interrupt)
    timer.start()
    try:
        result = cur.execute(sql)
        cols = [d[0] for d in result.description]
        rows = result.fetchmany(MAX_STORED_ROWS + 1)
    except Exception as exc:                                                   # noqa: BLE001
        step.update(status="error", detail=str(exc).splitlines()[0][:300],
                    ms=round((time.perf_counter() - started) * 1000))
        return f"Error: {step['detail']}"
    finally:
        timer.cancel()
        cur.close()

    run.sql, run.cols = sql, cols
    run.truncated = len(rows) > MAX_STORED_ROWS
    run.rows = rows[:MAX_STORED_ROWS]

    text = str([tuple(_clip(v) for v in r) for r in rows]) if rows else "(no rows)"
    if len(text) > MAX_LLM_CHARS:
        text = (text[:MAX_LLM_CHARS] + f"\n... [TRUNCATED — {len(rows):,}{'+' if run.truncated else ''} rows in total. "
                "The user sees the complete result as a table; do not list rows one by one, summarise.]")
    run.seen.append(text)
    step.update(detail=f"{len(run.rows):,}{'+' if run.truncated else ''} row{'' if len(run.rows) == 1 else 's'} × {len(cols)} col{'' if len(cols) == 1 else 's'}",
                rows=len(run.rows), ms=round((time.perf_counter() - started) * 1000))
    return text
