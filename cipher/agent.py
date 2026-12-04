"""The agent loop: model -> guarded tool call -> model ... -> answer + table + chart + warnings."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import duckdb

from . import checks, executor, guard
from .llm import LLM
from .prompt import SYSTEM_PROMPT, TOOLS

MAX_STEPS = 8
HISTORY_TURNS = 10
TABLE_PREVIEW_ROWS = 500

POLICIES = {
    "query_sales": guard.Policy(
        name="query_sales",
        tables=frozenset({"sales", "customers"}),
        hints={"returns": "For returns and return reasons use the query_returns tool."},
    ),
    "query_returns": guard.Policy(
        name="query_returns",
        tables=frozenset({"returns", "sales"}),                  # sales is readable for JOINs / rates
        no_union=(frozenset({"returns", "sales"}),),              # but a return is never a sale
        hints={"customers": "Customer details are available via query_sales."},
    ),
}


@dataclass
class Answer:
    text: str
    elapsed: float
    model: str
    steps: list[dict] = field(default_factory=list)
    run: executor.Run | None = None
    chart: dict | None = None
    warning: str | None = None


def _build_user_message(question: str, history: list[dict]) -> str:
    if not history:
        return question
    lines = [f"{'User' if h.get('role') == 'user' else 'Assistant'}: {h.get('text', '')}"
             for h in history[-HISTORY_TURNS:]]
    return "Previous conversation:\n" + "\n".join(lines) + f"\n\nCurrent question: {question}"


def ask(question: str, history: list[dict], llm: LLM, con: duckdb.DuckDBPyConnection) -> Answer:
    started = time.perf_counter()
    run = executor.Run()
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": _build_user_message(question, history)}]
    text = ""

    for _ in range(MAX_STEPS):
        reply = llm.complete(messages, TOOLS, run)
        if not reply.tool_calls:
            text = (reply.content or "").strip()
            break
        messages.append({
            "role": "assistant", "content": reply.content or "",
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                           for c in reply.tool_calls],
        })
        for call in reply.tool_calls:
            policy = POLICIES.get(call.name)
            if policy:
                out = executor.execute(con, run, policy, str(call.arguments.get("sql", "")))
            else:
                out = f"Error: unknown tool '{call.name}'."
                run.steps.append({"tool": call.name, "sql": str(call.arguments.get("sql", "")), "status": "blocked",
                                  "detail": out, "ms": 0, "rows": None})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
    else:
        text = "I couldn't finish this analysis within the step limit. Try a more specific question."

    warning = None
    invented = checks.invented_ids(text, run.seen + [question])
    if invented:
        shown = ", ".join(invented[:5]) + (" …" if len(invented) > 5 else "")
        warning = (f"{len(invented)} identifier(s) in this answer ({shown}) do not appear in any query result "
                   "and may have been invented by the model. Trust the table, not the text.")

    return Answer(text=text, elapsed=round(time.perf_counter() - started, 2), model=llm.name,
                  steps=run.steps, run=run, chart=checks.chart_from_result(run.cols or [], run.rows or []),
                  warning=warning)
