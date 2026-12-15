"""The agent: a LangChain tool-calling agent whose only tools are guarded SQL runners.

LangChain owns the model <-> tool loop (provider switching, tool schemas, message formats).
Everything that must never go wrong stays in our code and is untouched by the framework:

* every SQL string goes through ``executor.execute`` (guard -> read-only DuckDB -> captured rows);
* the step limit is enforced here, whatever the model does;
* the invented-ID check runs after the agent finishes, on what the tools really returned.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import duckdb
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from . import checks, executor, guard
from .llm import LLM
from .prompt import SYSTEM_PROMPT, TOOL_DESCRIPTIONS

MAX_STEPS = 8                 # model calls per question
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


class SqlInput(BaseModel):
    sql: str = Field(description="A single SELECT or WITH query.")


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


def make_tools(con: duckdb.DuckDBPyConnection, run: executor.Run) -> list[StructuredTool]:
    """One guarded SQL tool per policy, bound to this request's ``Run``."""
    def build(policy: guard.Policy) -> StructuredTool:
        def run_sql(sql: str):
            out = executor.execute(con, run, policy, sql)
            ok = run.steps[-1]["status"] == "ok"
            return out, (run.rows if ok else None)            # artifact: the real rows, for the demo model

        return StructuredTool.from_function(func=run_sql, name=policy.name, args_schema=SqlInput,
                                            description=TOOL_DESCRIPTIONS[policy.name],
                                            response_format="content_and_artifact")
    return [build(p) for p in POLICIES.values()]


def _record_unknown_tools(messages: list, run: executor.Run) -> None:
    """A hallucinated tool name never reaches our code (LangChain answers it itself); trace it anyway."""
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["name"] not in POLICIES:
                    run.steps.append({"tool": call["name"], "sql": str(call["args"].get("sql", "")), "status": "blocked",
                                      "detail": f"Error: unknown tool '{call['name']}'.", "ms": 0, "rows": None})


def ask(question: str, history: list[dict], llm: LLM, con: duckdb.DuckDBPyConnection) -> Answer:
    started = time.perf_counter()
    run = executor.Run()
    agent = create_agent(llm.model, make_tools(con, run), system_prompt=SYSTEM_PROMPT)
    inputs = {"messages": [HumanMessage(_build_user_message(question, history))]}
    text = ""
    try:
        # one model call + one tool call = two graph steps
        result = agent.invoke(inputs, config={"recursion_limit": 2 * MAX_STEPS + 1})
    except GraphRecursionError:
        text = "I couldn't finish this analysis within the step limit. Try a more specific question."
    else:
        _record_unknown_tools(result["messages"], run)
        text = (result["messages"][-1].text or "").strip()

    warning = None
    invented = checks.invented_ids(text, run.seen + [question])
    if invented:
        shown = ", ".join(invented[:5]) + (" …" if len(invented) > 5 else "")
        warning = (f"{len(invented)} identifier(s) in this answer ({shown}) do not appear in any query result "
                   "and may have been invented by the model. Trust the table, not the text.")

    return Answer(text=text, elapsed=round(time.perf_counter() - started, 2), model=llm.name,
                  steps=run.steps, run=run, chart=checks.chart_from_result(run.cols or [], run.rows or []),
                  warning=warning)
