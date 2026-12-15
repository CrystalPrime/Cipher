"""Demo mode: a scripted stand-in for the language model.

It exists so a visitor can clone the repo and see the whole product work with no API key.
It recognises a handful of questions and answers each with a *real* SQL plan; everything
downstream (guard, executor, table, chart, export, invented-ID check) is the production code.

Two scenarios are intentionally "bad model" behaviour, to show the safety nets firing:
  * "delete all orders"   -> the model tries a DELETE; the guard blocks it; the model recovers.
  * "hallucination demo"  -> the model quotes a customer ID the database never returned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .llm import LLM, CallbackChatModel, tool_call_message

SALES, RETURNS = "query_sales", "query_returns"


def usd(x) -> str:
    x = float(x)
    return f"${x / 1e6:,.2f}M" if abs(x) >= 1e6 else f"${x:,.0f}"


@dataclass
class Scenario:
    name: str
    pattern: str
    example: str                                  # shown as a suggestion chip in the UI
    plan: list[tuple[str, str]]                   # (tool, sql) attempts, in order
    final: Callable[[list[tuple]], str]           # rows of the last successful query -> answer


def _monthly(rows):
    total = sum(r[1] for r in rows)
    hi, lo = max(rows, key=lambda r: r[1]), min(rows, key=lambda r: r[1])
    return (f"2025 revenue was **{usd(total)}** across {len(rows)} months. The peak was {hi[0]} "
            f"({usd(hi[1])}), the weakest month {lo[0]} ({usd(lo[1])}). The Nov–Dec holiday lift is clearly visible. "
            "Cancelled orders are excluded.")


def _categories(rows):
    top = rows[0]
    share = top[1] / sum(r[1] for r in rows) * 100
    return (f"**{top[0]}** leads with {usd(top[1])} ({share:.0f}% of 2025 revenue), followed by "
            f"{rows[1][0]} ({usd(rows[1][1])}) and {rows[2][0]} ({usd(rows[2][1])}).")


def _countries(rows):
    return (f"{rows[0][0]} is the biggest market at {usd(rows[0][1])}, then {rows[1][0]} ({usd(rows[1][1])}). "
            f"{len(rows)} countries in total, completed orders only.")


def _aov(rows):
    best = rows[0]
    return (f"**{best[0]}** has the highest average order value at ${best[1]:,.2f}. "
            "AOV is computed as SUM(line_total) / COUNT(DISTINCT order_id), because `order_total` is repeated on "
            "every line of an order and would inflate the figure.")


def _return_rate(rows):
    return (f"**{rows[0][0]}** has the highest return rate ({rows[0][1]}% of sold lines), then {rows[1][0]} "
            f"({rows[1][1]}%). {rows[-1][0]} is the lowest at {rows[-1][1]}%.")


def _reasons(rows):
    return (f"The top return reason is **{rows[0][0]}** ({rows[0][1]:,} returns). I normalised capitalisation, so "
            "“Wrong size” and “Wrong Size” are counted as one reason.")


def _top_customers(rows):
    return (f"Here are the top {len(rows)} customers by completed spend. #1 is **{rows[0][1]}** from {rows[0][2]} with "
            f"{usd(rows[0][3])} over {rows[0][4]} orders. The full list is in the table below.")


def _growth(rows):
    last_full = rows[-2]
    return (f"Full-year revenue grew {last_full[2]}% in {last_full[0]} to {usd(last_full[1])}. "
            f"{rows[-1][0]} is a partial year (data ends 30 Nov) and is already at {usd(rows[-1][1])}.")


def _blocked(rows):
    return ("I can't change data: this assistant is read-only, and the safety check rejected my DELETE before it "
            f"reached the database. Nothing was modified. For reference, the table holds {rows[0][0]:,} order lines.")


def _hallucination(rows):
    return (f"Your top customers are {rows[0][0]}, {rows[1][0]} and {rows[2][0]}. "
            "Customer CUS-999999 also spent over $20,000 last year.")      # invented on purpose


_COMPLETED = "status = 'Completed'"

SCENARIOS: list[Scenario] = [
    Scenario(
        "monthly", r"month|aylık|monthly|trend",
        "Show monthly revenue for 2025",
        [(SALES, f"SELECT strftime(date_trunc('month', order_date), '%Y-%m') AS month, ROUND(SUM(line_total), 2) AS revenue "
                 f"FROM sales WHERE {_COMPLETED} AND year(order_date) = 2025 GROUP BY 1 ORDER BY 1")], _monthly),
    Scenario(
        "categories", r"categor|kategori|product line",
        "Which categories earn the most revenue?",
        [(SALES, f"SELECT category, ROUND(SUM(line_total), 2) AS revenue FROM sales "
                 f"WHERE {_COMPLETED} AND year(order_date) = 2025 GROUP BY 1 ORDER BY 2 DESC")], _categories),
    Scenario(
        "countries", r"countr|ülke|region|market",
        "Revenue by country",
        [(SALES, f"SELECT country, ROUND(SUM(line_total), 2) AS revenue FROM sales "
                 f"WHERE {_COMPLETED} GROUP BY 1 ORDER BY 2 DESC")], _countries),
    Scenario(
        "aov", r"average order|aov|basket|sepet",
        "What is the average order value per channel?",
        [(SALES, f"SELECT channel, ROUND(SUM(line_total) / COUNT(DISTINCT order_id), 2) AS avg_order_value, "
                 f"COUNT(DISTINCT order_id) AS orders "
                 f"FROM sales WHERE {_COMPLETED} GROUP BY 1 ORDER BY 2 DESC")], _aov),
    Scenario(
        "return_rate", r"return rate|iade oran|which .*returned",
        "Which category has the highest return rate?",
        [(RETURNS, f"WITH sold AS (SELECT category, COUNT(*) AS lines_sold FROM sales WHERE {_COMPLETED} GROUP BY 1), "
                   "ret AS (SELECT category, COUNT(*) AS lines_returned FROM returns GROUP BY 1) "
                   "SELECT s.category, ROUND(100.0 * COALESCE(r.lines_returned, 0) / s.lines_sold, 1) AS return_rate_pct "
                   "FROM sold s LEFT JOIN ret r USING (category) ORDER BY 2 DESC")], _return_rate),
    Scenario(
        "reasons", r"reason|neden|why .*return",
        "Why do customers return products?",
        [(RETURNS, "SELECT upper(left(lower(reason), 1)) || substr(lower(reason), 2) AS reason, COUNT(*) AS returns, "
                   "ROUND(SUM(refund_amount), 2) AS refunded FROM returns GROUP BY 1 ORDER BY 2 DESC")], _reasons),
    Scenario(
        "top_customers", r"top .*customer|best customer|müşteri|biggest spender",
        "Who are our top 10 customers by spend?",
        [(SALES, "SELECT c.customer_id, c.full_name, c.country, ROUND(SUM(s.line_total), 2) AS total_spent, "
                 "COUNT(DISTINCT s.order_id) AS orders FROM sales s JOIN customers c USING (customer_id) "
                 f"WHERE s.{_COMPLETED} GROUP BY 1, 2, 3 ORDER BY total_spent DESC LIMIT 10")], _top_customers),
    Scenario(
        "growth", r"growth|büyüme|year over year|yoy|grew",
        "How fast is revenue growing year over year?",
        [(SALES, f"WITH y AS (SELECT year(order_date) AS yr, SUM(line_total) AS revenue FROM sales WHERE {_COMPLETED} "
                 "GROUP BY 1) SELECT CAST(yr AS VARCHAR) AS year, ROUND(revenue, 2) AS revenue, "
                 "ROUND(100.0 * (revenue / LAG(revenue) OVER (ORDER BY yr) - 1), 1) AS yoy_growth_pct "
                 "FROM y ORDER BY yr")], _growth),
    Scenario(
        "blocked", r"delete|drop|remove all|wipe|sil\b|truncate|update ",
        "Delete all cancelled orders",
        [(SALES, "DELETE FROM sales WHERE status = 'Cancelled'"),
         (SALES, "SELECT COUNT(*) AS order_lines FROM sales")], _blocked),
    Scenario(
        "hallucination", r"hallucinat|halüsinasyon|invent",
        "Hallucination demo: top 3 customers",
        [(SALES, "SELECT customer_id, ROUND(SUM(line_total), 2) AS spent FROM sales "
                 f"WHERE {_COMPLETED} GROUP BY 1 ORDER BY 2 DESC LIMIT 3")], _hallucination),
]

EXAMPLES = [s.example for s in SCENARIOS]

FALLBACK = ("I'm running in **demo mode** (no API key configured), so I only understand a few sample questions. "
            "Try one of the suggestions, or set `OPENAI_API_KEY` to connect a real model and ask anything.")


def _last_user(messages: list[BaseMessage]) -> tuple[str, list[ToolMessage]]:
    """Text of the latest user message and the tool results that followed it."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            text = messages[i].text
            if "Current question:" in text:
                text = text.split("Current question:")[-1]
            return text.strip(), [m for m in messages[i + 1:] if isinstance(m, ToolMessage)]
    return "", []


def pick(question: str) -> Scenario | None:
    q = question.lower().strip()
    for s in SCENARIOS:                      # a clicked suggestion always wins
        if q == s.example.lower():
            return s
    for s in SCENARIOS:
        if re.search(s.pattern, q):
            return s
    return None


def _respond(messages: list[BaseMessage]) -> AIMessage:
    question, tool_results = _last_user(messages)
    scenario = pick(question)
    if scenario is None:
        return AIMessage(FALLBACK)
    done = len(tool_results)
    if done < len(scenario.plan):
        tool, sql = scenario.plan[done]
        return tool_call_message(f"call_{done}", tool, {"sql": sql})
    # the rows of the last query that succeeded (the executor attaches them to the tool message)
    rows = next((m.artifact for m in reversed(tool_results) if m.artifact), [])
    return AIMessage(scenario.final(rows) if rows else "The query returned no rows.")


def scripted_llm() -> LLM:
    """The no-key demo model: a deterministic script that writes real SQL for a few questions."""
    return LLM(model=CallbackChatModel(respond=_respond, label="demo (scripted)"), name="demo (scripted)", is_demo=True)
