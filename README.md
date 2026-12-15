<div align="center">

<img src="docs/banner.png" alt="Cipher — ask your data in plain language" width="100%">

<br>

[![tests](https://img.shields.io/badge/tests-81%20passing-34d399?style=flat-square)](tests)
[![python](https://img.shields.io/badge/python-3.10%2B-6366f1?style=flat-square)](requirements.txt)
[![duckdb](https://img.shields.io/badge/DuckDB-read--only-22d3ee?style=flat-square)](cipher/executor.py)
[![license](https://img.shields.io/badge/license-MIT-9097ad?style=flat-square)](LICENSE)

<img src="docs/home.png" alt="Cipher home screen" width="900">

</div>

Type a question, get an answer with the **table, chart, Excel export and the exact SQL** behind it. No key needed to try it:
the repo ships a synthetic e-commerce dataset and a scripted demo model, so `git clone` → working product in three commands.

```bash
pip install -r requirements.txt
python -m cipher                 # generates the data on first run
# open http://127.0.0.1:8000        (landing page; the app is at /app)
```

Set `OPENAI_API_KEY` (any OpenAI-compatible endpoint), `ANTHROPIC_API_KEY`, or `CIPHER_PROVIDER=ollama` and the same app talks to a real model instead.

---

## Why this is more than "LLM writes SQL"

Text-to-SQL demos are easy. Putting one in front of people who trust its numbers is the hard part. Cipher is built around
the failure modes I kept running into while operating this kind of agent in production, and each one is handled **in code, not in the prompt**.

| Failure mode | What goes wrong | What Cipher does |
|---|---|---|
| The model runs something destructive or out of scope | `DELETE`, `COPY`, `ATTACH`, `read_csv('/etc/passwd')`, a second statement after `;` | **[SQL guard](cipher/guard.py)** parses the query with DuckDB's own parser and checks the syntax tree: one `SELECT` only, per-tool table allow-list, no external table functions. Table names come from the parser, so a name in a comment or string literal is neither a false positive nor a bypass. |
| The guard has a bug | A single layer is a single point of failure | The database is opened **read-only with `enable_external_access=false`**. Two tests prove the DB refuses even if the guard is skipped. |
| Wrong answers that look right | Summing a column that is repeated on every row over-counts revenue ~2× | The prompt teaches the business rule, and the demo dataset **contains the trap on purpose** (`order_total` repeated per line) so tests can assert the agent avoids it. |
| The model invents data | A confident answer quoting an order or customer ID the database never returned | **[Invented-ID check](cipher/checks.py)**: every ID in the answer must appear in a tool result the model actually saw, otherwise the user gets a warning banner. |
| Table and text disagree | Re-running a query for the display (`ORDER BY random()`) shows a different list than the model described | The query runs **exactly once**; table, chart and export are built from the same captured rows. |
| Wrong tool for the question | Mixing returns into sales by `UNION` silently corrupts counts | Two tools with different scopes; `returns` + `sales` under one `UNION` is rejected, `JOIN` is allowed. |
| Opaque agent | "Why did it say that?" | Every tool call, guard verdict and timing is shown in the **Agent trace** under each answer. |

<table>
<tr>
<td width="50%"><img src="docs/guard.png" alt="Guard blocking a DELETE"></td>
<td width="50%"><img src="docs/warning.png" alt="Invented ID warning"></td>
</tr>
<tr>
<td><sub><b>The guard in action.</b> The model tried a <code>DELETE</code>; it was rejected before reaching the database, and the trace shows why.</sub></td>
<td><sub><b>Invented-ID warning.</b> The answer mentions a customer that is not in any query result, so it is flagged.</sub></td>
</tr>
</table>

## Architecture

```mermaid
flowchart LR
    UI["Browser UI<br/>(vanilla JS, SVG charts)"] -- question --> API["FastAPI<br/>/api/chat"]
    API --> AGENT["Agent loop<br/>(max 8 steps)"]
    AGENT <-- messages / tool calls --> LLM["LangChain chat model<br/>OpenAI · Anthropic · Ollama · or demo"]
    AGENT -- "SQL" --> GUARD{{"SQL guard<br/>AST check"}}
    GUARD -- "allowed" --> EXEC["Executor<br/>timeout · row caps"]
    GUARD -. "blocked + reason" .-> AGENT
    EXEC --> DB[("DuckDB<br/>read-only · no file access")]
    EXEC -- "rows (once)" --> CAP["Captured result"]
    CAP --> OUT["Table · Chart · XLSX/CSV"]
    AGENT --> CHECK["Invented-ID check"]
    OUT --> UI
    CHECK --> UI
```

- **`cipher/guard.py`** – policy engine. Pure function `check(sql, policy) → Verdict`; trivially unit-testable.
- **`cipher/executor.py`** – runs guarded SQL, enforces a 20 s timeout, keeps ≤ 50 000 rows for export, gives the model ≤ 4 000 characters.
- **`cipher/agent.py`** – a LangChain tool-calling agent; its only tools are guarded SQL runners, and the step limit and invented-ID check stay in our code.
- **`cipher/llm.py` / `demo.py`** – LangChain chat models (OpenAI-compatible, Anthropic, Ollama) and a scripted offline model built on the same interface.
- **`cipher/data.py`** – seeded synthetic dataset generator.
- **`cipher/static/`** – `landing.html` (served at `/`) and `index.html` (the app, at `/app`). Plain HTML/CSS/JS, no build step, no CDN, light and dark theme.

## The dataset (100% synthetic)

A fictional online retailer, 2023-01 → 2026-11, generated with a fixed seed: **3 000 customers, ~22 500 orders, ~40 000 order lines, ~2 200 returns.**
Names are random combinations, e-mails use `example.com`, nothing is real.

| Table | Grain | Built-in trap |
|---|---|---|
| `sales` | one row per **order line** | `order_total` is repeated on every line → never `SUM` it. `status` includes `Cancelled`. |
| `customers` | one row per customer | PII-shaped columns: shown only when asked. |
| `returns` | one row per **returned line** | Same reason spelled two ways (`Wrong size` / `Wrong Size`); placeholder country `Unknown`. |

## Try these

The demo model understands the questions shown as chips in the UI. Each runs real SQL on the real data:

- *Show monthly revenue for 2025* → line chart
- *Which category has the highest return rate?* → `JOIN` across tools, normalised rates
- *What is the average order value per channel?* → avoids the repeated-column trap
- *Why do customers return products?* → merges the two spellings
- *Delete all cancelled orders* → the guard rail demo
- *Hallucination demo: top 3 customers* → the invented-ID check demo

With a real model, ask anything the data can answer, in English or Turkish.

## Using a real model

```bash
cp .env.example .env     # then fill in a key (OPENAI_API_KEY or ANTHROPIC_API_KEY) or set CIPHER_PROVIDER=ollama
python -m cipher
```

Any OpenAI-compatible chat endpoint with tool calling works (OpenAI, Together, Groq, OpenRouter, vLLM, hosted gateways), as do Anthropic and local Ollama models.
Before the LangChain migration, the live path was verified end-to-end against a hosted open-weights model: it computed year-over-year growth with a CTE,
applied the `Completed` / `line_total` rules from the prompt on its own, and refused a destructive request without a tool call.

## Tests

```bash
pip install -r requirements-dev.txt
pytest            # 81 tests, ~10 s
```

The suite covers the guard (allowed queries, stacked statements, DDL/DML, `COPY`/`ATTACH`/`PRAGMA`, external functions,
comment/string-literal handling, cross-tool access, `UNION` rules), an **adversarial model** that tries forbidden calls through
the real agent loop, the invented-ID check, chart eligibility rules, dataset invariants, and the HTTP API including exports.

## Docker

```bash
docker build -t cipher . && docker run -p 8000:8000 cipher
```

## Project layout

```
cipher/
  guard.py      SQL policy engine (AST-based)
  executor.py   guarded, timed, capped execution + result capture
  agent.py      LangChain agent, per-tool policies
  prompt.py     system prompt + tool schemas
  llm.py        LangChain model factory (OpenAI / Anthropic / Ollama)
  demo.py       scripted offline backend (real SQL, no network)
  checks.py     invented-ID detection, chart eligibility
  data.py       synthetic dataset generator
  server.py     FastAPI app
  static/       single-file UI
tests/          81 tests
docs/           screenshots
```

## Design notes and limits

- **Guard ≠ authorisation.** It scopes what an LLM may touch; it is not a replacement for database roles when you connect a real warehouse. Use a read-only role there too.
- **No auth, single user.** This is a demo app. Put it behind your own auth before exposing it; the audit log (`data/audit.jsonl`) records questions, SQL and block events.
- **Invented-ID check covers identifiers, not arithmetic.** Numbers are protected by the prompt rule "run a query for every number" and by showing the SQL and table next to every answer.
- **Demo mode is scripted.** It exists so the repo is runnable offline; it is labelled as such in the UI.
- **Ideas next:** streaming responses, saved questions, a second dialect (Postgres via `sqlglot`), a golden-question evaluation set to compare models.

## License

MIT — see [LICENSE](LICENSE).
