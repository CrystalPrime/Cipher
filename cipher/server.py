"""FastAPI app: chat endpoint, exports, schema/stat endpoints and the single-page UI."""

from __future__ import annotations

import io
import json
import os
import time
import uuid
from collections import OrderedDict
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from threading import Lock

import duckdb
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import agent, data, demo
from .llm import LLM, OpenAICompatibleLLM

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("CIPHER_DB", ROOT / "data" / "cipher.duckdb"))
AUDIT_PATH = Path(os.environ.get("CIPHER_AUDIT", ROOT / "data" / "audit.jsonl"))
STATIC = Path(__file__).parent / "static"
RESULT_CACHE_SIZE = 100


class Turn(BaseModel):
    role: str = "assistant"
    text: str = ""


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = []


def make_llm() -> LLM:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return demo.ScriptedLLM()
    return OpenAICompatibleLLM(os.environ.get("CIPHER_MODEL", "gpt-4o-mini"), key,
                               os.environ.get("OPENAI_BASE_URL") or None)


def open_db(path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    """Read-only + no file/network access from SQL: defence in depth behind the guard."""
    if not path.exists():
        print(f"Database not found, generating synthetic data at {path} ...")
        data.build_database(path)
    return duckdb.connect(str(path), read_only=True, config={"enable_external_access": False})


def create_app(llm: LLM | None = None, con: duckdb.DuckDBPyConnection | None = None) -> FastAPI:
    app = FastAPI(title="Cipher", version="1.0.0", docs_url="/api/docs", redoc_url=None)
    state = {"llm": llm or make_llm(), "con": con or open_db()}
    results: OrderedDict[str, dict] = OrderedDict()
    lock = Lock()

    def audit(event: str, **fields) -> None:
        try:
            AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
            with AUDIT_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **fields},
                                   ensure_ascii=False) + "\n")
        except OSError:
            pass                                              # logging must never break a request

    def jsonable(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, Decimal):
            return float(v)
        if isinstance(v, (date, datetime)):
            return v.isoformat()[:10] if isinstance(v, date) and not isinstance(v, datetime) else v.isoformat()
        return str(v)

    def q(sql: str, params=None):
        """One cursor per call: DuckDB connections refuse concurrent use, cursors don't."""
        cur = state["con"].cursor()
        try:
            return cur.execute(sql, params or []).fetchall()
        finally:
            cur.close()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model": state["llm"].name, "demo": state["llm"].is_demo}

    @app.get("/api/examples")
    def examples():
        return {"examples": demo.EXAMPLES if state["llm"].is_demo else demo.EXAMPLES[:7]}

    @app.get("/api/schema")
    def schema():
        out = []
        for (t,) in q("SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY 1"):
            cols = q("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ? "
                     "ORDER BY ordinal_position", [t])
            n = q(f'SELECT COUNT(*) FROM "{t}"')[0][0]
            out.append({"table": t, "rows": n, "columns": [{"name": c, "type": ty} for c, ty in cols]})
        return {"tables": out}

    @app.get("/api/stats")
    def stats():
        orders, revenue, customers, first, last = q(
            "SELECT COUNT(DISTINCT order_id), SUM(line_total), COUNT(DISTINCT customer_id), MIN(order_date), "
            "MAX(order_date) FROM sales WHERE status = 'Completed'")[0]
        returns = q("SELECT COUNT(*) FROM returns")[0][0]
        return {"orders": orders, "revenue": float(revenue), "customers": customers, "returns": returns,
                "from": str(first)[:10], "to": str(last)[:10]}

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        try:
            ans = agent.ask(req.message, [t.model_dump() for t in req.history], state["llm"], state["con"])
        except Exception as exc:                                                 # noqa: BLE001
            audit("error", question=req.message, error=f"{type(exc).__name__}: {exc}")
            return JSONResponse(status_code=502, content={
                "error": f"The model call failed ({type(exc).__name__}). Check the API key / endpoint and retry."})

        run, table, result_id = ans.run, None, None
        if run.rows and not (len(run.rows) == 1 and len(run.cols) == 1):
            result_id = uuid.uuid4().hex
            with lock:
                results[result_id] = {"sql": run.sql, "cols": run.cols, "rows": run.rows, "truncated": run.truncated}
                while len(results) > RESULT_CACHE_SIZE:
                    results.popitem(last=False)
            table = {"result_id": result_id, "columns": run.cols, "total": len(run.rows),
                     "truncated": run.truncated,
                     "rows": [[jsonable(v) for v in r] for r in run.rows[:agent.TABLE_PREVIEW_ROWS]]}

        audit("question", question=req.message, sql=run.sql, rows=len(run.rows or []),
              blocked=sum(s["status"] == "blocked" for s in ans.steps), warning=bool(ans.warning),
              ms=round(ans.elapsed * 1000))
        # Keep the SQL in the conversation memory so a follow-up can refine it instead of guessing.
        memory = ans.text + (f"\n\n[SQL used: {run.sql}]" if run.sql else "")
        return {"answer": ans.text, "elapsed": ans.elapsed, "model": ans.model, "steps": ans.steps,
                "chart": ans.chart, "table": table, "warning": ans.warning, "memory": memory}

    @app.get("/api/export/{result_id}")
    def export(result_id: str, format: str = "xlsx"):
        with lock:
            res = results.get(result_id)
        if not res:
            raise HTTPException(404, "Result expired. Ask the question again.")
        df = pd.DataFrame(res["rows"], columns=res["cols"])
        stamp = time.strftime("%Y%m%d-%H%M")
        if format == "csv" or len(df) > 1_048_575:
            return Response(df.to_csv(index=False), media_type="text/csv",
                            headers={"Content-Disposition": f'attachment; filename="cipher-{stamp}.csv"'})
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            df.to_excel(xw, index=False, sheet_name="Result")
            pd.DataFrame({"query": [res["sql"]]}).to_excel(xw, index=False, sheet_name="SQL")
        audit("export", format="xlsx", rows=len(df))
        return Response(buf.getvalue(),
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="cipher-{stamp}.xlsx"'})

    return app


def __getattr__(name):            # `uvicorn cipher.server:app` builds the app lazily
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
