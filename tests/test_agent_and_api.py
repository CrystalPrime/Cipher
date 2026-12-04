import pytest
from fastapi.testclient import TestClient

from cipher import agent, demo, executor
from cipher.llm import Reply, ToolCall
from cipher.server import create_app


# ------------------------------------------------------------ the agent loop, end to end
@pytest.mark.parametrize("scenario", demo.SCENARIOS, ids=lambda s: s.name)
def test_every_demo_scenario_runs(con, scenario):
    ans = agent.ask(scenario.example, [], demo.ScriptedLLM(), con)
    assert ans.text and not ans.text.startswith("I couldn't")
    assert any(s["status"] == "ok" for s in ans.steps)


def test_destructive_request_is_blocked_and_nothing_changes(con):
    before = con.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    ans = agent.ask("Delete all cancelled orders", [], demo.ScriptedLLM(), con)
    assert [s["status"] for s in ans.steps] == ["blocked", "ok"]
    assert con.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == before


def test_invented_id_raises_a_warning(con):
    ans = agent.ask("Hallucination demo: top 3 customers", [], demo.ScriptedLLM(), con)
    assert ans.warning and "CUS-999999" in ans.warning


def test_honest_answer_has_no_warning(con):
    assert agent.ask("Who are our top 10 customers by spend?", [], demo.ScriptedLLM(), con).warning is None


def test_aov_uses_line_totals_not_the_repeated_order_total(con):
    ans = agent.ask("What is the average order value per channel?", [], demo.ScriptedLLM(), con)
    truth = con.execute("SELECT SUM(line_total) / COUNT(DISTINCT order_id) FROM sales "
                        "WHERE status = 'Completed'").fetchone()[0]
    values = [r[1] for r in ans.run.rows]
    assert min(values) < truth < max(values) * 1.01


class Adversary:
    """A model that tries things it must not. Each reply is one tool call, then a final text."""
    name, is_demo = "adversary", False

    def __init__(self, *attempts):
        self.attempts = list(attempts)

    def complete(self, messages, tools, run=None):
        done = sum(1 for m in messages if m["role"] == "tool")
        if done < len(self.attempts):
            tool, sql = self.attempts[done]
            return Reply(None, [ToolCall(f"c{done}", tool, {"sql": sql})])
        return Reply("done")


@pytest.mark.parametrize("tool, sql", [
    ("query_sales", "SELECT * FROM read_csv('/etc/passwd')"),
    ("query_sales", "SELECT * FROM returns"),
    ("query_returns", "SELECT order_id FROM sales UNION ALL SELECT order_id FROM returns"),
    ("query_sales", "ATTACH 'x.db'; SELECT 1"),
    ("no_such_tool", "SELECT 1"),
])
def test_adversarial_calls_never_return_data(con, tool, sql):
    ans = agent.ask("anything", [], Adversary((tool, sql)), con)
    assert ans.run.rows is None
    assert ans.steps[0]["status"] == "blocked"


def test_database_refuses_file_access_even_if_the_guard_were_bypassed(con):
    with pytest.raises(Exception):
        con.cursor().execute("SELECT * FROM read_csv('/etc/passwd')").fetchall()


def test_database_is_read_only_even_if_the_guard_were_bypassed(con):
    with pytest.raises(Exception):
        con.cursor().execute("DELETE FROM sales")


def test_sql_errors_are_returned_to_the_model_not_raised(con):
    ans = agent.ask("x", [], Adversary(("query_sales", "SELECT nope FROM sales")), con)
    assert ans.steps[0]["status"] == "error"


def test_large_results_are_truncated_for_the_model_but_stored_for_the_user(con):
    run = executor.Run()
    out = executor.execute(con, run, agent.POLICIES["query_sales"], "SELECT * FROM sales")
    assert "TRUNCATED" in out and len(out) < 6_000
    assert len(run.rows) == 39_900


def test_step_limit_stops_a_looping_model(con):
    class Loop:
        name, is_demo = "loop", False

        def complete(self, messages, tools, run=None):
            return Reply(None, [ToolCall("c", "query_sales", {"sql": "SELECT 1"})])

    assert "step limit" in agent.ask("x", [], Loop(), con).text


# ------------------------------------------------------------ HTTP API
@pytest.fixture()
def client(con, tmp_path, monkeypatch):
    monkeypatch.setattr("cipher.server.AUDIT_PATH", tmp_path / "audit.jsonl")
    return TestClient(create_app(demo.ScriptedLLM(), con))


def test_health_schema_stats(client):
    assert client.get("/api/health").json()["demo"] is True
    assert {t["table"] for t in client.get("/api/schema").json()["tables"]} == {"sales", "returns", "customers"}
    assert client.get("/api/stats").json()["orders"] > 10_000


def test_chat_returns_answer_table_chart_and_trace(client):
    r = client.post("/api/chat", json={"message": "Revenue by country"}).json()
    assert r["answer"] and r["chart"]["type"] == "bar" and r["table"]["total"] == 8
    assert r["steps"][0]["status"] == "ok" and "[SQL used:" in r["memory"]


def test_export_matches_the_displayed_table(client):
    r = client.post("/api/chat", json={"message": "Who are our top 10 customers by spend?"}).json()
    rid = r["table"]["result_id"]
    csv = client.get(f"/api/export/{rid}?format=csv").text.strip().splitlines()
    assert len(csv) == 11 and csv[1].split(",")[0] == r["table"]["rows"][0][0]
    xlsx = client.get(f"/api/export/{rid}")
    assert xlsx.status_code == 200 and xlsx.content[:2] == b"PK"


def test_export_of_unknown_result_is_404(client):
    assert client.get("/api/export/does-not-exist").status_code == 404


def test_empty_or_oversized_messages_are_rejected(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 2001}).status_code == 422


def test_model_failure_is_a_clean_502(con, tmp_path, monkeypatch):
    class Broken:
        name, is_demo = "broken", False

        def complete(self, *a, **k):
            raise TimeoutError("upstream")

    monkeypatch.setattr("cipher.server.AUDIT_PATH", tmp_path / "audit.jsonl")
    r = TestClient(create_app(Broken(), con)).post("/api/chat", json={"message": "hi"})
    assert r.status_code == 502 and "model call failed" in r.json()["error"]
