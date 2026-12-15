import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cipher import agent
from cipher.llm import build_llm


def test_no_keys_means_demo_mode():
    llm = build_llm({})
    assert llm.is_demo and llm.name == "demo (scripted)"


@pytest.mark.parametrize("env, cls, name", [
    ({"OPENAI_API_KEY": "sk-test"}, "ChatOpenAI", "gpt-4o-mini"),
    ({"OPENAI_API_KEY": "sk-test", "CIPHER_MODEL": "my-model", "OPENAI_BASE_URL": "http://x/v1"}, "ChatOpenAI", "my-model"),
    ({"ANTHROPIC_API_KEY": "sk-ant-test"}, "ChatAnthropic", "claude-sonnet-4-5"),
    ({"CIPHER_PROVIDER": "ollama", "CIPHER_MODEL": "qwen3"}, "ChatOllama", "qwen3"),
])
def test_provider_selection(env, cls, name):
    llm = build_llm(env)
    assert type(llm.model).__name__ == cls and llm.name == name and not llm.is_demo


def test_explicit_provider_wins_over_keys():
    assert build_llm({"CIPHER_PROVIDER": "demo", "OPENAI_API_KEY": "sk-test"}).is_demo


def test_unknown_provider_is_an_error():
    with pytest.raises(ValueError):
        build_llm({"CIPHER_PROVIDER": "nope"})


def test_real_openai_client_path_end_to_end(con):
    """ChatOpenAI against a tiny fake OpenAI-compatible server: tool call, guarded SQL, final answer."""
    sql = "SELECT COUNT(*) AS n FROM sales"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if any(m["role"] == "tool" for m in body["messages"]):
                msg = {"role": "assistant", "content": "There are many order lines."}
                finish = "stop"
            else:
                msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "query_sales", "arguments": json.dumps({"sql": sql})}}]}
                finish = "tool_calls"
            out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                              "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = build_llm({"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1"})
        ans = agent.ask("how many order lines?", [], llm, con)
    finally:
        server.shutdown()
    assert ans.text == "There are many order lines."
    assert ans.steps[0]["status"] == "ok" and ans.run.sql == sql
