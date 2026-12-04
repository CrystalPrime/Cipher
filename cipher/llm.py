"""Model backends behind one tiny interface.

* ``OpenAICompatibleLLM`` — any OpenAI-compatible chat endpoint with tool calling
  (OpenAI, Together, Groq, OpenRouter, vLLM, Ollama ...). Used when a key is configured.
* ``ScriptedLLM`` (demo.py) — a deterministic stand-in so the project runs with no key and
  no network. It writes *real* SQL for a handful of questions; guard, executor, table,
  chart and export are the real code paths either way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLM(Protocol):
    name: str
    is_demo: bool

    def complete(self, messages: list[dict], tools: list[dict], run=None) -> Reply: ...


class OpenAICompatibleLLM:
    is_demo = False

    def __init__(self, model: str, api_key: str, base_url: str | None = None):
        from openai import OpenAI          # imported lazily so demo mode needs no key or network

        self.name = model
        self._client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=90, max_retries=2)
        self._model = model

    def complete(self, messages: list[dict], tools: list[dict], run=None) -> Reply:
        msg = self._client.chat.completions.create(
            model=self._model, messages=messages, tools=tools, temperature=0, max_tokens=2048,
        ).choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        return Reply(msg.content, calls)
