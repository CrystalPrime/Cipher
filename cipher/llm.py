"""Model backends, all behind LangChain's ``BaseChatModel``.

* ``ChatOpenAI``    — any OpenAI-compatible chat endpoint with tool calling
                      (OpenAI, Together, Groq, OpenRouter, vLLM, hosted gateways ...).
* ``ChatAnthropic`` — Claude models.
* ``ChatOllama``    — local models served by Ollama.
* ``CallbackChatModel`` — a deterministic stand-in driven by a plain function. The demo model
  (demo.py) and the tests are built on it, so the project runs with no key and no network.

The guard, executor, table, chart and export are the real code paths whichever model is used.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

MAX_OUTPUT_TOKENS = 2048
REQUEST_TIMEOUT_S = 90


@dataclass
class LLM:
    """A chat model plus what the UI needs to know about it."""

    model: BaseChatModel
    name: str
    is_demo: bool = False


class CallbackChatModel(BaseChatModel):
    """A chat model whose replies come from ``respond(messages) -> AIMessage``.

    ``bind_tools`` is a no-op: the scripted model already knows which tools it wants to call.
    """

    respond: Callable[[list[BaseMessage]], AIMessage]
    label: str = "scripted"

    @property
    def _llm_type(self) -> str:
        return "cipher-callback"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.respond(list(messages)))])

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call_message(call_id: str, name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args, "type": "tool_call"}])


def build_llm(env: Mapping[str, str] | None = None) -> LLM:
    """Pick a backend from the environment; fall back to the scripted demo model.

    ``CIPHER_PROVIDER`` = ``openai`` | ``anthropic`` | ``ollama`` | ``demo``. When unset, a key decides:
    ``OPENAI_API_KEY`` first, then ``ANTHROPIC_API_KEY``, otherwise demo mode.
    """
    env = os.environ if env is None else env
    get = lambda k: (env.get(k) or "").strip()                    # noqa: E731
    provider = get("CIPHER_PROVIDER").lower()
    if not provider:
        provider = "openai" if get("OPENAI_API_KEY") else "anthropic" if get("ANTHROPIC_API_KEY") else "demo"

    if provider == "openai":
        from langchain_openai import ChatOpenAI                   # imported lazily: demo mode needs no key or network

        name = get("CIPHER_MODEL") or "gpt-4o-mini"
        model = ChatOpenAI(model=name, api_key=get("OPENAI_API_KEY") or None, base_url=get("OPENAI_BASE_URL") or None,
                           temperature=0, max_tokens=MAX_OUTPUT_TOKENS, timeout=REQUEST_TIMEOUT_S, max_retries=2)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        name = get("CIPHER_MODEL") or "claude-sonnet-4-5"
        model = ChatAnthropic(model=name, api_key=get("ANTHROPIC_API_KEY") or None, temperature=0,
                              max_tokens=MAX_OUTPUT_TOKENS, timeout=REQUEST_TIMEOUT_S, max_retries=2)
    elif provider == "ollama":
        from langchain_ollama import ChatOllama

        name = get("CIPHER_MODEL") or "llama3.1"
        model = ChatOllama(model=name, base_url=get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434", temperature=0)
    elif provider == "demo":
        from .demo import scripted_llm

        return scripted_llm()
    else:
        raise ValueError(f"Unknown CIPHER_PROVIDER '{provider}' (use openai, anthropic, ollama or demo).")
    return LLM(model=model, name=name)
