import os

import pytest

from agents.agents import build_reader_agent, build_search_agent, critic_chain, writer_chain
from tools import tools as tools_module

# These tests make real calls to the Gemini API (gemini-3.5-flash-lite) so the
# agents' tool-use behavior is exercised end-to-end. They are skipped if no
# API key is configured (e.g. a fresh clone with no .env set up yet). Network
# calls made *by the tools themselves* (Tavily, requests) are mocked so the
# tests stay deterministic and don't depend on external services or quota.
requires_gemini_key = pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set; skipping live LLM tests",
)


class _FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def _last_message_text(agent_result: dict) -> str:
    return agent_result["messages"][-1].text


# ---------- search agent ----------


@requires_gemini_key
def test_search_agent_answers_using_web_search_tool(monkeypatch):
    monkeypatch.setattr(
        tools_module._tavily_client,
        "search",
        lambda **kwargs: {
            "results": [
                {
                    "title": "LangGraph Docs",
                    "url": "https://langchain-ai.github.io/langgraph/",
                    "content": "LangGraph is a library for building stateful, "
                    "multi-agent applications with graphs of nodes and edges.",
                }
            ]
        },
    )

    search_agent = build_search_agent()
    result = search_agent.invoke(
        {"messages": [{"role": "user", "content": "What is LangGraph?"}]}
    )
    text = _last_message_text(result)

    assert isinstance(text, str)
    assert text.strip()
    assert "langgraph" in text.lower()


@requires_gemini_key
def test_search_agent_handles_no_results(monkeypatch):
    # Edge case: the search tool finds nothing; the agent should still
    # respond (e.g. say it found no information) instead of erroring out.
    monkeypatch.setattr(
        tools_module._tavily_client, "search", lambda **kwargs: {"results": []}
    )

    search_agent = build_search_agent()
    result = search_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "Tell me about asdkjfhqwoeiur nonsense"}
            ]
        }
    )
    text = _last_message_text(result)

    assert isinstance(text, str)
    assert text.strip()


def test_build_search_agent_returns_a_fresh_instance_each_call():
    assert build_search_agent() is not build_search_agent()


# ---------- reader agent ----------


@requires_gemini_key
def test_reader_agent_answers_using_scrape_url_tool(monkeypatch):
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("<html></html>")
    )
    monkeypatch.setattr(
        tools_module.trafilatura,
        "extract",
        lambda html, url=None: "LangGraph lets you build cyclic, stateful agent graphs.",
    )

    reader_agent = build_reader_agent()
    result = reader_agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Summarize https://example.test/langgraph-intro",
                }
            ]
        }
    )
    text = _last_message_text(result)

    assert isinstance(text, str)
    assert text.strip()


@requires_gemini_key
def test_reader_agent_handles_unscrapable_page(monkeypatch):
    # Edge case: the page has no extractable content; the agent should
    # relay that instead of crashing.
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("")
    )
    monkeypatch.setattr(tools_module.trafilatura, "extract", lambda html, url=None: None)

    reader_agent = build_reader_agent()
    result = reader_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "Summarize https://example.test/blank"}
            ]
        }
    )
    text = _last_message_text(result)

    assert isinstance(text, str)
    assert text.strip()


def test_build_reader_agent_returns_a_fresh_instance_each_call():
    assert build_reader_agent() is not build_reader_agent()


# ---------- writer_chain ----------


@requires_gemini_key
def test_writer_chain_returns_plain_string():
    draft = writer_chain.invoke(
        {
            "topic": "What is LangGraph?",
            "research": "LangGraph is a graph-based orchestration library by "
            "LangChain for building stateful multi-agent systems.",
        }
    )

    assert isinstance(draft, str)
    assert draft.strip()


@requires_gemini_key
def test_writer_chain_handles_sparse_research():
    # Edge case: near-empty research notes shouldn't crash the chain.
    draft = writer_chain.invoke({"topic": "What is LangGraph?", "research": "N/A"})

    assert isinstance(draft, str)
    assert draft.strip()


# ---------- critic_chain ----------


@requires_gemini_key
def test_critic_chain_returns_plain_string():
    critique = critic_chain.invoke(
        {
            "topic": "What is LangGraph?",
            "draft": "LangGraph is a library by LangChain for building agents.",
        }
    )

    assert isinstance(critique, str)
    assert critique.strip()


@requires_gemini_key
def test_critic_chain_handles_empty_draft():
    # Edge case: an empty draft should still get feedback, not an error.
    critique = critic_chain.invoke({"topic": "What is LangGraph?", "draft": ""})

    assert isinstance(critique, str)
    assert critique.strip()
