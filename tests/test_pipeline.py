import os
from types import SimpleNamespace

import pytest

from pipeline import pipeline as pipeline_module
from pipeline.pipeline import _last_message_text, run_research_pipeline
from tools import tools as tools_module

requires_api_keys = pytest.mark.skipif(
    not (os.environ.get("GEMINI_API_KEY") and os.environ.get("TAVILY_API_KEY")),
    reason="GEMINI_API_KEY/TAVILY_API_KEY not set; skipping live pipeline test",
)


class _FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class _FakeAgent:
    """Stands in for an agent instance returned by build_search_agent() /
    build_reader_agent(): records the payload it was invoked with and
    returns a canned message."""

    def __init__(self, text):
        self.text = text
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return {"messages": [SimpleNamespace(text=self.text)]}


class _FakeChain:
    """Stands in for writer_chain/critic_chain: records the payload it was
    invoked with and returns a canned string."""

    def __init__(self, text):
        self.text = text
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return self.text


# ---------- _last_message_text ----------


def test_last_message_text_returns_text_of_last_message():
    agent_result = {
        "messages": [SimpleNamespace(text="first"), SimpleNamespace(text="last")]
    }

    assert _last_message_text(agent_result) == "last"


# ---------- run_research_pipeline orchestration (mocked building blocks) ----------


def test_pipeline_wires_agents_and_chains_together(monkeypatch):
    fake_search_agent = _FakeAgent("SEARCH_RESULTS_TEXT")
    fake_reader_agent = _FakeAgent("SCRAPED_CONTENT_TEXT")
    fake_writer_chain = _FakeChain("REPORT_TEXT")
    fake_critic_chain = _FakeChain("FEEDBACK_TEXT")

    monkeypatch.setattr(pipeline_module, "build_search_agent", lambda: fake_search_agent)
    monkeypatch.setattr(pipeline_module, "build_reader_agent", lambda: fake_reader_agent)
    monkeypatch.setattr(pipeline_module, "writer_chain", fake_writer_chain)
    monkeypatch.setattr(pipeline_module, "critic_chain", fake_critic_chain)

    result = run_research_pipeline("What is LangGraph?")

    # search agent is called with the topic.
    search_messages = fake_search_agent.calls[0]["messages"]
    assert "What is LangGraph?" in search_messages[0][1]

    # reader agent's prompt carries forward the topic and search results.
    reader_messages = fake_reader_agent.calls[0]["messages"]
    reader_content = reader_messages[0][1]
    assert "What is LangGraph?" in reader_content
    assert "SEARCH_RESULTS_TEXT" in reader_content

    # writer_chain gets the topic plus both notes combined.
    writer_payload = fake_writer_chain.calls[0]
    assert writer_payload["topic"] == "What is LangGraph?"
    assert "SEARCH_RESULTS_TEXT" in writer_payload["research"]
    assert "SCRAPED_CONTENT_TEXT" in writer_payload["research"]

    # critic_chain reviews the writer's draft against the topic.
    critic_payload = fake_critic_chain.calls[0]
    assert critic_payload == {"topic": "What is LangGraph?", "draft": "REPORT_TEXT"}

    assert result == {
        "search_results": "SEARCH_RESULTS_TEXT",
        "scraped_content": "SCRAPED_CONTENT_TEXT",
        "report": "REPORT_TEXT",
        "feedback": "FEEDBACK_TEXT",
    }


# ---------- run_research_pipeline end-to-end (live LLM, mocked network) ----------


@requires_api_keys
def test_run_research_pipeline_returns_all_stages(monkeypatch):
    monkeypatch.setattr(
        tools_module._tavily_client,
        "search",
        lambda **kwargs: {
            "results": [
                {
                    "title": "LangGraph Docs",
                    "url": "https://example.test/langgraph",
                    "content": "LangGraph is a stateful multi-agent orchestration library.",
                }
            ]
        },
    )
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("<html></html>")
    )
    monkeypatch.setattr(
        tools_module.trafilatura,
        "extract",
        lambda html, url=None: (
            "LangGraph models workflows as graphs of nodes and edges, "
            "supporting cycles for iterative agent behavior."
        ),
    )

    result = run_research_pipeline("What is LangGraph?")

    for key in ("search_results", "scraped_content", "report", "feedback"):
        assert key in result
        assert isinstance(result[key], str)
        assert result[key].strip()


@requires_api_keys
def test_run_research_pipeline_handles_unscrapable_source(monkeypatch):
    # Edge case: the top search result can't be scraped (no extractable
    # content); the pipeline should still complete and produce a report
    # and feedback instead of raising.
    monkeypatch.setattr(
        tools_module._tavily_client,
        "search",
        lambda **kwargs: {
            "results": [
                {
                    "title": "Some Page",
                    "url": "https://example.test/blank",
                    "content": "A brief search snippet.",
                }
            ]
        },
    )
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("")
    )
    monkeypatch.setattr(tools_module.trafilatura, "extract", lambda html, url=None: None)

    result = run_research_pipeline("What is LangGraph?")

    for key in ("search_results", "scraped_content", "report", "feedback"):
        assert isinstance(result[key], str)
        assert result[key].strip()
