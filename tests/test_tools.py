import requests

import pytest

from tools import tools as tools_module
from tools.tools import scrape_url, web_search


class _FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


# ---------- web_search ----------


def test_web_search_returns_mapped_results(monkeypatch):
    fake_api_response = {
        "results": [
            {"title": "A", "url": "https://a.test", "content": "content a"},
            {"title": "B", "url": "https://b.test", "content": "content b"},
        ]
    }
    monkeypatch.setattr(
        tools_module._tavily_client, "search", lambda **kwargs: fake_api_response
    )

    result = web_search.invoke({"query": "anything"})

    assert result == [
        {"title": "A", "url": "https://a.test", "content": "content a"},
        {"title": "B", "url": "https://b.test", "content": "content b"},
    ]


def test_web_search_handles_empty_results(monkeypatch):
    monkeypatch.setattr(
        tools_module._tavily_client, "search", lambda **kwargs: {"results": []}
    )

    assert web_search.invoke({"query": "anything"}) == []


def test_web_search_propagates_api_errors(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("tavily is down")

    monkeypatch.setattr(tools_module._tavily_client, "search", boom)

    with pytest.raises(RuntimeError):
        web_search.invoke({"query": "anything"})


# ---------- scrape_url ----------


def test_scrape_url_uses_trafilatura_when_available(monkeypatch):
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("<html></html>")
    )
    monkeypatch.setattr(
        tools_module.trafilatura,
        "extract",
        lambda html, url=None: "Clean   article   text.",
    )

    result = scrape_url.invoke({"url": "https://example.test/article"})

    assert result == "Clean article text."


def test_scrape_url_falls_back_to_bs4_when_trafilatura_fails(monkeypatch):
    html = "<html><body><nav>skip me</nav><p>Real content here.</p></body></html>"
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse(html)
    )
    monkeypatch.setattr(tools_module.trafilatura, "extract", lambda html, url=None: None)

    result = scrape_url.invoke({"url": "https://example.test/weird-page"})

    assert "Real content here." in result
    assert "skip me" not in result


def test_scrape_url_reports_no_extractable_content(monkeypatch):
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("")
    )
    monkeypatch.setattr(tools_module.trafilatura, "extract", lambda html, url=None: None)

    result = scrape_url.invoke({"url": "https://example.test/empty"})

    assert result == "Error: no extractable content found at https://example.test/empty"


def test_scrape_url_handles_network_errors(monkeypatch):
    def raise_timeout(*a, **k):
        raise requests.exceptions.Timeout("timed out")

    monkeypatch.setattr(tools_module.requests, "get", raise_timeout)

    result = scrape_url.invoke({"url": "https://example.test/slow"})

    assert result.startswith("Error fetching https://example.test/slow:")


def test_scrape_url_truncates_to_max_words(monkeypatch):
    long_text = " ".join(f"word{i}" for i in range(tools_module._MAX_WORDS + 500))
    monkeypatch.setattr(
        tools_module.requests, "get", lambda *a, **k: _FakeResponse("<html></html>")
    )
    monkeypatch.setattr(tools_module.trafilatura, "extract", lambda html, url=None: long_text)

    result = scrape_url.invoke({"url": "https://example.test/long"})

    assert len(result.split()) == tools_module._MAX_WORDS
