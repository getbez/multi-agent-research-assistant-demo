import os
import re

import requests
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

load_dotenv()

_tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

_MAX_WORDS = 5000


@tool
def web_search(query: str) -> list[dict]:
    """Search the web for a query using Tavily and return the top 5 results.

    Each result contains 'title', 'url', and 'content'.
    """
    response = _tavily_client.search(query=query, max_results=5)
    return [
        {"title": r["title"], "url": r["url"], "content": r["content"]}
        for r in response["results"]
    ]


def _extract_with_bs4(html: str) -> str | None:
    try:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return text or None
    except Exception:
        return None


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words])


@tool
def scrape_url(url: str) -> str:
    """Fetch a URL and extract its main text content, stripping navigation,
    ads, and other boilerplate.

    Extraction is picked automatically: trafilatura's heuristic article
    detection runs first, since it isolates the actual article body (byline,
    paragraphs) far better than tag-stripping on pages that follow typical
    article/blog markup. If it can't confidently find an article body (e.g.
    non-article pages, unconventional markup) it returns nothing, and a
    BeautifulSoup fallback takes over: it just strips known boilerplate tags
    (script, nav, header, footer, aside, form) and keeps everything else, so
    it almost always returns some text even when trafilatura can't.

    The extracted text is cleaned of excess whitespace and truncated to the
    first 5000 words.
    """
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (research-assistant-bot)"},
            timeout=10,
        )
        response.raise_for_status()
    except requests.RequestException as e:
        return f"Error fetching {url}: {e}"

    content = trafilatura.extract(response.text, url=url)
    if not content:
        content = _extract_with_bs4(response.text)

    if not content:
        return f"Error: no extractable content found at {url}"

    cleaned = _clean_text(content)
    return _truncate_words(cleaned, _MAX_WORDS)
