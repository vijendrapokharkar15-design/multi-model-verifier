"""Web search tool (Tavily). Results are untrusted input and are treated as data only."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

MAX_CONTENT_CHARS = 1500


def tavily_search(query: str, max_results: int = 4) -> list[dict]:
    """Return a list of {title, url, content}. Returns [] on any failure so a run can continue."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return []
    try:
        from tavily import TavilyClient

        resp = TavilyClient(api_key=key).search(query=query, max_results=max_results,
                                                search_depth="basic")
    except Exception:
        return []
    results = []
    for r in resp.get("results", []):
        content = (r.get("content") or "").strip()
        if content:
            results.append({"title": (r.get("title") or "untitled").strip(),
                            "url": r.get("url", ""),
                            "content": content[:MAX_CONTENT_CHARS]})
    return results
