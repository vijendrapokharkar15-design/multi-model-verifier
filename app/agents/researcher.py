"""Researcher agent: plans search queries, runs them, and returns numbered evidence items."""
from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, Field

from app.agents.common import UNTRUSTED_NOTE
from app.schemas import EvidenceItem
from app.tools.search import tavily_search

MAX_QUERIES = 3
MAX_EVIDENCE = 8

SYSTEM = f"""You are a research specialist. Plan web searches that will find authoritative
evidence to answer the user's question accurately.
- Write up to {MAX_QUERIES} short, specific search queries that cover different angles
  (for example: the core fact, a primary or official source, and any context or exceptions).
- Prefer queries likely to surface primary, official or well-established sources.
- If the question needs no outside facts (pure maths or logic), return an empty list.
{UNTRUSTED_NOTE}"""


class SearchPlan(BaseModel):
    queries: list[str] = Field(default_factory=list, max_length=MAX_QUERIES)
    reason: str = Field(description="One line on why these queries")


def research(gw, question: str,
             search_fn: Callable[[str], list[dict]] = tavily_search) -> tuple[list[EvidenceItem], list[str]]:
    """Return (evidence items with IDs E1..En, queries used)."""
    plan = gw.structured("researcher", [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"<question>\n{question}\n</question>"},
    ], SearchPlan)

    evidence: list[EvidenceItem] = []
    seen_urls: set[str] = set()
    for query in plan.queries[:MAX_QUERIES]:
        for result in search_fn(query):
            url = result.get("url", "")
            if url and url in seen_urls:
                continue
            seen_urls.add(url)
            evidence.append(EvidenceItem(id=f"E{len(evidence) + 1}", title=result["title"],
                                         url=url, content=result["content"]))
            if len(evidence) >= MAX_EVIDENCE:
                return evidence, plan.queries
    return evidence, plan.queries
