"""Orchestrator: runs draft -> audit -> revise with a hard cap on review rounds.

Agents never talk to each other directly. This module passes typed objects between them
and applies rules in code, so behaviour does not depend on a model following instructions.
"""
from __future__ import annotations

import time
from typing import Callable

from app.agents.auditor import audit_draft
from app.agents.chief import draft_answer, revise_answer
from app.agents.researcher import research
from app.gateway import Gateway
from app.ledger import Ledger
from app.schemas import Draft, EvidenceItem, RunResult
from app.tools.search import tavily_search

_DEFAULT = object()  # lets callers pass ledger=None to skip saving


def enforce_evidence_rules(draft: Draft, evidence: list[EvidenceItem]) -> tuple[Draft, int]:
    """Downgrade claims that cite no evidence or non-existent evidence IDs.

    A model saying "verified" is not proof. Returns the cleaned draft and how many
    claims were downgraded.
    """
    known = {e.id for e in evidence}
    downgraded = 0
    claims = []
    for claim in draft.claims:
        valid_ids = [i for i in claim.evidence_ids if i in known]
        status = claim.status
        if status in ("verified", "inferred") and not valid_ids:
            status = "assumed"
            downgraded += 1
        claims.append(claim.model_copy(update={"evidence_ids": valid_ids, "status": status}))
    return draft.model_copy(update={"claims": claims}), downgraded


def run(question: str, evidence: list[EvidenceItem] | None = None,
        gw: Gateway | None = None, research_enabled: bool = True,
        search_fn: Callable[[str], list[dict]] = tavily_search,
        ledger: Ledger | None = _DEFAULT) -> RunResult:
    """Research (optional) -> draft -> audit -> revise, then save to the ledger."""
    gw = gw or Gateway()
    if ledger is _DEFAULT:
        ledger = Ledger()
    max_rounds = int(gw.settings.get("max_review_rounds", 2))
    start = time.perf_counter()
    cost_before = gw.total_cost

    queries: list[str] = []
    if evidence is None:
        evidence = []
        if research_enabled:
            evidence, queries = research(gw, question, search_fn=search_fn)

    draft, downgraded = enforce_evidence_rules(draft_answer(gw, question, evidence), evidence)
    audits, revisions, passed = [], 0, False

    for round_no in range(max_rounds):
        audit = audit_draft(gw, question, evidence, draft)
        audits.append(audit)
        if audit.passes_gate:
            passed = True
            break
        if round_no < max_rounds - 1:  # revise between audits, never after the last one
            revised = revise_answer(gw, question, evidence, draft, audit)
            draft, n = enforce_evidence_rules(revised, evidence)
            downgraded += n
            revisions += 1

    result = RunResult(
        question=question,
        queries=queries,
        evidence=evidence,
        final=draft,
        audits=audits,
        revisions=revisions,
        passed=passed,
        downgraded_claims=downgraded,
        cost_usd=round(gw.total_cost - cost_before, 6),
        latency_s=round(time.perf_counter() - start, 2),
    )
    if ledger is not None:
        result = result.model_copy(update={"run_id": ledger.save(result)})
    return result
