"""Data contracts passed between agents. Agents never exchange free text, only these objects."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ClaimStatus = Literal["verified", "inferred", "assumed", "opinion"]
Severity = Literal["critical", "major", "minor"]


class EvidenceItem(BaseModel):
    """One piece of evidence in the ledger (filled by the researcher from Day 2)."""
    id: str = Field(description="Short ID such as E1")
    title: str
    url: str = ""
    content: str


class Claim(BaseModel):
    text: str = Field(description="One atomic factual statement from the answer")
    evidence_ids: list[str] = Field(default_factory=list,
                                    description="IDs of evidence items that support this claim")
    status: ClaimStatus = Field(description="verified: directly supported by cited evidence; "
                                            "inferred: follows from evidence; "
                                            "assumed: not backed by evidence; "
                                            "opinion: judgement or recommendation")


class Draft(BaseModel):
    answer: str = Field(description="The full answer for the user")
    claims: list[Claim] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    rebuttals: list[str] = Field(default_factory=list,
                                 description="Audit issues you disagree with, and why")


class Issue(BaseModel):
    claim_index: int | None = Field(default=None,
                                    description="0-based index of the claim, or null if general")
    severity: Severity
    problem: str
    suggested_fix: str


class AuditReport(BaseModel):
    verdict: Literal["pass", "revise"]
    issues: list[Issue] = Field(default_factory=list)
    summary: str

    @property
    def blocking_issues(self) -> list[Issue]:
        return [i for i in self.issues if i.severity in ("critical", "major")]

    @property
    def passes_gate(self) -> bool:
        """Quality gate: the auditor's verdict alone is not enough if it lists blocking issues."""
        return self.verdict == "pass" and not self.blocking_issues


class RunResult(BaseModel):
    question: str
    run_id: int | None = None
    queries: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    final: Draft
    audits: list[AuditReport]
    revisions: int
    passed: bool
    downgraded_claims: int = 0
    cost_usd: float
    latency_s: float
