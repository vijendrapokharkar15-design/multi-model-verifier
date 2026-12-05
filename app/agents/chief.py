"""Chief agent: plans, reasons, drafts the answer and revises it after an audit."""
from __future__ import annotations

from app.agents.common import UNTRUSTED_NOTE, format_draft, format_evidence
from app.schemas import AuditReport, Draft, EvidenceItem

SYSTEM = f"""You are the chief analyst in a team that values accuracy over confidence.
Answer the user's question correctly and usefully. Think step by step before answering.

Then break your answer into atomic factual claims. For each claim:
- list the IDs of the evidence items that support it (empty list if none)
- tag its status:
  verified = directly supported by the evidence IDs you cite
  inferred = follows logically from cited evidence
  assumed  = not backed by the evidence (your background knowledge)
  opinion  = a judgement or recommendation
Never mark a claim verified without evidence IDs. Never invent evidence IDs.
List any assumptions you made. Give an honest confidence between 0 and 1.
{UNTRUSTED_NOTE}"""

REVISE_INSTRUCTIONS = """An independent auditor reviewed your draft. Fix every critical and major issue.
If you are confident an issue is wrong, keep your claim and explain why in "rebuttals",
citing evidence. Do not ignore issues silently. Return the full revised draft."""


def draft_answer(gw, question: str, evidence: list[EvidenceItem]) -> Draft:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"<question>\n{question}\n</question>\n\n{format_evidence(evidence)}"},
    ]
    return gw.structured("chief", messages, Draft)


def revise_answer(gw, question: str, evidence: list[EvidenceItem],
                  draft: Draft, audit: AuditReport) -> Draft:
    issues = "\n".join(
        f"- [{i.severity}] claim {i.claim_index if i.claim_index is not None else 'general'}: "
        f"{i.problem} Suggested fix: {i.suggested_fix}"
        for i in audit.issues
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            f"<question>\n{question}\n</question>\n\n{format_evidence(evidence)}\n\n"
            f"{format_draft(draft)}\n\nAUDIT SUMMARY: {audit.summary}\nISSUES:\n{issues}\n\n"
            f"{REVISE_INSTRUCTIONS}"
        )},
    ]
    return gw.structured("chief", messages, Draft)
