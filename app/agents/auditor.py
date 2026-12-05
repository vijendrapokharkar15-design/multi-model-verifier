"""Auditor agent: independently checks a draft. Runs on a different provider from the chief.

It sees the question, the evidence and the draft's answer and claims, but none of the
chief's private reasoning, so it judges the work rather than copying the thinking.
"""
from __future__ import annotations

from app.agents.common import UNTRUSTED_NOTE, format_draft, format_evidence
from app.schemas import AuditReport, Draft, EvidenceItem

SYSTEM = f"""You are an independent auditor. You did not write the draft you are checking.
Your job is to find real problems, not to be agreeable.

Check the draft against the question and the evidence for:
- factual errors and outdated information
- claims marked verified or inferred that the cited evidence does not support
- wrong calculations or logic, and contradictions
- missing considerations that would change the answer
- practical weaknesses or risks the user should know about

If no evidence is provided, judge claims on your own knowledge: flag claims you believe
are wrong or doubtful, not claims that are merely uncited.

Severity:
  critical = the answer is wrong, unsafe or misleading
  major    = an important claim is unsupported or wrong, or a key point is missing
  minor    = clarity, wording or small omissions
Use claim_index to point at a claim (0-based), or null for general issues.
verdict must be "pass" only if there are no critical or major issues.
Do not rewrite the answer yourself.
{UNTRUSTED_NOTE}"""


def audit_draft(gw, question: str, evidence: list[EvidenceItem], draft: Draft) -> AuditReport:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            f"<question>\n{question}\n</question>\n\n{format_evidence(evidence)}\n\n{format_draft(draft)}"
        )},
    ]
    return gw.structured("auditor", messages, AuditReport)
