"""Offline tests for the draft -> audit -> revise loop, using a scripted fake gateway."""
from app.orchestrator import enforce_evidence_rules, run
from app.schemas import AuditReport, Claim, Draft, EvidenceItem, Issue


class FakeGateway:
    """Returns scripted objects per role, in order, and records who was called."""

    def __init__(self, chief_replies, auditor_replies, max_rounds=2):
        self.replies = {"chief": list(chief_replies), "auditor": list(auditor_replies)}
        self.settings = {"max_review_rounds": max_rounds}
        self.calls = []
        self.total_cost = 0.0

    def structured(self, role, messages, schema):
        self.calls.append(role)
        self.total_cost += 0.001
        reply = self.replies[role].pop(0)
        assert isinstance(reply, schema)
        return reply


def draft(answer="Paris", status="assumed", ids=None):
    return Draft(answer=answer, confidence=0.9,
                 claims=[Claim(text=answer, status=status, evidence_ids=ids or [])])


PASS = AuditReport(verdict="pass", summary="ok")
FAIL = AuditReport(verdict="revise", summary="wrong",
                   issues=[Issue(severity="critical", problem="wrong city", suggested_fix="fix")])


def test_passes_first_time_without_revision():
    gw = FakeGateway([draft()], [PASS])
    result = run("capital of France?", gw=gw, research_enabled=False, ledger=None)
    assert result.passed and result.revisions == 0
    assert gw.calls == ["chief", "auditor"]


def test_revises_once_then_passes():
    gw = FakeGateway([draft("Lyon"), draft("Paris")], [FAIL, PASS])
    result = run("capital of France?", gw=gw, research_enabled=False, ledger=None)
    assert result.passed and result.revisions == 1
    assert result.final.answer == "Paris"
    assert gw.calls == ["chief", "auditor", "chief", "auditor"]


def test_stops_after_max_rounds_and_reports_unresolved():
    gw = FakeGateway([draft("Lyon"), draft("Nice")], [FAIL, FAIL])
    result = run("capital of France?", gw=gw, research_enabled=False, ledger=None)
    assert not result.passed
    assert len(result.audits) == 2 and result.revisions == 1
    assert gw.calls == ["chief", "auditor", "chief", "auditor"]  # no endless debate


def test_gate_overrides_auditor_pass_with_blocking_issue():
    sneaky = AuditReport(verdict="pass", summary="looks fine",
                         issues=[Issue(severity="major", problem="unsupported", suggested_fix="cite")])
    gw = FakeGateway([draft(), draft()], [sneaky, PASS])
    result = run("q", gw=gw, research_enabled=False, ledger=None)
    assert result.revisions == 1 and result.passed


def test_verified_claim_without_real_evidence_is_downgraded():
    evidence = [EvidenceItem(id="E1", title="t", content="c")]
    d = Draft(answer="a", confidence=0.5, claims=[
        Claim(text="backed", status="verified", evidence_ids=["E1"]),
        Claim(text="fake id", status="verified", evidence_ids=["E9"]),
        Claim(text="no id", status="inferred"),
        Claim(text="view", status="opinion"),
    ])
    cleaned, n = enforce_evidence_rules(d, evidence)
    assert n == 2
    assert [c.status for c in cleaned.claims] == ["verified", "assumed", "assumed", "opinion"]
    assert cleaned.claims[1].evidence_ids == []


def test_cost_is_tracked_per_run():
    gw = FakeGateway([draft()], [PASS])
    assert run("q", gw=gw, research_enabled=False, ledger=None).cost_usd == 0.002
