"""Offline tests for the researcher, the ledger, and the full pipeline with research."""
from app.agents.researcher import SearchPlan, research
from app.ledger import Ledger
from app.orchestrator import run
from app.schemas import AuditReport, Claim, Draft


class FakeGateway:
    def __init__(self, replies):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.settings = {"max_review_rounds": 2}
        self.calls = []
        self.total_cost = 0.0

    def structured(self, role, messages, schema):
        self.calls.append(role)
        self.messages = messages
        return self.replies[role].pop(0)


def fake_search(query):
    return [
        {"title": f"{query} A", "url": "https://a.example", "content": "Canberra is the capital."},
        {"title": f"{query} B", "url": f"https://b.example/{query}", "content": "More detail."},
    ]


def test_research_dedupes_urls_and_numbers_evidence():
    gw = FakeGateway({"researcher": [SearchPlan(queries=["q1", "q2"], reason="r")]})
    evidence, queries = research(gw, "capital of Australia?", search_fn=fake_search)
    assert queries == ["q1", "q2"]
    assert [e.id for e in evidence] == ["E1", "E2", "E3"]  # a.example appears once
    assert len({e.url for e in evidence}) == 3


def test_research_with_no_queries_returns_no_evidence():
    gw = FakeGateway({"researcher": [SearchPlan(queries=[], reason="pure maths")]})
    evidence, _ = research(gw, "2+2?", search_fn=fake_search)
    assert evidence == []


def test_search_failure_does_not_crash():
    gw = FakeGateway({"researcher": [SearchPlan(queries=["q"], reason="r")]})
    evidence, _ = research(gw, "q", search_fn=lambda q: [])
    assert evidence == []


def make_pipeline_gateway():
    draft = Draft(answer="Canberra", confidence=0.95,
                  claims=[Claim(text="Canberra is the capital", status="verified", evidence_ids=["E1"])])
    return FakeGateway({
        "researcher": [SearchPlan(queries=["capital of Australia"], reason="core fact")],
        "chief": [draft],
        "auditor": [AuditReport(verdict="pass", summary="supported by E1")],
    })


def test_pipeline_with_research_and_ledger_round_trip(tmp_path):
    gw = make_pipeline_gateway()
    ledger = Ledger(tmp_path / "test.db")
    result = run("capital of Australia?", gw=gw, search_fn=fake_search, ledger=ledger)

    assert gw.calls == ["researcher", "chief", "auditor"]
    assert result.passed and result.run_id is not None
    assert result.final.claims[0].status == "verified"  # E1 exists, so not downgraded
    assert result.queries == ["capital of Australia"]

    stored = ledger.get(result.run_id)
    assert stored.final.answer == "Canberra"
    assert [e.id for e in stored.evidence] == ["E1", "E2"]
    assert ledger.recent()[0]["question"] == "capital of Australia?"


def test_pipeline_without_research_skips_researcher():
    gw = make_pipeline_gateway()
    result = run("q", gw=gw, research_enabled=False, ledger=None)
    assert gw.calls == ["chief", "auditor"]
    assert result.final.claims[0].status == "assumed"  # no evidence, so downgraded
    assert result.run_id is None


def test_evidence_reaches_chief_inside_untrusted_tags():
    gw = make_pipeline_gateway()
    run("capital of Australia?", gw=gw, search_fn=fake_search, ledger=None)
    user_msg = gw.messages[-1]["content"]  # last call was the auditor
    assert "<evidence>" in user_msg and "[E1]" in user_msg
