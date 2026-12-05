"""Offline tests for the evaluation harness."""
import json

from evals.harness import JudgeVerdict, Question, evaluate, load_questions, read_rows, summarize


def test_question_set_is_valid():
    qs = load_questions()
    assert len(qs) == 40
    assert len({q.id for q in qs}) == 40
    assert {q.category for q in qs} == {"factual", "misconception", "multi_hop", "math", "false_premise"}
    assert all(q.reference.strip() for q in qs)


def test_load_questions_filters():
    assert len(load_questions(limit=3)) == 3
    assert {q.category for q in load_questions(categories=["math"])} == {"math"}


QUESTIONS = [Question(id="q1", category="math", question="2+2?", reference="4"),
             Question(id="q2", category="factual", question="capital?", reference="Paris")]


def fake_mode(mode, question):
    wrong = mode == "single" and question == "2+2?"
    return {"answer": "5" if wrong else "right", "confidence": 0.9,
            "passed": None if mode == "single" else True, "revisions": 0,
            "evidence_count": 0, "cost_usd": 0.001, "latency_s": 1.0,
            "auditor_models": [], "fallback_calls": 0}


def fake_judge(q, answer):
    return JudgeVerdict(verdict="incorrect" if answer == "5" else "correct", reason="r"), "judge/x"


def test_evaluate_writes_rows_and_resumes(tmp_path):
    out = tmp_path / "raw.jsonl"
    evaluate(QUESTIONS, ["single", "audited"], out, fake_mode, fake_judge, log=lambda s: None)
    assert len(read_rows(out)) == 4
    evaluate(QUESTIONS, ["single", "audited"], out, fake_mode, fake_judge, log=lambda s: None)
    assert len(read_rows(out)) == 4  # nothing re-run


def test_errors_are_recorded_and_retried_on_resume(tmp_path):
    out = tmp_path / "raw.jsonl"

    def broken(mode, question):
        raise RuntimeError("provider down")

    evaluate(QUESTIONS[:1], ["single"], out, broken, fake_judge, log=lambda s: None)
    assert read_rows(out)[0]["verdict"] == "error"
    evaluate(QUESTIONS[:1], ["single"], out, fake_mode, fake_judge, log=lambda s: None)
    summary = summarize(out)
    assert summary["per_mode"]["single"]["error"] == 0  # latest row replaced the error


def test_summary_metrics(tmp_path):
    out = tmp_path / "raw.jsonl"
    evaluate(QUESTIONS, ["single", "audited"], out, fake_mode, fake_judge, log=lambda s: None)
    s = summarize(out)
    assert s["per_mode"]["single"]["accuracy"] == 0.5
    assert s["per_mode"]["audited"]["accuracy"] == 1.0
    assert s["per_mode"]["audited"]["cost_per_correct_usd"] == 0.001
    assert s["changes"]["audited"]["fixed_vs_single"] == ["q1"]
    assert (tmp_path / "summary.md").read_text().startswith("## Results by mode")
    assert json.loads((tmp_path / "summary.json").read_text())["by_category"]["math"]["single"] == 0.0


def test_error_detection_rate(tmp_path):
    out = tmp_path / "raw.jsonl"
    rows = [
        {"id": "a", "category": "c", "mode": "audited", "verdict": "incorrect", "passed": False, "revisions": 1},
        {"id": "b", "category": "c", "mode": "audited", "verdict": "incorrect", "passed": True, "revisions": 0},
        {"id": "c", "category": "c", "mode": "audited", "verdict": "correct", "passed": False, "revisions": 1},
        {"id": "d", "category": "c", "mode": "audited", "verdict": "correct", "passed": True, "revisions": 0},
    ]
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    stats = summarize(out)["per_mode"]["audited"]
    assert stats["error_detection_rate"] == 0.5  # caught 1 of 2 wrong answers
    assert stats["false_alarm_rate"] == 0.5      # flagged 1 of 2 right answers
