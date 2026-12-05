"""Offline tests for the gateway. No API calls are made."""
import types

import pytest
import yaml
from pydantic import BaseModel

import app.gateway as gw_module
from app.gateway import Gateway, GatewayError, load_config, strip_fences

GOOD_CONFIG = {
    "roles": {
        "chief": {"primary": "openai/model-a", "fallback": "openai/model-b"},
        "researcher": {"primary": "openai/model-a", "fallback": "gemini/model-c"},
        "auditor": {"primary": "groq/model-d", "fallback": "gemini/model-c"},
    },
    "settings": {"temperature": 0.2, "timeout_seconds": 5, "max_retries": 0},
}


class Ping(BaseModel):
    answer: str
    confidence: float


def write_config(tmp_path, cfg):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def fake_response(content):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))],
        usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def test_valid_config_loads(tmp_path):
    assert load_config(write_config(tmp_path, GOOD_CONFIG))["roles"]["auditor"]


def test_placeholder_model_is_rejected(tmp_path):
    cfg = {**GOOD_CONFIG, "roles": {**GOOD_CONFIG["roles"],
                                    "chief": {"primary": "openai/PASTE_MODEL_ID",
                                              "fallback": "openai/x"}}}
    with pytest.raises(GatewayError, match="chief.primary"):
        load_config(write_config(tmp_path, cfg))


def test_openai_auditor_is_rejected(tmp_path):
    cfg = {**GOOD_CONFIG, "roles": {**GOOD_CONFIG["roles"],
                                    "auditor": {"primary": "groq/x", "fallback": "openai/y"}}}
    with pytest.raises(GatewayError, match="independent"):
        load_config(write_config(tmp_path, cfg))


def test_openai_open_weights_on_groq_rejected_for_auditor(tmp_path):
    cfg = {**GOOD_CONFIG, "roles": {**GOOD_CONFIG["roles"],
                                    "auditor": {"primary": "groq/openai/gpt-oss-120b",
                                                "fallback": "gemini/x"}}}
    with pytest.raises(GatewayError, match="independent"):
        load_config(write_config(tmp_path, cfg))


def test_strip_think_block():
    assert strip_fences('<think>hmm</think>\n{"a": 1}') == '{"a": 1}'


def test_strip_fences():
    assert strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_fences('{"a": 1}') == '{"a": 1}'


def test_fallback_used_when_primary_fails(monkeypatch):
    calls = []

    def fake_completion(model, messages, **kwargs):
        calls.append(model)
        if model == "groq/model-d":
            raise RuntimeError("provider down")
        return fake_response("ok")

    monkeypatch.setattr(gw_module.litellm, "completion", fake_completion)
    monkeypatch.setattr(gw_module.litellm, "completion_cost", lambda **k: 0.0)
    gw = Gateway(GOOD_CONFIG, log_path=None)
    assert gw.chat("auditor", [{"role": "user", "content": "hi"}]) == "ok"
    assert calls == ["groq/model-d", "gemini/model-c"]
    assert [r.ok for r in gw.records] == [False, True]
    assert gw.records[-1].is_fallback


def test_retries_same_model_before_fallback(monkeypatch):
    attempts = []

    def flaky(model, messages, **kwargs):
        attempts.append(model)
        if len(attempts) == 1:
            raise RuntimeError("rate limited")
        return fake_response("ok")

    monkeypatch.setattr(gw_module.litellm, "completion", flaky)
    monkeypatch.setattr(gw_module.litellm, "completion_cost", lambda **k: 0.0)
    monkeypatch.setattr(gw_module.time, "sleep", lambda s: None)
    cfg = {**GOOD_CONFIG, "settings": {**GOOD_CONFIG["settings"], "max_retries": 2}}
    gw = Gateway(cfg, log_path=None)
    assert gw.chat("auditor", [{"role": "user", "content": "hi"}]) == "ok"
    assert attempts == ["groq/model-d", "groq/model-d"]  # retried primary, no fallback needed
    assert "rate limited" in gw.records[0].error


def test_non_retryable_error_skips_straight_to_fallback(monkeypatch):
    class AuthenticationError(Exception):
        pass

    attempts = []

    def bad_key(model, messages, **kwargs):
        attempts.append(model)
        if model == "groq/model-d":
            raise AuthenticationError("bad key")
        return fake_response("ok")

    monkeypatch.setattr(gw_module.litellm, "completion", bad_key)
    monkeypatch.setattr(gw_module.litellm, "completion_cost", lambda **k: 0.0)
    monkeypatch.setattr(gw_module.time, "sleep", lambda s: None)
    cfg = {**GOOD_CONFIG, "settings": {**GOOD_CONFIG["settings"], "max_retries": 2}}
    gw = Gateway(cfg, log_path=None)
    assert gw.chat("auditor", [{"role": "user", "content": "hi"}]) == "ok"
    assert attempts == ["groq/model-d", "gemini/model-c"]


def test_role_max_tokens_is_passed_to_model(monkeypatch):
    seen = {}

    def capture(model, messages, **kwargs):
        seen.update(kwargs)
        return fake_response("ok")

    monkeypatch.setattr(gw_module.litellm, "completion", capture)
    monkeypatch.setattr(gw_module.litellm, "completion_cost", lambda **k: 0.0)
    cfg = {**GOOD_CONFIG, "roles": {**GOOD_CONFIG["roles"],
                                    "auditor": {**GOOD_CONFIG["roles"]["auditor"], "max_tokens": 900}}}
    Gateway(cfg, log_path=None).chat("auditor", [{"role": "user", "content": "hi"}])
    assert seen["max_tokens"] == 900


def test_all_models_failing_raises(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("down")

    monkeypatch.setattr(gw_module.litellm, "completion", lambda model, messages, **k: boom())
    gw = Gateway(GOOD_CONFIG, log_path=None)
    with pytest.raises(GatewayError, match="All models failed"):
        gw.chat("chief", [{"role": "user", "content": "hi"}])


def test_structured_retries_bad_json_then_succeeds(monkeypatch):
    replies = iter(["not json", '```json\n{"answer": "Paris", "confidence": 0.99}\n```'])
    monkeypatch.setattr(gw_module.litellm, "completion",
                        lambda model, messages, **k: fake_response(next(replies)))
    monkeypatch.setattr(gw_module.litellm, "completion_cost", lambda **k: 0.001)
    gw = Gateway(GOOD_CONFIG, log_path=None)
    result = gw.structured("chief", [{"role": "user", "content": "capital of France?"}], Ping)
    assert result.answer == "Paris"
    assert len(gw.records) == 2
    assert gw.total_cost == pytest.approx(0.002)


def test_unknown_role_raises():
    with pytest.raises(GatewayError, match="Unknown role"):
        Gateway(GOOD_CONFIG, log_path=None).chat("poet", [])
