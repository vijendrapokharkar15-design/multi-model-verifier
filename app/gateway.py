"""Model gateway: call any LLM by role, with retries, fallbacks, JSON validation and cost logging.

Every agent goes through this one class, so changing a model only means editing
config/models.yaml, never the agent code.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Type, TypeVar

import litellm
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()
litellm.suppress_debug_info = True
litellm.drop_params = True  # silently drop settings a model doesn't support (e.g. temperature)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "models.yaml"
LOG_PATH = ROOT / "logs" / "calls.jsonl"

T = TypeVar("T", bound=BaseModel)

RETRY_BACKOFF_S = 2.0
# Errors where retrying the same model cannot help (bad key, unknown model, invalid request).
_NON_RETRYABLE = ("AuthenticationError", "NotFoundError", "BadRequestError",
                  "PermissionDeniedError", "ContextWindowExceededError")


def _is_retryable(error: Exception) -> bool:
    return type(error).__name__ not in _NON_RETRYABLE


class GatewayError(RuntimeError):
    """Raised when config is invalid or every model for a role fails."""


@dataclass
class CallRecord:
    role: str
    model: str
    is_fallback: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    ok: bool
    error: str | None = None


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load models.yaml and enforce the rules the design depends on."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for role, spec in cfg["roles"].items():
        for key in ("primary", "fallback"):
            if "PASTE_" in str(spec.get(key, "PASTE_")):
                raise GatewayError(
                    f"config/models.yaml: set roles.{role}.{key} (run scripts/check_models.py)"
                )
    auditor = cfg["roles"]["auditor"]
    # Blocks OpenAI directly and OpenAI open-weight models hosted elsewhere (e.g. groq/openai/gpt-oss).
    if any("openai/" in auditor[k] for k in ("primary", "fallback")):
        raise GatewayError("The auditor must not use OpenAI, so it stays independent of the chief.")
    return cfg


def strip_fences(text: str) -> str:
    """Remove <think> blocks and ```json fences that some models wrap around JSON."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return match.group(1) if match else text


class Gateway:
    def __init__(self, config: dict | None = None, log_path: Path | None = LOG_PATH):
        self.cfg = config or load_config()
        self.settings = self.cfg.get("settings", {})
        self.log_path = log_path
        self.records: list[CallRecord] = []

    @property
    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self.records)

    def _models(self, role: str) -> tuple[str, str]:
        spec = self.cfg["roles"].get(role)
        if spec is None:
            raise GatewayError(f"Unknown role: {role}")
        return spec["primary"], spec["fallback"]

    def _log(self, record: CallRecord) -> None:
        self.records.append(record)
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now(timezone.utc).isoformat(), **asdict(record)}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def chat(self, role: str, messages: list[dict], json_mode: bool = False) -> str:
        """Try the role's primary model (with retries), then its fallback.

        Retries are done here rather than inside LiteLLM so every failed attempt is
        logged with its real error message.
        """
        primary, fallback = self._models(role)
        retries = int(self.settings.get("max_retries", 2))
        kwargs = {
            "temperature": self.settings.get("temperature", 0.2),
            "timeout": self.settings.get("timeout_seconds", 60),
        }
        max_tokens = self.cfg["roles"][role].get("max_tokens")
        if max_tokens:
            kwargs["max_tokens"] = int(max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for model in (primary, fallback):
            for attempt in range(retries + 1):
                start = time.perf_counter()
                try:
                    resp = litellm.completion(model=model, messages=messages, **kwargs)
                except Exception as e:  # rate limit, timeout, provider down, bad request
                    last_error = e
                    self._log(CallRecord(role, model, model != primary, 0, 0, 0.0,
                                         round(time.perf_counter() - start, 2), False,
                                         f"{type(e).__name__}: {e}"[:500]))
                    if not _is_retryable(e) or attempt == retries:
                        break  # move on to the fallback model
                    time.sleep(RETRY_BACKOFF_S * (2 ** attempt))
                    continue
                latency = round(time.perf_counter() - start, 2)
                usage = getattr(resp, "usage", None)
                try:
                    cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
                except Exception:
                    cost = 0.0  # free-tier or unknown pricing
                self._log(CallRecord(role, model, model != primary,
                                     getattr(usage, "prompt_tokens", 0) or 0,
                                     getattr(usage, "completion_tokens", 0) or 0,
                                     cost, latency, True))
                return resp.choices[0].message.content or ""
        raise GatewayError(f"All models failed for role '{role}': {last_error}")

    def structured(self, role: str, messages: list[dict], schema: Type[T]) -> T:
        """Get a reply that is validated against a Pydantic model. Retries once on bad JSON."""
        instruction = (
            "Reply with only a JSON object that matches this JSON schema. No prose.\n"
            + json.dumps(schema.model_json_schema())
        )
        msgs = [{"role": "system", "content": instruction}, *messages]
        last_error = ""
        for _ in range(2):
            raw = self.chat(role, msgs, json_mode=True)
            try:
                return schema.model_validate_json(strip_fences(raw))
            except ValidationError as e:
                last_error = str(e)[:500]
                msgs = [*msgs,
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": f"That JSON was invalid: {last_error}. "
                                                    "Return the corrected JSON object only."}]
        raise GatewayError(f"Role '{role}' returned invalid JSON twice: {last_error}")
