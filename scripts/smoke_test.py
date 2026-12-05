"""Send one tiny request through each role to prove keys, models and fallbacks work.

Run from the project folder:  python scripts\\smoke_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel  # noqa: E402

from app.gateway import Gateway  # noqa: E402


class Ping(BaseModel):
    answer: str
    confidence: float


def main() -> None:
    gw = Gateway()
    question = [{"role": "user", "content": "What is the capital of France? "
                                            "Give a confidence between 0 and 1."}]
    for role in ("chief", "researcher", "auditor"):
        try:
            reply = gw.structured(role, question, Ping)
        except Exception as e:
            print(f"{role:<11} FAILED: {e}")
            continue
        rec = gw.records[-1]
        tag = " (fallback)" if rec.is_fallback else ""
        print(f"{role:<11} {rec.model}{tag}  ->  {reply.answer!r}  "
              f"conf={reply.confidence}  ${rec.cost_usd:.5f}  {rec.latency_s}s")
    print(f"\nTotal cost: ${gw.total_cost:.5f}   (full log: logs/calls.jsonl)")


if __name__ == "__main__":
    main()
