"""Ask the pipeline a question from the terminal.

Usage:  python scripts\\ask.py "Your question here"
Flags:  --json         print the full result object
        --no-research  skip web search (chief and auditor use their own knowledge)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.orchestrator import run  # noqa: E402


def main() -> None:
    flags = {"--json", "--no-research"}
    args = [a for a in sys.argv[1:] if a not in flags]
    if not args:
        print('Usage: python scripts\\ask.py "Your question" [--json] [--no-research]')
        sys.exit(1)
    result = run(" ".join(args), research_enabled="--no-research" not in sys.argv)
    if "--json" in sys.argv:
        print(result.model_dump_json(indent=2))
        return

    status = "PASSED audit" if result.passed else "UNRESOLVED issues remain"
    print(f"\n=== ANSWER ({status}) ===\n{result.final.answer}\n")
    print(f"Confidence: {result.final.confidence}")
    if result.evidence:
        print(f"\nSearched: {'; '.join(result.queries)}")
        print("Sources:")
        for e in result.evidence:
            print(f"   [{e.id}] {e.title[:70]}  {e.url}")
    statuses = [c.status for c in result.final.claims]
    if statuses:
        counts = {s: statuses.count(s) for s in dict.fromkeys(statuses)}
        print("Claims: " + ", ".join(f"{n} {s}" for s, n in counts.items()))
    for i, a in enumerate(result.audits, 1):
        print(f"\nAudit {i}: {a.verdict.upper()}  {a.summary}")
        for issue in a.issues:
            print(f"   - [{issue.severity}] {issue.problem}")
    if result.final.rebuttals:
        print("\nChief rebuttals:")
        for r in result.final.rebuttals:
            print(f"   - {r}")
    print(f"\nRevisions: {result.revisions}   Downgraded claims: {result.downgraded_claims}")
    print(f"Cost: ${result.cost_usd:.5f}   Time: {result.latency_s}s   Ledger run: {result.run_id}")


if __name__ == "__main__":
    main()
