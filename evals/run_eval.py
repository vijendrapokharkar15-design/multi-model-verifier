"""Run the evaluation from the project folder.

Examples
  python evals\\run_eval.py --limit 3                      quick trial on 3 questions
  python evals\\run_eval.py                                all 40 questions, all modes
  python evals\\run_eval.py --modes single,audited         skip the search mode
  python evals\\run_eval.py --resume evals\\results\\20261205-1800   continue a stopped run
  python evals\\run_eval.py --summarize evals\\results\\20261205-1800  rebuild the summary only
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.gateway import Gateway  # noqa: E402
from evals.harness import (EVAL_DIR, MODES, evaluate, judge_answer, load_questions,  # noqa: E402
                           run_mode, summarize)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate single model vs audited vs full pipeline")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--modes", default=",".join(MODES), help="comma separated: single,audited,full")
    p.add_argument("--categories", help="comma separated, e.g. math,false_premise")
    p.add_argument("--delay", type=float, default=0.0, help="seconds to wait between runs")
    p.add_argument("--resume", help="results folder to continue")
    p.add_argument("--summarize", help="results folder to summarise without running anything")
    args = p.parse_args()

    if args.summarize:
        summary_dir = Path(args.summarize)
        summarize(summary_dir / "raw.jsonl")
        print((summary_dir / "summary.md").read_text(encoding="utf-8"))
        return

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        sys.exit(f"Unknown mode(s): {bad}. Choose from {MODES}")
    categories = args.categories.split(",") if args.categories else None
    questions = load_questions(limit=args.limit, categories=categories)

    out_dir = Path(args.resume) if args.resume else EVAL_DIR / "results" / datetime.now().strftime("%Y%m%d-%H%M")
    raw_path = out_dir / "raw.jsonl"
    print(f"{len(questions)} questions x {len(modes)} modes -> {raw_path}\n")

    pipeline_gw = Gateway()  # chief, researcher, auditor
    judge_gw = Gateway()     # separate, so judge cost is not counted against the modes

    evaluate(
        questions, modes, raw_path,
        mode_fn=lambda mode, question: run_mode(mode, question, pipeline_gw),
        judge_fn=lambda q, answer: judge_answer(judge_gw, q, answer),
        delay_s=args.delay,
    )
    summarize(raw_path)
    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"Pipeline cost: ${pipeline_gw.total_cost:.4f}   Judge cost: ${judge_gw.total_cost:.4f}")
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
