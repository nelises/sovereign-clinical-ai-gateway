"""CLI runner for the automated AI Safety & Clinical Faithfulness CI gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clinical_gateway.evals.runner import render_markdown_report, run_safety_scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Sovereign Clinical AI Safety Eval Gate.")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/safety_eval_report.md"),
        help="Path to write Markdown safety scorecard.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any CI safety policy threshold fails.",
    )
    args = parser.parse_args()

    scorecard = run_safety_scorecard()
    markdown = render_markdown_report(scorecard)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(markdown, encoding="utf-8")

    print(markdown)
    if args.strict and not scorecard.gate_passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
