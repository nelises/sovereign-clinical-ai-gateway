"""Run the offline safety scorecard. Exits 1 if the gate fails."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clinical_gateway.evals.runner import render_markdown_report, run_safety_scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("docs/safety_eval_report.md"))
    args = parser.parse_args()

    card = run_safety_scorecard()
    markdown = render_markdown_report(card)
    args.report.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if card.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
