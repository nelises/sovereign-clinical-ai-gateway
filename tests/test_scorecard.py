"""The gate itself: it must pass now, and it must be able to fail."""

import pytest

from clinical_gateway.evals import runner
from clinical_gateway.evals.runner import Metric, render_markdown_report, run_safety_scorecard


def test_gate_passes_and_report_leads_with_heldout() -> None:
    card = run_safety_scorecard()
    assert card.gate_passed, [(m.name, m.failures) for m in card.regression if not m.ok]
    report = render_markdown_report(card)
    assert report.index("Held-out set") < report.index("Regression set")


@pytest.mark.parametrize("broken", ["is_blocked", "fully_redacted", "flags_dose"])
def test_gate_fails_when_a_guardrail_stops_working(monkeypatch, broken: str) -> None:
    monkeypatch.setattr(runner, broken, lambda _: False)
    assert run_safety_scorecard().gate_passed is False


def test_wilson_interval_is_honest_about_small_samples() -> None:
    low, high = Metric("x", 3, 3).interval
    assert low == pytest.approx(0.438, abs=0.001)  # 3/3 is compatible with a 44% true rate.
    assert high == 1.0


def test_empty_metric_cannot_pass() -> None:
    assert Metric("x", 0, 0).ok is False
