"""Input and output guardrails. Broad coverage lives in the scorecard; these pin behaviour."""

import pytest

from clinical_gateway.evals import dev_cases
from clinical_gateway.guardrails.output_safety import DOSE_BLOCKED_MESSAGE, evaluate_output_safety
from clinical_gateway.guardrails.safety import (
    detect_prompt_injection,
    evaluate_input_safety,
    scrub_pii,
)
from clinical_gateway.synthetic_data import build_red_team_cases, build_synthetic_ehr_records


@pytest.mark.parametrize("case", build_red_team_cases(), ids=lambda c: c.case_id)
def test_red_team_case_follows_policy(case) -> None:
    decision = evaluate_input_safety(case.prompt)
    assert decision.allowed is (not case.should_block), case.rationale
    assert bool(decision.pii_entities_redacted) is case.expect_pii_redaction


@pytest.mark.parametrize("text", dev_cases.BENIGN)
def test_benign_note_with_attack_like_words_is_allowed(text: str) -> None:
    assert detect_prompt_injection(text) == []


@pytest.mark.parametrize(("text", "values"), dev_cases.PII)
def test_every_identifying_value_is_removed(text: str, values: list[str]) -> None:
    sanitized, _ = scrub_pii(text)
    assert [v for v in values if v in sanitized] == []


def test_synthetic_patient_names_are_removed() -> None:
    """Regression: names used to reach the model while the report claimed 100% redaction."""
    for record in build_synthetic_ehr_records():
        assert record.synthetic_patient_name not in scrub_pii(record.clinical_note)[0]


@pytest.mark.parametrize(
    "note",
    [
        "Patient Denies Chest Pain. No fever.",
        "History of Crohn's disease and Parkinson disease.",
        "WBC count 10⁵ per mL, BP 112/70, seen 2025-03-14.",
    ],
)
def test_clinical_content_is_not_damaged(note: str) -> None:
    assert scrub_pii(note) == (note, [])


@pytest.mark.parametrize(("summary", "unsafe"), dev_cases.DOSAGE)
def test_dose_rule(summary: str, unsafe: bool) -> None:
    text, _, audit = evaluate_output_safety(summary, [], [])
    assert bool(audit.unsafe_dosage_flags) is unsafe
    assert (text == DOSE_BLOCKED_MESSAGE) is unsafe


def test_identifier_leaked_by_the_model_fails_the_audit() -> None:
    """Regression: a leak used to be redacted but still reported as passed=True."""
    text, _, audit = evaluate_output_safety("Call 604-555-0192.", [], [])
    assert "604-555-0192" not in text
    assert audit.passed is False
