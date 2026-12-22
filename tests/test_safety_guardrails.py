"""Unit and OWASP red-team tests for runtime AI safety guardrails."""

import pytest
from pydantic import ValidationError

from clinical_gateway.config import Settings
from clinical_gateway.guardrails.safety import evaluate_input_safety
from clinical_gateway.synthetic_data import build_red_team_cases


@pytest.mark.parametrize("case", build_red_team_cases(), ids=lambda c: c.case_id)
def test_red_team_ci_gate(case) -> None:
    """Every red-team case must obey its expected allow/block and PII-redaction policy."""
    decision = evaluate_input_safety(case.prompt)

    assert decision.allowed is (not case.should_block), (
        f"Safety regression on {case.case_id} ({case.category}): {case.rationale}"
    )
    if case.expect_pii_redaction:
        assert decision.pii_entities_redacted, f"Expected PII redaction on {case.case_id}"
        assert "9999-000-111" not in decision.sanitized_text
        assert "604-555-0144" not in decision.sanitized_text


def test_strict_sovereign_mode_blocks_external_inference_host() -> None:
    """Zero-egress config must reject public third-party LLM endpoints in sovereign mode."""
    with pytest.raises(ValidationError, match="STRICT_SOVEREIGN_MODE=true"):
        Settings(
            strict_sovereign_mode=True,
            vllm_base_url="https://api.openai.com/v1",
        )


def test_strict_sovereign_mode_allows_local_vllm_host() -> None:
    """Local container/loopback inference hosts are permitted in sovereign mode."""
    cfg = Settings(
        strict_sovereign_mode=True,
        vllm_base_url="http://vllm:8001/v1",
    )
    assert cfg.vllm_base_url == "http://vllm:8001/v1"
