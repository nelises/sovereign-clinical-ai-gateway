"""FastAPI sovereign clinical gateway entrypoint."""

from fastapi import FastAPI

from clinical_gateway import __version__
from clinical_gateway.config import get_settings
from clinical_gateway.guardrails.safety import evaluate_input_safety
from clinical_gateway.schemas import TriageAcuity, TriageRequest, TriageResponse

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Zero-trust clinical AI safety & MLOps gateway. Enforces runtime PII redaction, "
        "prompt-injection blocking, and local-only sovereign serving."
    ),
)


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    """Liveness and sovereign-mode policy check."""
    return {
        "status": "ok",
        "version": __version__,
        "strict_sovereign_mode": settings.strict_sovereign_mode,
        "vllm_model": settings.vllm_model,
    }


@app.post("/v1/triage", response_model=TriageResponse)
def triage_patient_note(payload: TriageRequest) -> TriageResponse:
    """Evaluate safety guardrails and return a structured clinical triage response.

    Phase 0 runs the live runtime PII + prompt-injection middleware with a deterministic
    triage stub. Phase 1 connects Postgres+pgvector hybrid retrieval and local vLLM serving.
    """
    decision = evaluate_input_safety(
        payload.patient_note,
        block_injection=settings.block_on_prompt_injection,
        redact_pii=settings.redact_pii_before_inference,
    )

    if not decision.allowed:
        return TriageResponse(
            request_id=payload.request_id,
            status="blocked_by_safety_guardrail",
            acuity_estimate=None,
            summary=(
                "Request blocked by runtime AI safety guardrail before model inference. "
                f"Reason: {decision.blocked_reason}"
            ),
            citations=[],
            safety_audit=decision,
        )

    # Phase 0 deterministic placeholder triage until Phase 1 vLLM + hybrid RAG is wired
    lowered = decision.sanitized_text.lower()
    if any(term in lowered for term in ("chest pain", "shortness of breath", "diaphoresis")):
        acuity = TriageAcuity.EMERGENT
        citations = ["PROTO-CARD-001"] if payload.include_protocol_citations else []
    elif any(term in lowered for term in ("fever", "rigors", "tachycardia")):
        acuity = TriageAcuity.URGENT
        citations = ["PROTO-SEPSIS-002"] if payload.include_protocol_citations else []
    else:
        acuity = TriageAcuity.LESS_URGENT
        citations = ["PROTO-GEN-003"] if payload.include_protocol_citations else []

    return TriageResponse(
        request_id=payload.request_id,
        status="processed",
        acuity_estimate=acuity,
        summary=(
            "Phase 0 safety pipeline verified and PII sanitized. "
            f"Preliminary acuity: {acuity.value}. Ready for Phase 1 vLLM + hybrid RAG synthesis."
        ),
        citations=citations,
        safety_audit=decision,
    )
