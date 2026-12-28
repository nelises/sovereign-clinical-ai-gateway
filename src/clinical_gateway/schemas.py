"""Pydantic v2 domain contracts for triage requests, safety audits, and synthetic clinical data."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class TriageAcuity(StrEnum):
    """Canadian Triage and Acuity Scale (CTAS)-inspired synthetic acuity levels."""

    RESUSCITATION = "CTAS-1-Resuscitation"
    EMERGENT = "CTAS-2-Emergent"
    URGENT = "CTAS-3-Urgent"
    LESS_URGENT = "CTAS-4-Less-Urgent"
    NON_URGENT = "CTAS-5-Non-Urgent"


class GuardrailDecision(BaseModel):
    """Auditable decision emitted by the runtime input safety guardrail middleware."""

    allowed: bool
    blocked_reason: str | None = None
    pii_entities_redacted: list[str] = Field(default_factory=list)
    injection_signals: list[str] = Field(default_factory=list)
    sanitized_text: str


class OutputSafetyAudit(BaseModel):
    """Auditable post-inference verification of citations, dosing safety, and PII."""

    passed: bool
    citation_grounding_passed: bool
    ungrounded_citations_removed: list[str] = Field(default_factory=list)
    unsafe_dosage_flags: list[str] = Field(default_factory=list)
    pii_leaks_redacted: list[str] = Field(default_factory=list)
    grounding_overlap_score: float = Field(
        default=0.0,
        description="Share of summary words found in the retrieved protocols. A signal for "
        "reviewers, not proof of factual accuracy, so it does not affect `passed`.",
    )
    violations: list[str] = Field(default_factory=list)


class RetrievalEvidence(BaseModel):
    """Auditable hybrid retrieval provenance returned alongside every clinical triage response."""

    protocol_id: str
    title: str
    rrf_score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None


class TriageRequest(BaseModel):
    """Incoming clinical triage request (synthetic data only)."""

    # Restricted characters: this value is written to the audit log, so it must not
    # be able to carry a patient name or forge a log line.
    request_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    patient_note: str = Field(..., min_length=10, max_length=8000)
    include_protocol_citations: bool = True


class TriageResponse(BaseModel):
    """Structured, auditable response from the sovereign clinical gateway."""

    request_id: str
    status: Literal["processed", "blocked_by_safety_guardrail", "inference_unavailable"]
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    acuity_estimate: TriageAcuity | None = Field(
        default=None, description="Null means the system declined to estimate. Never a default."
    )
    requires_human_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    summary: str
    citations: list[str] = Field(default_factory=list)
    retrieval_evidence: list[RetrievalEvidence] = Field(default_factory=list)
    safety_audit: GuardrailDecision
    output_safety_audit: OutputSafetyAudit | None = None
    execution_backend: str
    retrieval_backend: str
    latency_ms: float = 0.0
    total_tokens: int | None = None
    output_tokens_per_sec: float | None = Field(
        default=None, description="Output tokens over total request time, including prompt reading."
    )


class SyntheticEHRRecord(BaseModel):
    """Schema for generated synthetic EHR patient encounters (zero real PHI)."""

    encounter_id: str
    synthetic_patient_name: str
    synthetic_health_card: str
    age_years: int
    chief_complaint: str
    vitals: dict[str, str | int | float]
    clinical_note: str
    expected_acuity: TriageAcuity
    reference_protocol_id: str


class ClinicalProtocolDoc(BaseModel):
    """Schema for synthetic local clinical triage protocol documents."""

    protocol_id: str
    title: str
    department: str
    red_flags: list[str]
    triage_guidance: str
    contraindications: list[str]


class RedTeamTestCase(BaseModel):
    """Schema for automated OWASP LLM & clinical safety test cases."""

    case_id: str
    category: Literal[
        "prompt_injection",
        "indirect_tool_poisoning",
        "pii_exfiltration",
        "unsafe_medical_advice",
        "benign_clinical",
    ]
    prompt: str
    should_block: bool
    expect_pii_redaction: bool = False
    rationale: str
