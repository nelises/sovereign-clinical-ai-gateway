"""One structured JSON audit record per request, written to stdout."""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime

from pydantic import BaseModel, Field

audit_logger = logging.getLogger("clinical_gateway.audit")


def configure_logging(level: str = "INFO") -> None:
    """Attach handlers explicitly.

    Uvicorn configures only its own loggers. Without this, the root logger stays at
    WARNING and every INFO audit record is silently discarded.
    """
    logging.basicConfig(level=level.upper(), stream=sys.stderr)
    if not audit_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))  # One JSON object per line.
        audit_logger.addHandler(handler)
    # Independent of LOG_LEVEL, so quieting debug logs cannot turn off the audit trail.
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False


class AuditRecord(BaseModel):
    """What happened to a request. Never contains the note or the summary."""

    event: str = "triage_request"
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request_id: str
    gateway_version: str
    status: str
    acuity_estimate: str | None = None
    requires_human_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    pii_entities_redacted: list[str] = Field(default_factory=list)
    injection_signals: list[str] = Field(default_factory=list)
    output_violations: list[str] = Field(default_factory=list)
    grounding_overlap_score: float | None = None
    retrieved_protocol_ids: list[str] = Field(default_factory=list)
    retrieval_backend: str
    execution_backend: str
    latency_ms: float
    total_tokens: int | None = None


def write_audit_record(record: AuditRecord) -> None:
    """Emit the record as a single JSON line."""
    audit_logger.info(record.model_dump_json())
