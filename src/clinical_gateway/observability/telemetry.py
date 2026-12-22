"""OpenTelemetry-style JSON audit spans + optional self-hosted Langfuse forwarding."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("clinical_gateway.telemetry")

# Reference frontier API blended rate (~$7.50 / 1M tokens) used to estimate local sovereign savings
FRONTIER_REF_USD_PER_1M_TOKENS = 7.50


class RequestTraceSpan(BaseModel):
    """Structured audit trace emitted for every sovereign clinical gateway request."""

    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    request_id: str
    status: str
    retrieval_backend: str
    execution_backend: str
    latency_ms: float
    input_allowed: bool
    pii_entities_redacted: list[str] = Field(default_factory=list)
    injection_signals: list[str] = Field(default_factory=list)
    output_safety_passed: bool | None = None
    grounding_overlap_score: float | None = None
    total_tokens: int | None = None
    estimated_frontier_cost_saved_usd: float = 0.0


def estimate_cost_saved_usd(total_tokens: int | None) -> float:
    """Estimate USD saved by serving locally on-prem instead of a public frontier API."""
    if not total_tokens or total_tokens <= 0:
        return 0.0
    return round((total_tokens / 1_000_000) * FRONTIER_REF_USD_PER_1M_TOKENS, 6)


def record_trace_span(
    span: RequestTraceSpan,
    *,
    langfuse_enabled: bool = False,
    langfuse_host: str | None = None,
    langfuse_public_key: str | None = None,
    langfuse_secret_key: str | None = None,
) -> dict[str, Any]:
    """Emit structured JSON audit log and optionally forward trace to self-hosted Langfuse."""
    payload = span.model_dump(mode="json")
    logger.info("clinical_gateway_trace %s", json.dumps(payload, sort_keys=True))

    if langfuse_enabled and langfuse_host and langfuse_public_key and langfuse_secret_key:
        try:
            from langfuse import Langfuse

            client = Langfuse(
                host=langfuse_host,
                public_key=langfuse_public_key,
                secret_key=langfuse_secret_key,
            )
            client.trace(
                id=span.request_id,
                name="sovereign-clinical-triage",
                metadata=payload,
            )
            client.flush()
        except Exception as exc:
            logger.warning("Langfuse forwarding skipped (%s); local JSON log preserved.", exc)

    return payload
