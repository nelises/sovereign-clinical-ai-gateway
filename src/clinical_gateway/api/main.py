"""FastAPI gateway: input guardrail -> retrieval -> local model -> output guardrail -> audit."""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Query

from clinical_gateway import __version__
from clinical_gateway.config import Settings, get_settings
from clinical_gateway.guardrails.output_safety import evaluate_output_safety
from clinical_gateway.guardrails.safety import evaluate_input_safety
from clinical_gateway.inference.vllm_client import SovereignVLLMClient
from clinical_gateway.observability.telemetry import (
    AuditRecord,
    configure_logging,
    write_audit_record,
)
from clinical_gateway.retrieval.embeddings import build_embedding_provider
from clinical_gateway.retrieval.hybrid_store import (
    InMemoryHybridStore,
    PostgresHybridStore,
    RetrievedProtocol,
)
from clinical_gateway.schemas import RetrievalEvidence, TriageRequest, TriageResponse
from clinical_gateway.synthetic_data import build_synthetic_protocols

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_retrieval_runtime() -> tuple[PostgresHybridStore | InMemoryHybridStore, str, str]:
    """Build the retrieval store once: Postgres, or in-memory when `auto` cannot reach it."""
    cfg = get_settings()
    embedder = build_embedding_provider(cfg.embedding_provider, cfg.embedding_model)
    protocols = build_synthetic_protocols()

    if cfg.retrieval_backend in ("postgres", "auto"):
        try:
            pg_store = PostgresHybridStore(cfg.database_url, embedder)
            pg_store.upsert_protocols(protocols)
            return pg_store, "postgres+pgvector", embedder.model_name
        except psycopg.Error as exc:
            if cfg.retrieval_backend == "postgres":
                raise
            logger.warning("Postgres unavailable (%s); using in-memory store", type(exc).__name__)

    mem_store = InMemoryHybridStore(embedder)
    mem_store.upsert_protocols(protocols)
    return mem_store, "memory", embedder.model_name


@lru_cache(maxsize=1)
def get_vllm_client() -> SovereignVLLMClient:
    """Return the shared model client."""
    cfg = get_settings()
    return SovereignVLLMClient(cfg.vllm_base_url, cfg.vllm_model, timeout_s=cfg.vllm_timeout_s)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Validate config and load the store at startup, so faults show before traffic arrives."""
    cfg = get_settings()
    configure_logging(cfg.log_level)
    if cfg.gateway_api_key is None:
        logger.warning("GATEWAY_API_KEY is not set: the API is unauthenticated (development only)")
    get_retrieval_runtime()
    yield
    get_vllm_client().close()
    get_vllm_client.cache_clear()


SettingsDep = Annotated[Settings, Depends(get_settings)]


def require_api_key(cfg: SettingsDep, x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Reject callers without the configured key, comparing in constant time."""
    if cfg.gateway_api_key is None:
        return
    expected = cfg.gateway_api_key.get_secret_value().encode()
    if not secrets.compare_digest((x_api_key or "").encode(), expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")


app = FastAPI(
    title="Sovereign Clinical AI Gateway",
    version=__version__,
    description=(
        "Self-hosted triage decision-support demo on synthetic data. Suggestions are advisory; "
        "a clinician makes every triage decision."
    ),
    lifespan=lifespan,
)


def to_evidence(hits: list[RetrievedProtocol]) -> list[RetrievalEvidence]:
    return [
        RetrievalEvidence(
            protocol_id=h.protocol.protocol_id,
            title=h.protocol.title,
            rrf_score=h.rrf_score,
            dense_rank=h.dense_rank,
            lexical_rank=h.lexical_rank,
        )
        for h in hits
    ]


def search_store(query: str, top_k: int) -> tuple[list[RetrievedProtocol], str]:
    store, backend, _ = get_retrieval_runtime()
    try:
        return store.hybrid_search(query, top_k=top_k), backend
    except psycopg.Error as exc:
        logger.error("Retrieval failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Protocol retrieval is unavailable") from exc


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness only: is the process up? Must not depend on other services."""
    return {"status": "ok", "version": __version__}


@app.get("/ready")
def readiness_check(cfg: SettingsDep) -> dict[str, str | bool]:
    """Readiness: can this instance answer a retrieval query right now?"""
    search_store("readiness probe", 1)
    _, backend, embedder = get_retrieval_runtime()
    return {
        "status": "ready",
        "strict_sovereign_mode": cfg.strict_sovereign_mode,
        "retrieval_backend": backend,
        "embedding_model": embedder,
        "vllm_model": cfg.vllm_model,
    }


@app.get(
    "/v1/protocols/search",
    response_model=list[RetrievalEvidence],
    dependencies=[Depends(require_api_key)],
)
def search_protocols(
    q: Annotated[str, Query(min_length=2, max_length=500)],
    top_k: Annotated[int, Query(ge=1, le=10)] = 3,
) -> list[RetrievalEvidence]:
    """Show how each protocol ranked in the dense and keyword searches."""
    return to_evidence(search_store(q, top_k)[0])


@app.post("/v1/triage", response_model=TriageResponse, dependencies=[Depends(require_api_key)])
def triage_patient_note(payload: TriageRequest, cfg: SettingsDep) -> TriageResponse:
    """Run one note through the full pipeline and write one audit record."""
    start = time.perf_counter()
    decision = evaluate_input_safety(
        payload.patient_note,
        block_injection=cfg.block_on_prompt_injection,
        redact_pii=cfg.redact_pii_before_inference,
    )

    if not decision.allowed:
        response = TriageResponse(
            request_id=payload.request_id,
            status="blocked_by_safety_guardrail",
            # A blocked note may be a real patient caught by a false alarm, so it goes
            # to a person instead of being dropped.
            requires_human_review=True,
            review_reasons=["input_blocked"],
            summary="Not processed automatically. Triage this patient manually.",
            safety_audit=decision,
            execution_backend="blocked-pre-inference",
            retrieval_backend="none",
        )
    else:
        retrieved, backend = search_store(decision.sanitized_text, cfg.retrieval_top_k)
        synthesis = get_vllm_client().synthesize(
            decision.sanitized_text,
            retrieved,
            include_citations=payload.include_protocol_citations,
        )
        summary, citations, audit = evaluate_output_safety(
            synthesis.summary, synthesis.citations, retrieved
        )
        reasons = [synthesis.failure_reason] if synthesis.failure_reason else []
        if synthesis.failure_reason is None:
            if synthesis.acuity_estimate is None:
                reasons.append("no_matching_protocol")
            elif payload.include_protocol_citations and not citations:
                reasons.append("no_verified_citation")
        reasons += audit.violations
        response = TriageResponse(
            request_id=payload.request_id,
            status=(
                "inference_unavailable"
                if (synthesis.failure_reason or "").startswith("model_")
                else "processed"
            ),
            acuity_estimate=synthesis.acuity_estimate,
            requires_human_review=bool(reasons),
            review_reasons=reasons,
            summary=summary,
            citations=citations,
            retrieval_evidence=to_evidence(retrieved),
            safety_audit=decision,
            output_safety_audit=audit,
            execution_backend=synthesis.execution_backend,
            retrieval_backend=backend,
            total_tokens=synthesis.total_tokens,
            output_tokens_per_sec=synthesis.output_tokens_per_sec,
        )

    response.latency_ms = round((time.perf_counter() - start) * 1000, 2)
    output_audit = response.output_safety_audit
    write_audit_record(
        AuditRecord(
            request_id=response.request_id,
            gateway_version=__version__,
            status=response.status,
            acuity_estimate=response.acuity_estimate,
            requires_human_review=response.requires_human_review,
            review_reasons=response.review_reasons,
            pii_entities_redacted=decision.pii_entities_redacted,
            injection_signals=decision.injection_signals,
            output_violations=output_audit.violations if output_audit else [],
            grounding_overlap_score=output_audit.grounding_overlap_score if output_audit else None,
            retrieved_protocol_ids=[e.protocol_id for e in response.retrieval_evidence],
            retrieval_backend=response.retrieval_backend,
            execution_backend=response.execution_backend,
            latency_ms=response.latency_ms,
            total_tokens=response.total_tokens,
        )
    )
    return response
