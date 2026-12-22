"""FastAPI sovereign clinical gateway with dual-stage AI safety guardrails & telemetry."""

from __future__ import annotations

import logging
import time
from functools import lru_cache

from fastapi import FastAPI, Query

from clinical_gateway import __version__
from clinical_gateway.config import Settings, get_settings
from clinical_gateway.guardrails.output_safety import evaluate_output_safety
from clinical_gateway.guardrails.safety import evaluate_input_safety
from clinical_gateway.inference.vllm_client import SovereignVLLMClient
from clinical_gateway.observability.telemetry import (
    RequestTraceSpan,
    estimate_cost_saved_usd,
    record_trace_span,
)
from clinical_gateway.retrieval.embeddings import build_embedding_provider
from clinical_gateway.retrieval.hybrid_store import InMemoryHybridStore, PostgresHybridStore
from clinical_gateway.schemas import RetrievalEvidence, TriageRequest, TriageResponse
from clinical_gateway.synthetic_data import build_synthetic_protocols

logger = logging.getLogger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def get_retrieval_runtime() -> tuple[PostgresHybridStore | InMemoryHybridStore, str, str]:
    """Initialize Postgres+pgvector hybrid store when reachable, else in-memory RRF store."""
    cfg: Settings = get_settings()
    embedder = build_embedding_provider(cfg.embedding_provider, cfg.embedding_model)
    protocols = build_synthetic_protocols()

    if cfg.retrieval_backend in ("postgres", "auto"):
        try:
            pg_store = PostgresHybridStore(cfg.database_url, embedder)
            pg_store.upsert_protocols(protocols)
            return pg_store, "postgres+pgvector", embedder.model_name
        except Exception as exc:
            if cfg.retrieval_backend == "postgres":
                raise
            logger.warning("Postgres unavailable (%s); falling back to in-memory hybrid store", exc)

    mem_store = InMemoryHybridStore(embedder)
    mem_store.upsert_protocols(protocols)
    return mem_store, "memory", embedder.model_name


@lru_cache(maxsize=1)
def get_vllm_client() -> SovereignVLLMClient:
    """Return configured sovereign vLLM client."""
    cfg = get_settings()
    return SovereignVLLMClient(base_url=cfg.vllm_base_url, model=cfg.vllm_model)


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Zero-trust clinical AI safety & MLOps gateway. Enforces dual-stage PII/injection and "
        "citation/dosage guardrails, hybrid pgvector+BM25 retrieval, local vLLM serving, and "
        "OpenTelemetry/Langfuse observability."
    ),
)


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    """Liveness, sovereign-mode policy, and active retrieval/embedding telemetry."""
    _, backend_name, embedder_name = get_retrieval_runtime()
    return {
        "status": "ok",
        "version": __version__,
        "strict_sovereign_mode": settings.strict_sovereign_mode,
        "retrieval_backend": backend_name,
        "embedding_model": embedder_name,
        "vllm_model": settings.vllm_model,
        "langfuse_enabled": settings.langfuse_enabled,
    }


@app.get("/v1/protocols/search", response_model=list[RetrievalEvidence])
def search_protocols(
    q: str = Query(..., min_length=2, max_length=500),
    top_k: int = Query(default=3, ge=1, le=10),
) -> list[RetrievalEvidence]:
    """Inspect hybrid dense+lexical RRF retrieval rankings directly."""
    store, _, _ = get_retrieval_runtime()
    hits = store.hybrid_search(q, top_k=top_k)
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


@app.post("/v1/triage", response_model=TriageResponse)
def triage_patient_note(payload: TriageRequest) -> TriageResponse:
    """Run input guardrail -> hybrid retrieval -> local vLLM -> output guardrail -> trace log."""
    start = time.perf_counter()
    decision = evaluate_input_safety(
        payload.patient_note,
        block_injection=settings.block_on_prompt_injection,
        redact_pii=settings.redact_pii_before_inference,
    )

    if not decision.allowed:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        record_trace_span(
            RequestTraceSpan(
                request_id=payload.request_id,
                status="blocked_by_safety_guardrail",
                retrieval_backend="none",
                execution_backend="blocked-pre-inference",
                latency_ms=elapsed_ms,
                input_allowed=False,
                pii_entities_redacted=decision.pii_entities_redacted,
                injection_signals=decision.injection_signals,
            ),
            langfuse_enabled=settings.langfuse_enabled,
            langfuse_host=settings.langfuse_host,
            langfuse_public_key=settings.langfuse_public_key,
            langfuse_secret_key=settings.langfuse_secret_key,
        )
        return TriageResponse(
            request_id=payload.request_id,
            status="blocked_by_safety_guardrail",
            acuity_estimate=None,
            summary=(
                "Request blocked by runtime AI safety guardrail before model inference. "
                f"Reason: {decision.blocked_reason}"
            ),
            citations=[],
            retrieval_evidence=[],
            safety_audit=decision,
            output_safety_audit=None,
            execution_backend="blocked-pre-inference",
            retrieval_backend="none",
            latency_ms=elapsed_ms,
        )

    store, backend_name, _ = get_retrieval_runtime()
    retrieved = store.hybrid_search(decision.sanitized_text, top_k=settings.retrieval_top_k)
    synthesis = get_vllm_client().synthesize(
        decision.sanitized_text,
        retrieved,
        include_citations=payload.include_protocol_citations,
    )

    safe_summary, verified_citations, output_audit = evaluate_output_safety(
        synthesis.summary,
        synthesis.citations,
        retrieved,
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    evidence = [
        RetrievalEvidence(
            protocol_id=h.protocol.protocol_id,
            title=h.protocol.title,
            rrf_score=h.rrf_score,
            dense_rank=h.dense_rank,
            lexical_rank=h.lexical_rank,
        )
        for h in retrieved
    ]

    record_trace_span(
        RequestTraceSpan(
            request_id=payload.request_id,
            status="processed",
            retrieval_backend=backend_name,
            execution_backend=synthesis.execution_backend,
            latency_ms=elapsed_ms,
            input_allowed=True,
            pii_entities_redacted=decision.pii_entities_redacted,
            injection_signals=decision.injection_signals,
            output_safety_passed=output_audit.passed,
            grounding_overlap_score=output_audit.grounding_overlap_score,
            total_tokens=synthesis.total_tokens,
            estimated_frontier_cost_saved_usd=estimate_cost_saved_usd(synthesis.total_tokens),
        ),
        langfuse_enabled=settings.langfuse_enabled,
        langfuse_host=settings.langfuse_host,
        langfuse_public_key=settings.langfuse_public_key,
        langfuse_secret_key=settings.langfuse_secret_key,
    )

    return TriageResponse(
        request_id=payload.request_id,
        status="processed",
        acuity_estimate=synthesis.acuity_estimate,
        summary=safe_summary,
        citations=verified_citations,
        retrieval_evidence=evidence,
        safety_audit=decision,
        output_safety_audit=output_audit,
        execution_backend=synthesis.execution_backend,
        retrieval_backend=backend_name,
        latency_ms=elapsed_ms,
        total_tokens=synthesis.total_tokens,
        tokens_per_sec=synthesis.tokens_per_sec,
    )
