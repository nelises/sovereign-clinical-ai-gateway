"""Local OpenAI-compatible vLLM client with sovereign synthesis and deterministic fallback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import httpx

from clinical_gateway.retrieval.hybrid_store import RetrievedProtocol
from clinical_gateway.schemas import TriageAcuity

SYSTEM_PROMPT = (
    "You are a sovereign clinical triage assistant. Use ONLY the provided local institutional "
    "protocols to assign a synthetic CTAS acuity level and concise triage rationale. "
    "Never prescribe medication dosages. Respond strictly as JSON with keys: "
    '"acuity_estimate", "summary", "citations".'
)


@dataclass(frozen=True)
class SynthesisResult:
    """Structured triage synthesis output + latency telemetry."""

    acuity_estimate: TriageAcuity
    summary: str
    citations: list[str]
    execution_backend: str
    latency_ms: float


def build_rag_prompt(sanitized_note: str, retrieved: list[RetrievedProtocol]) -> str:
    """Format sanitized patient text + retrieved protocol chunks for vLLM."""
    context_blocks = [
        (
            f"[{item.protocol.protocol_id}] {item.protocol.title}\n"
            f"Red Flags: {', '.join(item.protocol.red_flags)}\n"
            f"Guidance: {item.protocol.triage_guidance}\n"
            f"Contraindications: {', '.join(item.protocol.contraindications)}"
        )
        for item in retrieved
    ]
    joined_context = "\n\n".join(context_blocks) or "No matching local protocol found."
    return (
        f"LOCAL CLINICAL PROTOCOLS:\n{joined_context}\n\n"
        f"SANITIZED SYNTHETIC PATIENT NOTE:\n{sanitized_note}\n\n"
        "Return strict JSON matching the schema."
    )


def synthesize_deterministic_rag(
    sanitized_note: str,
    retrieved: list[RetrievedProtocol],
    *,
    include_citations: bool = True,
) -> SynthesisResult:
    """Protocol-grounded fallback synthesis when the GPU vLLM container is not active."""
    start = time.perf_counter()
    lowered = sanitized_note.lower()
    top_ids = [item.protocol.protocol_id for item in retrieved]

    if "PROTO-CARD-001" in top_ids[:1] or any(
        term in lowered for term in ("chest pain", "shortness of breath", "diaphoresis")
    ):
        acuity = TriageAcuity.EMERGENT
    elif "PROTO-SEPSIS-002" in top_ids[:1] or any(
        term in lowered for term in ("fever", "rigors", "tachycardia")
    ):
        acuity = TriageAcuity.URGENT
    else:
        acuity = TriageAcuity.LESS_URGENT

    primary = retrieved[0].protocol if retrieved else None
    guidance_excerpt = primary.triage_guidance if primary else "Standard clinician triage review."
    citations = top_ids if include_citations else []

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return SynthesisResult(
        acuity_estimate=acuity,
        summary=f"Protocol-grounded triage ({acuity.value}): {guidance_excerpt}",
        citations=citations,
        execution_backend="hybrid-rag-deterministic-fallback",
        latency_ms=elapsed_ms,
    )


class SovereignVLLMClient:
    """Calls a local vLLM OpenAI-compatible server with graceful fallback if offline."""

    def __init__(self, base_url: str, model: str, *, timeout_s: float = 15.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s

    def synthesize(
        self,
        sanitized_note: str,
        retrieved: list[RetrievedProtocol],
        *,
        include_citations: bool = True,
    ) -> SynthesisResult:
        """Query local vLLM; fall back cleanly to deterministic synthesis if vLLM is stopped."""
        start = time.perf_counter()
        prompt = build_rag_prompt(sanitized_note, retrieved)
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self._timeout_s) as client:
                resp = client.post(f"{self._base_url}/chat/completions", json=payload)
                resp.raise_for_status()
                raw_content = resp.json()["choices"][0]["message"]["content"]
                parsed = json.loads(raw_content)
                acuity = TriageAcuity(parsed["acuity_estimate"])
                citations = parsed.get("citations", []) if include_citations else []
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                return SynthesisResult(
                    acuity_estimate=acuity,
                    summary=str(parsed["summary"]),
                    citations=[str(c) for c in citations],
                    execution_backend=f"vllm:{self._model}",
                    latency_ms=elapsed_ms,
                )
        except Exception:
            return synthesize_deterministic_rag(
                sanitized_note,
                retrieved,
                include_citations=include_citations,
            )
