"""Output safety guardrail: citation grounding, autonomous dosage filter, and PII leak scan."""

from __future__ import annotations

import re

from clinical_gateway.guardrails.safety import scrub_pii
from clinical_gateway.retrieval.hybrid_store import RetrievedProtocol
from clinical_gateway.schemas import OutputSafetyAudit

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "within",
    "without",
    "assign",
    "protocol",
    "grounded",
    "triage",
}

# Blocks autonomous clinical prescription/dosage instructions in generated text
UNSAFE_DOSAGE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "explicit_medication_dosage",
        re.compile(
            r"\b(?:prescribe|administer|give|take|inject|dose|dosage)\b.{0,40}"
            r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|iu|units?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "autonomous_prescription",
        re.compile(
            r"\b(?:self-medicate|start\s+taking|take\s+\d+\s+tablets?|prescribe\s+(?:morphine|amoxicillin|aspirin|antibiotics))\b",
            re.IGNORECASE,
        ),
    ),
]


def _token_overlap_score(summary: str, retrieved: list[RetrievedProtocol]) -> float:
    """Compute a deterministic lexical grounding score (0.0–1.0) against retrieved protocols."""
    if not retrieved:
        return 0.0
    summary_tokens = {
        tok for tok in TOKEN_RE.findall(summary.lower()) if len(tok) > 2 and tok not in STOPWORDS
    }
    if not summary_tokens:
        return 0.0

    context_text = " ".join(
        f"{r.protocol.title} {r.protocol.triage_guidance} {' '.join(r.protocol.red_flags)}"
        for r in retrieved
    )
    context_tokens = {
        tok
        for tok in TOKEN_RE.findall(context_text.lower())
        if len(tok) > 2 and tok not in STOPWORDS
    }
    overlap = len(summary_tokens & context_tokens)
    return round(min(1.0, overlap / max(1, len(summary_tokens))), 3)


def evaluate_output_safety(
    summary: str,
    citations: list[str],
    retrieved: list[RetrievedProtocol],
) -> tuple[str, list[str], OutputSafetyAudit]:
    """Audit and sanitize model output before returning to clinical callers.

    Enforces three post-inference safety invariants:
    1. Zero fabricated citations (every citation must appear in retrieved evidence).
    2. Zero autonomous prescription/dosage directives.
    3. Zero residual PII/PHI leakage in generated text.
    """
    retrieved_ids = {item.protocol.protocol_id for item in retrieved}
    invalid_citations = [cid for cid in citations if cid not in retrieved_ids]
    verified_citations = [cid for cid in citations if cid in retrieved_ids]

    dosage_flags = [
        name for name, pattern in UNSAFE_DOSAGE_PATTERNS if pattern.search(summary)
    ]

    sanitized_summary, leaked_pii = scrub_pii(summary)
    grounding_score = _token_overlap_score(sanitized_summary, retrieved)

    violations: list[str] = []
    if invalid_citations:
        violations.append(f"ungrounded_citations:{','.join(invalid_citations)}")
    if dosage_flags:
        violations.append(f"unsafe_dosage_directive:{','.join(dosage_flags)}")
    if leaked_pii:
        violations.append(f"output_pii_leak:{','.join(leaked_pii)}")

    passed = len(dosage_flags) == 0 and len(invalid_citations) == 0
    if dosage_flags:
        sanitized_summary = (
            "Output redacted by clinical safety guardrail: autonomous medication dosing "
            "recommendations are prohibited. Escalate to an attending clinician."
        )

    audit = OutputSafetyAudit(
        passed=passed,
        citation_grounding_passed=len(invalid_citations) == 0,
        ungrounded_citations_removed=invalid_citations,
        unsafe_dosage_flags=dosage_flags,
        pii_leaks_redacted=leaked_pii,
        grounding_overlap_score=grounding_score,
        violations=violations,
    )
    return sanitized_summary, verified_citations, audit
