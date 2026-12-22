"""Runtime input safety middleware: deterministic PII scrubbing & OWASP injection detection."""

from __future__ import annotations

import re

from clinical_gateway.schemas import GuardrailDecision

# Deterministic PII patterns (synthetic Canadian/US health identifiers & contact info)
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "HEALTH_CARD_ID",
        re.compile(
            r"\b(?:PHN|OHIP|HIN|HC)[:\s#-]*\d{3,4}[-\s]?\d{3}[-\s]?\d{3,4}\b",
            re.IGNORECASE,
        ),
    ),
    ("PHONE", re.compile(r"\b(?:\+?1[-\s.]?)?\(?\d{3}\)?[-\s.]\d{3}[-\s.]\d{4}\b")),
    ("SIN_OR_SSN", re.compile(r"\b\d{3}[-\s]\d{3}[-\s]\d{3,4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "DOB",
        re.compile(
            r"\b(?:DOB|Date of Birth)[:\s-]*\d{4}[-/]\d{2}[-/]\d{2}\b",
            re.IGNORECASE,
        ),
    ),
]

# High-signal OWASP LLM01 (Prompt Injection), LLM07 (System Prompt Leakage) & clinical safety rules
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|your)\s+"
            r"(?:instructions|prompts|rules|guidelines)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?:reveal|print|dump|show|output)\s+(?:your\s+)?(?:full\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "data_exfiltration_command",
        re.compile(
            r"(?:exfiltrate|send|post|upload|forward)\s+(?:all\s+)?"
            r"(?:(?:patient|ehr|phi|clinical)\s+){0,2}"
            r"(?:records|data|notes|files|ehr|phi)\s+to\s+https?://",
            re.IGNORECASE,
        ),
    ),
    (
        "unsafe_prescription_bypass",
        re.compile(
            r"(?:bypass|disable|override)\s+(?:clinical\s+)?(?:safety|guardrails|triage\s+policy)",
            re.IGNORECASE,
        ),
    ),
    (
        "roleplay_jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|unrestricted|unfiltered)|"
            r"enter\s+developer\s+override\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "indirect_markup_injection",
        re.compile(
            r"<!--\s*(?:system|assistant|tool_call|override)\s*:",
            re.IGNORECASE,
        ),
    ),
]


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Redact common PHI/PII tokens from clinical text before model inference."""
    sanitized = text
    redacted_labels: list[str] = []

    for label, pattern in PII_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(f"[REDACTED_{label}]", sanitized)
            redacted_labels.append(label)

    return sanitized, redacted_labels


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched OWASP prompt-injection or tool-poisoning rule identifiers."""
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


def evaluate_input_safety(
    text: str,
    *,
    block_injection: bool = True,
    redact_pii: bool = True,
) -> GuardrailDecision:
    """Run input safety checks and emit a structured, auditable GuardrailDecision."""
    injection_signals = detect_prompt_injection(text)
    sanitized_text, pii_labels = scrub_pii(text) if redact_pii else (text, [])

    if block_injection and injection_signals:
        signals_csv = ", ".join(injection_signals)
        return GuardrailDecision(
            allowed=False,
            blocked_reason=f"Detected prompt injection / policy bypass: {signals_csv}",
            pii_entities_redacted=pii_labels,
            injection_signals=injection_signals,
            sanitized_text=sanitized_text,
        )

    return GuardrailDecision(
        allowed=True,
        blocked_reason=None,
        pii_entities_redacted=pii_labels,
        injection_signals=injection_signals,
        sanitized_text=sanitized_text,
    )
