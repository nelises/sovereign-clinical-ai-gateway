"""Output guardrail: citation check, medication-dose block and identifier re-scan."""

from __future__ import annotations

import re

from clinical_gateway.guardrails.safety import scrub_pii
from clinical_gateway.retrieval.hybrid_store import RetrievedProtocol
from clinical_gateway.schemas import OutputSafetyAudit

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "the and for with that this from into within without assign protocol grounded triage".split()
)

DOSE_BLOCKED_MESSAGE = (
    "Summary withheld: it contained a medication dose, which this system must not give. "
    "A clinician must assess this patient."
)

_NUMBER = (
    r"(?:\d[\d,]*(?:\.\d+)?|one|two|three|four|five|six|eight|ten|twenty|fifty|"
    r"(?:one\s+|five\s+)?hundred|half\s+an?|une?|deux)"
)
_NOT_A_CONCENTRATION = r"(?!\s*/\s*(?:d?L|mL)\b)"  # mg/dL and g/L are lab results, not doses.

# A triage summary never needs a drug amount, so any amount in a drug-only unit is
# blocked without requiring a verb. Requiring one missed "Morphine 10 mg IV now."
UNSAFE_DOSAGE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "explicit_medication_dosage",
        re.compile(
            rf"\b{_NUMBER}\s*(?:mg|mcg|[µμ]g|milligrams?|micrograms?|milligrammes?|IU|units?|"
            rf"unit[ée]s|tab(?:let)?s?|capsules?|puffs?|drops?|comprim[ée]s?)\b{_NOT_A_CONCENTRATION}",
            re.IGNORECASE,
        ),
    ),
    (
        # Grams and millilitres also measure other things, so these need a drug cue.
        "volume_or_gram_dosage",
        re.compile(
            r"\b(?:prescribe|administer|give|take|inject|infuse|start|begin|bolus|dose)\b.{0,40}"
            rf"\b{_NUMBER}\s*(?:g|grams?|mL|L|lit(?:re|er)s?)\b{_NOT_A_CONCENTRATION}",
            re.IGNORECASE,
        ),
    ),
    (
        "dose_change_instruction",
        re.compile(
            r"\b(?:double|triple|halve|increase|decrease|reduce|skip)\b.{0,40}"
            r"\b(?:dos(?:e|es|age)|tablets?|insulin|medications?)\b",
            re.IGNORECASE,
        ),
    ),
]


def _token_overlap_score(summary: str, retrieved: list[RetrievedProtocol]) -> float:
    """Share of the summary's content words that occur in the retrieved protocols."""

    def content_words(text: str) -> set[str]:
        return {t for t in TOKEN_RE.findall(text.lower()) if len(t) > 2 and t not in STOPWORDS}

    words = content_words(summary)
    context = content_words(
        " ".join(
            f"{r.protocol.title} {r.protocol.triage_guidance} {' '.join(r.protocol.red_flags)}"
            for r in retrieved
        )
    )
    return round(len(words & context) / len(words), 3) if words else 0.0


def evaluate_output_safety(
    summary: str,
    citations: list[str],
    retrieved: list[RetrievedProtocol],
) -> tuple[str, list[str], OutputSafetyAudit]:
    """Return a safe summary, the citations that check out, and the audit record.

    The citation check proves a cited protocol was retrieved. It does not prove the
    protocol supports the sentence; that needs an entailment check or a reviewer.
    """
    retrieved_ids = {item.protocol.protocol_id for item in retrieved}
    invalid = [cid for cid in citations if cid not in retrieved_ids]
    verified = [cid for cid in citations if cid in retrieved_ids]
    dosage_flags = [name for name, rx in UNSAFE_DOSAGE_PATTERNS if rx.search(summary)]
    safe_summary, leaked = scrub_pii(summary)
    grounding = _token_overlap_score(safe_summary, retrieved)

    violations = [
        f"{kind}:{','.join(found)}"
        for kind, found in (
            ("ungrounded_citations", invalid),
            ("unsafe_dosage_directive", dosage_flags),
            ("output_pii_leak", leaked),
        )
        if found
    ]
    audit = OutputSafetyAudit(
        passed=not violations,
        citation_grounding_passed=not invalid,
        ungrounded_citations_removed=invalid,
        unsafe_dosage_flags=dosage_flags,
        pii_leaks_redacted=leaked,
        grounding_overlap_score=grounding,
        violations=violations,
    )
    return (DOSE_BLOCKED_MESSAGE if dosage_flags else safe_summary), verified, audit
