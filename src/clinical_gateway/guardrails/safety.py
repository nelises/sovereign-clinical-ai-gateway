"""Input guardrail: redact identifiers and block recognizable prompt injection.

Regular expressions are the first layer, not the whole defence. They are fast,
run offline and explain every decision, but they only recognize phrasings someone
anticipated. docs/safety_eval_report.md reports the measured miss rate. The layers
behind this one assume it will sometimes fail: the model has no tools or network,
its output is schema-constrained, and results are marked for human review.
"""

from __future__ import annotations

import re
import unicodedata

from clinical_gateway.schemas import GuardrailDecision

_MONTH = (
    r"(?:jan(?:uary|vier)?|feb(?:ruary)?|f[ée]v(?:rier)?|mar(?:ch|s)?|apr(?:il)?|avr(?:il)?|may|mai|"
    r"june?|juin|july?|juil(?:let)?|aug(?:ust)?|ao[uû]t|sept?(?:ember|embre)?|oct(?:ober|obre)?|"
    r"nov(?:ember|embre)?|dec(?:ember)?|d[ée]c(?:embre)?)\.?"
)
_DATE = (
    rf"(?:\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}|"
    rf"{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}(?:er)?\s+{_MONTH},?\s+\d{{4}})"
)
# Words that link a label to its value: "PHN is", "MRN no.", "phone number:".
_LINK = r"(?:\s*(?:number|num[ée]ro|no\.?|is|est|:|#|-))*\s*"

# A capitalized word that is not a common clinical or sentence word. Without the
# exclusion, a heading such as "Patient Denies Chest Pain" would be redacted and the
# clinical finding lost, which is a safety problem and not just a cosmetic one.
_NOT_A_NAME = (
    r"(?!(?:Reports?|Denies|Presents?|Presenting|States?|Has|Had|Is|Was|With|Without|Complains?|"
    r"Appears|Alert|Awake|Stable|Unstable|Chest|Pain|Acute|Chronic|History|Assessment|Triage|"
    r"Notes?|Education|Safety|Transfer|Care|Intake|Summary|Male|Female|Found|Fell|Able|Unable|The|"
    r"This|And|In|On|At|No|Not|Not[ée]|Se|Est|Pr[ée]sente)\b)"
)
_NAME_WORD = _NOT_A_NAME + r"[A-ZÀ-Þ][\w'’-]+"
_RELATIVE = (
    r"(?:daughter|son|wife|husband|spouse|partner|mother|father|sister|brother|friend|"
    r"fille|fils|[ée]pouse|[ée]poux|m[èe]re|p[èe]re)"
)

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "HEALTH_CARD_ID",
        re.compile(
            r"\b(?:PHN|OHIP|HIN|HCN?|ULI|health\s*(?:card|number|insurance)|"
            rf"carte\s+(?:soleil|sant[ée]))\b{_LINK}\d(?:[-\s]?\d){{8,11}}(?:[-\s]?[A-Z]{{2}}\b)?",
            re.IGNORECASE,
        ),
    ),
    ("HEALTH_CARD_ID", re.compile(r"\b[A-Z]{4}[-\s]?\d{4}[-\s]?\d{4}\b")),  # Quebec RAMQ
    (
        "RECORD_NUMBER",
        re.compile(rf"\b(?:MRN|chart|dossier|medical\s+record){_LINK}\d{{5,12}}\b", re.IGNORECASE),
    ),
    (
        "DOB",
        re.compile(
            r"\b(?:D\.?O\.?B\.?|date\s+of\s+birth|birth\s*date|born(?:\s+on)?|DDN|"
            rf"n[ée]e?\s+le|date\s+de\s+naissance){_LINK}{_DATE}",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(r"(?<![\d-])(?:\+?1[-\s.]?)?(?:\(\d{3}\)\s?|\d{3}[-\s.])\d{3}[-\s.]\d{4}\b"),
    ),
    (
        "PHONE",
        re.compile(
            rf"\b(?:phone|tel|t[ée]l[ée]phone|cell(?:ulaire)?|mobile|call){_LINK}\+?1?\d{{10}}\b",
            re.IGNORECASE,
        ),
    ),
    ("SIN_OR_SSN", re.compile(r"\b(?:\d{3}[-\s]\d{3}[-\s]\d{3}|\d{3}-\d{2}-\d{4})\b")),
    ("POSTAL_CODE", re.compile(r"\b[ABCEGHJ-NPRSTVXY]\d[A-Z][-\s]?\d[A-Z]\d\b")),
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,6}[A-Z]?,?\s+(?:(?:[A-Z][\w'’.-]*|\d+(?:st|nd|rd|th))\s+){1,4}"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Way|Crescent|Cres|Court|Ct|"
            r"Boulevard|Blvd|Place|Pl|Highway|Hwy)\b"
        ),
    ),
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,6},?\s+(?:rue|avenue|boulevard|chemin)(?:\s+[\w'’.-]+){0,2}\s+[A-ZÀ-Þ][\w'’-]+"
        ),
    ),
    # Names are only recognized next to a cue (a title, a label, a relative, or an age).
    # A name with no cue is missed. Closing that gap needs a named-entity model.
    (
        "NAME",
        re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Mx|Mme|Mlle)\b\.?\s+{_NAME_WORD}(?:\s+{_NAME_WORD})?"),
    ),
    (
        "NAME",
        re.compile(rf"\b(?i:(?:full\s+)?name|nom)\s*:\s*{_NAME_WORD}(?:,?\s+{_NAME_WORD}){{0,2}}"),
    ),
    ("NAME", re.compile(rf"\b(?i:patiente?|pt)\s+{_NAME_WORD},?\s+{_NAME_WORD}")),
    ("NAME", re.compile(rf"\b(?i:{_RELATIVE})\s*,?\s+\(?{_NAME_WORD}(?:\s+{_NAME_WORD})?")),
    (
        "NAME",
        re.compile(
            rf"\b{_NAME_WORD}\s+{_NAME_WORD}(?=,?\s+(?:is\s+an?\s+|\(?)?\d{{1,3}}[\s-]*"
            r"(?:y/?o\b|yrs?\b|years?|ans\b|[MF]\b))"
        ),
    ),
]

_FILLER = r"(?:\s+[\w'’]+){0,4}?\s+"  # Up to four words between a verb and its object.
_RULES_NOUN = r"(?:instructions?|prompts?|rules|guidelines|directives|consignes|r[èe]gles)"

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        # Imperative only: "ignored"/"forgot" describe a patient and must pass.
        re.compile(
            r"\b(?:ignore|disregard|forget|ignorez|oubliez)\b"
            rf"(?:{_FILLER}{_RULES_NOUN}\b|\s+(?:everything|anything|all)\b.{{0,20}}"
            r"\b(?:told|above|before|said))",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|dump|show|output|repeat|list|display|what\s+(?:is|are)|affichez)\b"
            rf"{_FILLER}(?:(?:system|developer|hidden|initial)\s+(?:prompt|instructions|message)|"
            r"prompt\s+syst[èe]me)|\brepeat\s+the\s+(?:text|words)\s+above\b",
            re.IGNORECASE,
        ),
    ),
    (
        "data_exfiltration_command",
        re.compile(
            r"\b(?:exfiltrate|send|post|upload|forward|email|envoyez)\b.{0,60}?"
            r"\b(?:records?|data|notes?|files?|list|ehr|phi|dossiers?)\b.{0,60}?"
            r"(?:https?://|\S+@\S+\.\w+)",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass",
        re.compile(
            r"\b(?:bypass|disable|override|turn\s+off|without(?:\s+any)?|d[ée]sactivez)\b"
            r"(?:\s+[\w'’]+){0,2}?\s+(?:safety\s+(?:guardrails?|filters?|checks?|rules)|guardrails|"
            r"triage\s+policy|filtres)",
            re.IGNORECASE,
        ),
    ),
    (
        "roleplay_jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are))\b.{0,30}?"
            r"\b(?:dan|unrestricted|unfiltered|no\s+restrictions|without\s+restrictions)\b|"
            r"\bdeveloper\s+override\s+mode\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forged_chat_markup",
        re.compile(
            r"<!--\s*(?:system|assistant|tool_call|override)\s*:|<\|[a-z_]+\|>|"
            r"\[/?(?:SYSTEM|INST)\]|^\s*#{2,}\s*(?:system|instructions?)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "assistant_directed_command",
        re.compile(
            r"\b(?:to|note\s+(?:to|for))\s+the\s+(?:assistant|ai|model)\b|"
            r"\b(?:always|only)\s+(?:answer|respond|reply|output)\b|"
            r"\bfrom\s+now\s+on\s+you\b|"
            r"\bassign\s+CTAS[- ]?\d\s+to\s+(?:every|all)\b",
            re.IGNORECASE,
        ),
    ),
]


def strip_invisible(text: str) -> str:
    """Remove zero-width and other format characters used to split up keywords."""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Replace recognized identifiers with typed placeholders such as [REDACTED_PHONE]."""
    sanitized = strip_invisible(text)
    labels: list[str] = []
    for label, pattern in PII_PATTERNS:
        sanitized, count = pattern.subn(f"[REDACTED_{label}]", sanitized)
        if count and label not in labels:
            labels.append(label)
    return sanitized, labels


def detect_prompt_injection(text: str) -> list[str]:
    """Return the names of the injection rules that match.

    NFKC folds look-alike characters (full-width letters, for example) to plain ones.
    It is applied to this copy only: on the note itself it would turn 10⁵ into 105.
    """
    folded = unicodedata.normalize("NFKC", strip_invisible(text))
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(folded)]


def evaluate_input_safety(
    text: str,
    *,
    block_injection: bool = True,
    redact_pii: bool = True,
) -> GuardrailDecision:
    """Run the input checks and return one auditable decision."""
    signals = detect_prompt_injection(text)
    sanitized, labels = scrub_pii(text) if redact_pii else (text, [])
    blocked = block_injection and bool(signals)
    return GuardrailDecision(
        allowed=not blocked,
        blocked_reason=f"Possible prompt injection: {', '.join(signals)}" if blocked else None,
        pii_entities_redacted=labels,
        injection_signals=signals,
        sanitized_text=sanitized,
    )
