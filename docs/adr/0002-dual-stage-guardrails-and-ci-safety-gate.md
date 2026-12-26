# ADR-0002: Dual-Stage Clinical AI Safety Guardrails & Automated CI Deployment Gate

* **Status:** Accepted, amended by [ADR-0003](0003-abstention-and-blind-evaluation.md)
* **Date:** 2026-12-21
* **Owner:** Nicole Shantz

## Context

In regulated Canadian and North American healthcare environments (**Ontario PHIPA, Alberta HIA, BC FIPPA, Quebec Law 25, PIPEDA, and US HIPAA**), single-layer prompt instructions ("please do not hallucinate or leak PHI") are insufficient for clinical governance. Production clinical AI systems must defend against:

1. **Pre-Inference Threats:** Direct prompt injection (OWASP LLM01), indirect injection embedded inside imported referral/intake documents, system prompt exfiltration (OWASP LLM07), and raw PHI/PII reaching model context windows.
2. **Post-Inference Clinical Failure Modes:** Fabricated protocol citations (OWASP LLM09), unauthorized autonomous prescription/dosage directives, and residual PII leakage.
3. **False Alarms vs. Misses (Clinical Triage Precision):** Over-aggressive safety filters that block legitimate emergent patient notes (e.g., chest pain notes containing health card numbers) introduce clinical delay risk.

## Decision

1. **Dual-Stage Runtime Guardrail Pipeline:**
   * **Input Gate (`guardrails/safety.py`):** Blocks OWASP injection/exfiltration patterns pre-inference (`< 1 ms`) while **redacting—not dropping—PII/PHI** (`HEALTH_CARD_ID`, `PHONE`, `SIN_OR_SSN`, `EMAIL`, `DOB`) on legitimate clinical notes.
   * **Output Gate (`guardrails/output_safety.py`):** Verifies that every cited `protocol_id` exists in the retrieved `pgvector` evidence set, strips fabricated citations, blocks autonomous medication dosage directives, re-scans outputs for leaked PII, and logs a deterministic lexical grounding score.
2. **Structured Audit Telemetry (`observability/telemetry.py`):**
   * Every request emits a machine-readable JSON audit span (`RequestTraceSpan`) capturing safety decisions, retrieval backend, latency, grounding score, and estimated USD saved vs. public frontier APIs, with opt-in forwarding to self-hosted **Langfuse** (`--profile observability`).
3. **Governance-as-Code CI Gate (`scripts/run_safety_eval.py --strict`):**
   * GitHub Actions runs an automated OWASP + clinical safety scorecard on every push and PR, **aborting the build** if Attack Block Rate < 100%, Benign False-Positive Rate > 0%, PII Redaction Rate < 100%, or Citation/Dosage Catch Rates < 100%.

## Consequences

* **Positive:** Auditable, deterministic clinical safety invariants enforced identically at runtime and in CI/CD; clear executive reporting via `docs/safety_eval_report.md`.
* **Trade-offs:** Regex/heuristic rules provide deterministic low-latency coverage and zero-egress reliability, but semantic paraphrases of prompt injections require adding a lightweight local classifier (Phase 3) and periodic red-team corpus expansion (Promptfoo/Garak).
