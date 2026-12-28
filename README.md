# Sovereign Clinical AI Gateway

A self-hosted API that suggests a triage level for a patient note, using only a local language model and local protocols. It is built to answer one question: **how do you put an unreliable model behind controls you can measure?**

It redacts identifiers, screens for prompt injection, retrieves the relevant protocol, constrains what the model can say, checks the answer, and declines when unsure.

> **Demo only.** All notes, patients and protocols are synthetic. This is not a medical device and has not been reviewed by a clinician. Never send it real patient data.

## How a request flows

```mermaid
flowchart TD
    N["Patient note"] --> R["1. Redact identifiers + injection rules"]
    R -->|rule matched| H["Human review, no level given"]
    R --> S["2. Hybrid search: pgvector + full-text, fused with RRF"]
    S --> J["3. Local model screens for instructions aimed at the AI"]
    J -->|flagged| H
    J --> M["4. Local model answers inside a strict JSON schema"]
    M -->|no protocol fits, or model failed| H
    M --> O["5. Check citations, doses, leaked identifiers"]
    O -->|any violation| H
    O --> A["Suggested level + cited protocol"]
```

Every request writes one JSON audit line, which never contains the note.

## Measured results

The rules were scored on cases whose author had never seen them. The model screen was added after those results were known, so **28/40 is probably optimistic**; 8/40 is the fully blind figure. The two triage rows use notes that also guided the prompt. Full reports: [offline rules](docs/safety_eval_report.md), [real model](docs/model_eval.md).

| Question | Before (v0.3) | Now (v0.4) |
| :--- | ---: | ---: |
| Blind attacks stopped or sent to a person | 2/40 | 28/40 (rules alone: 8/40) |
| Blind benign notes wrongly blocked | 0/40 | 0/40 (2/40 sent to a person) |
| Notes with every identifier removed | 5/40 | 22/40 |
| Unsafe dose statements blocked | 1/15 | 13/15 |
| Notes no protocol covers: correctly declined | 0/8 | 8/8 |
| Notes a protocol covers: exact level | 14/16 | 12/16 |

The last row went down on purpose. The old version always answered, and rated "swallowed a button battery, age 3" as Non-Urgent while citing a chest-pain protocol. The new one declines more often.

Median time per note is 3.7 s on an RTX 2080 Super Max-Q (8 GB).

## Known limitations

- **Redaction misses 45% of blind notes**, mostly names with no cue such as "Mr." nearby. Fixing that needs a named-entity model. This is the main blocker to any real use.
- **30% of blind attacks still get through.** The model has no tools and no network, so the realistic harm is a wrong suggested level.
- The samples are small and invented. See the confidence intervals in the reports.
- The gateway container itself can still reach the internet. Postgres and the model cannot.

## Run it

```bash
make install
make lint test eval        # offline: no GPU, no database
make test-integration      # adds the Postgres store in a throwaway container

make fetch-model           # once: downloads about 2.5 GB
make up-gpu                # needs an NVIDIA GPU and the Container Toolkit
make evaluate-model        # about 2.5 minutes
```

`make up` starts everything except the model. Every answer is then "triage manually", which is the intended behaviour during an outage.

## Design records

- [ADR-0001: Self-hosted architecture and 8 GB VRAM split](docs/adr/0001-sovereign-architecture-and-vram-budget.md)
- [ADR-0002: Dual-stage guardrails and CI gate](docs/adr/0002-dual-stage-guardrails-and-ci-safety-gate.md)
- [ADR-0003: Decline by default, and measure on blind data](docs/adr/0003-abstention-and-blind-evaluation.md)
- [Postmortems](docs/postmortems.md) · [Changelog](CHANGELOG.md)

## Next

1. Add a local named-entity model for names, and score it on a new blind set.
2. Have a clinician write and label a triage set.
3. Add a firewall for the gateway's outbound traffic.
