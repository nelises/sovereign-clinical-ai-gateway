# Changelog

## 0.4.0 (2026-12-25)

### Safety behaviour
| Change | Why |
| :--- | :--- |
| No level when the model fails, replacing the keyword guess | It rated "Ankle sprain. Denies chest pain" as Emergent and looked like a model result |
| Model may answer "no protocol covers this" | It had rated all 8 uncovered test notes, one dangerously |
| A level requires a retrieved citation, enforced in the schema | Prevents unsourced levels instead of detecting them |
| Invalid output is rejected, not repaired | "Non-Urgent" was being read as CTAS-3, and "CTAS 2 … 15 min" as CTAS-1 |
| Local model screens notes for instructions aimed at the AI | Rules alone caught 8/40 blind attacks; together 28/40, though the screen was added after those results were known |
| `requires_human_review` and `review_reasons` in every response | Blocked or doubtful notes had nowhere to go |
| Redaction covers names, addresses, record numbers and more formats | Names reached the model; `DOB March 14, 1964` was missed |
| Dose rule no longer needs a verb | "Morphine 10 mg IV now." passed |
| A leaked identifier now fails the output audit | It was redacted but still reported as passed |

### Security and privacy
| Change | Why |
| :--- | :--- |
| Sovereign mode checks the database host too, using libpq's parser | Only the model URL was checked, and `?host=` can override a URL's host |
| Proxy environment variables are ignored | `HTTP_PROXY` could have carried notes off the machine |
| Postgres and vLLM moved to a network with no internet route | Enforcement no longer depends only on application code |
| Optional API key, compared in constant time | The API had no authentication |
| `request_id` limited to letters, digits, `-` and `_` | It is logged, so it could have carried a name or forged a log line |
| Read-only container, no capabilities, pinned vLLM version | Less damage if compromised; repeatable runs |

### Correctness and operations
| Change | Why |
| :--- | :--- |
| Postgres keyword search uses OR | AND matched almost nothing |
| Audit log is actually written | A missing handler discarded every record |
| `/health` (alive) split from `/ready` (usable) | A database outage should not trigger restarts |
| Schema setup runs at startup only | It ran on every query |
| Embedding model is baked into the image | The container no longer downloads at runtime |

### Testing and evaluation
| Change | Why |
| :--- | :--- |
| Blind held-out set with confidence intervals | The old 100% came from the cases used to write the rules |
| Redaction metric checks that every value is gone | It passed if any single label was found |
| Shared retrieval tests on both stores, with Postgres in CI | The untested store had the bug |
| Tests that the gate fails when a guardrail is broken | A gate that cannot fail proves nothing |
| `evaluate_model.py` replaces the 3-note benchmark | It called whole-request speed "decode" speed and one memory reading "peak" |

### Removed
| Removed | Why |
| :--- | :--- |
| Langfuse integration | The library was never installed, so it could not have worked |
| Cost-savings estimate | It compared an assumed API price with free hardware |
| `mode` request field | `agentic_mcp` was accepted and ignored |
| `ingest_protocols.py` | The gateway loads protocols at startup |

**Breaking:** `tokens_per_sec` is now `output_tokens_per_sec`; `mode` is gone; `acuity_estimate` is null more often.
