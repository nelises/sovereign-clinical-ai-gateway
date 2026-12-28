# ADR-0003: Decline by Default, and Measure on Blind Data

* **Status:** Accepted
* **Date:** 2026-12-25
* **Owner:** Nicole Shantz
* **Amends:** ADR-0001 and ADR-0002, as listed at the end

## Context

A review of v0.3 found that its safety report showed 100% on every measure while:

* patient names reached the model, because the metric only checked that *some* label was redacted;
* the rules caught 2 of 40 attacks written by someone who had not seen them;
* the model gave a level to all 8 test notes that no protocol covered;
* when the model was down, keyword matching guessed a level that looked like a normal result.

The 100% scores were real but meaningless: the rules had been written against the same 10 cases that scored them.

## Decision

1. **Declining is a valid answer.** `acuity_estimate` may be null. Any model failure, uncovered problem or suspected injection gives no level and sets `requires_human_review`.
2. **Make bad output impossible where we can.** The JSON schema given to vLLM allows a level *with* a retrieved citation, or neither. Output that does not validate is rejected, never repaired.
3. **Rules block; the model screen only refers.** A rule match is explainable, so it may block. The model screen catches more but is less predictable, so it sends the note to a person.
4. **Two test sets with two jobs.** The regression set must pass 100%. The blind set, whose author never saw the rules, estimates real performance, and is reported with confidence intervals. Its floors only stop scores from falling.

## Alternatives considered

* **Keep the keyword fallback.** Rejected: it hides outages and gives confident wrong answers.
* **Add rules for every blind miss.** Rejected: the score would rise without the filter getting better at unseen text, and the blind set would be used up.
* **A dedicated injection classifier.** Deferred: another model to host in limited memory. The screen reuses the one already loaded.
* **Named-entity recognition for names (Presidio, spaCy).** Deferred, not rejected. It is the top item on the roadmap.
* **Ask for reasoning before the level.** Tested on the real model and rejected: it did worse on these notes.

## Consequences

* Fewer answers: exact matches on covered notes fell from 14/16 to 12/16, while correct refusals rose from 0/8 to 8/8.
* Each request makes two model calls instead of one.
* The model screen (28/40 with the rules) was added after the blind results were known, so that figure is not fully blind. A fresh set is needed to confirm it.
* The published numbers look worse than before, and are now true.

## Amendments to earlier records

* ADR-0001 names `bge-base` and a cross-encoder reranker. The system uses `bge-small` and has never had a reranker.
* ADR-0002 lists Langfuse. It was removed: the client library was never installed, so it could not have worked.
* ADR-0002's cost-savings estimate was removed. It compared an assumed API price with free hardware.
