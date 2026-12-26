# ADR-0001: Sovereign Zero-Egress Architecture & 8 GiB VRAM Hardware Split

* **Status:** Accepted, amended by [ADR-0003](0003-abstention-and-blind-evaluation.md)
* **Date:** 2026-12-21
* **Owner:** Nicole Shantz

## Context

Healthcare AI deployments face two dominant failure modes in production:
1. **Privacy & Compliance Leakage (HIPAA / PHIPA / PIPEDA):** Sending patient clinical notes or intake forms to public third-party LLM endpoints violates sovereign data residency and zero-trust clinical governance.
2. **Unbounded Infrastructure Cost & GPU OOMs:** Deploying naive full-precision models alongside embeddings and rerankers on constrained on-premise hardware causes unpredictable latency spikes and out-of-memory failures.

Target development hardware provides an **Intel Core i9-10885H (16 threads)**, **15 GiB system RAM**, and an **NVIDIA RTX 2080 Super Max-Q (8 GiB VRAM, Turing `sm_75`)**.

## Decision

1. **Zero-Egress Enforcement-by-Default (`STRICT_SOVEREIGN_MODE=true`):**
   * The gateway validates `VLLM_BASE_URL` at startup and rejects any non-local inference host when sovereign mode is active.
   * All retrieval (`PostgreSQL + pgvector`), LLM serving (`vLLM`), and observability (`Langfuse`) run inside private local containers.
2. **Explicit GPU vs. CPU Workload Partitioning:**
   * **GPU (8 GiB VRAM):** Dedicated exclusively to 4-bit AWQ quantized LLM serving via `vLLM` (e.g., `Qwen2.5-7B-Instruct-AWQ` or `Llama-3.2-3B-Instruct` with bounded `--gpu-memory-utilization 0.85` and `--max-model-len 4096`).
   * **CPU (16 threads):** Hosts local embeddings (`BAAI/bge-base-en-v1.5`), cross-encoder reranking (`BAAI/bge-reranker-base`), and runtime PII/injection guardrails so auxiliary services never contend for GPU VRAM.
3. **Defense-in-Depth Safety & Governance-as-Code:**
   * Runtime input guardrails scrub PII/PHI tokens and block OWASP LLM01 prompt-injection/exfiltration patterns *before* inference.
   * Automated red-team test cases run on every commit in GitHub Actions so safety regressions fail CI before merge.
4. **Protocol-First Extensibility (MCP + OpenAI-Compatible Serving):**
   * Phase 3 exposes retrieval and structured form extraction via least-privilege **Model Context Protocol (MCP)** tool servers, decoupling clinical infrastructure from interchangeable models and agents.

## Alternatives Considered

* **Public Frontier API Wrapper (Rejected):** Fails zero-trust sovereignty requirements for clinical records and hides inference engineering skills required for MLOps/LLMOps roles.
* **Co-locating Embeddings + Reranker + LLM on 8 GiB GPU (Rejected):** Leaves insufficient KV-cache headroom for long clinical encounters and causes OOM under concurrent requests.
* **ROUGE / BERTScore-Only Evaluation (Rejected):** Lexical similarity metrics fail to detect clinical hallucinations, missing protocol citations, or prompt-injection bypasses.

## Consequences

* **Positive:** Reproducible offline execution, predictable VRAM footprint, clear audit trail for clinical safety reviews, and drop-in model swappability via vLLM's OpenAI-compatible interface.
* **Trade-offs:** Context windows on 8 GiB VRAM must be bounded (~4k tokens) and Turing (`sm_75`) limits certain Ampere-only custom Triton kernels, which will be benchmarked on cloud L4/T4 GPUs in Phase 4.
