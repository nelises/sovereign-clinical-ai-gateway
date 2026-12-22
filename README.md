# Sovereign Clinical AI Safety & MLOps Gateway

A zero-trust, self-hosted clinical AI platform demonstrating production **AI Safety**, **Healthcare Privacy (zero PHI egress)**, and **MLOps / LLMOps engineering**.

> **Privacy Notice:** All clinical notes, patient identifiers, protocols, and intake forms in this repository are **100% synthetic**. Never ingest real Protected Health Information (PHI).

## Architecture Overview

```mermaid
flowchart LR
    U["Client Request"] --> GW["FastAPI Sovereign Gateway"]
    GW --> IN_G["Input Safety Guardrail (PII Scrubbing + Prompt Injection Filter)"]
    IN_G -->|Blocked| AUDIT["Audit Record + Safe Refusal"]
    IN_G -->|Allowed| ORCH["Modular Orchestrator (RAG / MCP Agents)"]
    ORCH --> RET["Hybrid Retrieval (Postgres + pgvector + BM25 + CPU Reranker)"]
    ORCH --> VLLM["Self-Hosted vLLM (4-bit Quantized LLM on Local GPU)"]
    VLLM --> OUT_G["Output Safety Guardrail (Citation & Safety Check)"]
    OUT_G --> RESP["Structured Clinical Triage Response"]
```

## Quickstart (Phase 0)

```bash
# 1. Create virtual environment and install dev dependencies
make install

# 2. Generate 100% synthetic clinical protocols, EHR notes, forms, and red-team prompts
make synth-data

# 3. Run linter and unit/safety tests
make lint
make test

# 4. Run the local FastAPI sovereign gateway
make run
```

## Roadmap Progress

- [x] **Phase 0:** Production Python packaging, 100% synthetic clinical data + red-team prompt generator, runtime PII & prompt-injection guardrail middleware, FastAPI gateway contract, `ADR-0001`, Docker Compose skeleton, and GitHub Actions CI.
- [x] **Phase 1 (Part A — Hybrid RAG & ONNX CPU Embeddings):** PostgreSQL + `pgvector` HNSW + full-text BM25 Reciprocal Rank Fusion, CPU-pinned ONNX `BAAI/bge-small-en-v1.5` embeddings, and Turing-tuned `vLLM` client/container config *(ready for GPU benchmark after driver reboot)*.
- [x] **Phase 2 (AI Safety, Telemetry & CI Gate):** Dual-stage output safety guardrail (citation grounding, autonomous dosage filter, PII leak scan), OpenTelemetry JSON + self-hosted Langfuse observability, automated OWASP safety scorecard (`docs/safety_eval_report.md`) enforced in GitHub Actions CI, and `ADR-0002`.
- [ ] **Phase 3:** Least-privilege MCP tool servers (`clinical-rag-mcp`, `form-extractor-mcp`), LangGraph multi-agent orchestration, and privacy/cost router.
- [ ] **Phase 4:** Local Kubernetes (`k3d`/Helm), `k6` concurrency benchmarks, NVIDIA Nsight profiling, and Terraform private-VPC IaC blueprint.

## Architecture Decision Records & Safety Reports

- [ADR-0001: Sovereign Zero-Egress Architecture & 8 GiB VRAM Split](docs/adr/0001-sovereign-architecture-and-vram-budget.md)
- [ADR-0002: Dual-Stage Clinical AI Safety Guardrails & Automated CI Gate](docs/adr/0002-dual-stage-guardrails-and-ci-safety-gate.md)
- [Automated Safety Evaluation Scorecard](docs/safety_eval_report.md)
