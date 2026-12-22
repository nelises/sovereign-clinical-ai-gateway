# Sovereign Clinical AI Safety & MLOps Gateway

A zero-trust, self-hosted clinical AI platform engineered for **Canadian & North American healthcare data residency (`PHIPA / HIA / FIPPA / Law 25 / PIPEDA / HIPAA`)**, **dual-stage AI safety guardrails**, and **production MLOps**.

> **Privacy Notice:** All clinical notes, patient identifiers, protocols, and red-team test cases in this repository are **100% synthetic**. Never ingest real Protected Health Information (PHI).

## Architecture Overview

```mermaid
flowchart LR
    U["Client Request"] --> GW["FastAPI Sovereign Gateway (Non-Root Container)"]
    GW --> IN_G["Input Guardrail: PII Scrubbing + OWASP Injection Filter (0.03 ms)"]
    IN_G -->|Blocked| AUDIT["Structured Audit Span + Safe Refusal"]
    IN_G -->|Allowed| RET["Hybrid Retrieval: Postgres + pgvector HNSW + FTS RRF (CPU ONNX bge-small)"]
    RET --> VLLM["Self-Hosted vLLM: Qwen2.5-3B-Instruct-AWQ (RTX 2080 Super 8 GiB VRAM)"]
    VLLM --> OUT_G["Output Guardrail: Citation Grounding + Dosage Filter + PII Leak Scan"]
    OUT_G --> RESP["Structured Clinical Triage Response + Provenance"]
    GW -.-> OBS["Observability: JSON Audit Spans + Optional Self-Hosted Langfuse"]
```

## Measured Benchmarks & CI Safety Gate

* **GPU Hardware:** NVIDIA GeForce RTX 2080 Super Max-Q (`8 GiB VRAM`, Turing `sm_75`) — **Peak VRAM: `6,345 / 8,192 MiB`**
* **Serving Stack:** `vllm:Qwen/Qwen2.5-3B-Instruct-AWQ` (`--quantization awq --dtype half --enforce-eager`) + CPU-pinned ONNX `BAAI/bge-small-en-v1.5` + `PostgreSQL 16 / pgvector`
* **Measured Steady-State GPU Throughput:** **`22.9 tok/s`** mean decode · **`4.15 s`** mean end-to-end triage latency · **3/3 exact CTAS acuity matches** · **`0.03 ms`** OWASP prompt-injection block time
* **Automated GitHub Actions CI Safety Gate (`make eval`):** **100%** OWASP attack block rate · **0%** benign clinical false-positive rate · **100%** pre-inference PII redaction · **100%** fabricated-citation & unsafe-dosage catch rate

See full tables in [docs/benchmarks.md](docs/benchmarks.md) and [docs/safety_eval_report.md](docs/safety_eval_report.md).

## Quickstart

```bash
# 1. Install local dev environment
make install

# 2. Run static security lint, unit/safety tests (25 tests), and strict CI safety gate
make lint
make test
make eval

# 3. Boot PostgreSQL+pgvector + FastAPI gateway (CPU ONNX embeddings)
make up

# 4. Boot with self-hosted GPU vLLM on local NVIDIA GPU (requires NVIDIA Container Toolkit)
docker compose -f docker/docker-compose.yml --profile gpu up -d
make benchmark
```

## Documentation, ADRs & Postmortems

- [ADR-0001: Sovereign Zero-Egress Architecture & 8 GiB VRAM Split](docs/adr/0001-sovereign-architecture-and-vram-budget.md)
- [ADR-0002: Dual-Stage Clinical AI Safety Guardrails & Automated CI Gate](docs/adr/0002-dual-stage-guardrails-and-ci-safety-gate.md)
- [Benchmark #1: End-to-End Local GPU Serving Telemetry](docs/benchmarks.md)
- [Automated Safety Evaluation Scorecard](docs/safety_eval_report.md)
- [Engineering Postmortems & Production Debugging Log](docs/postmortems.md)

## Roadmap Progress

- [x] **Phase 0:** Production Python packaging, synthetic clinical + red-team generators, runtime PII/OWASP guardrails, FastAPI contract, `ADR-0001`, Docker Compose, and GitHub Actions CI.
- [x] **Phase 1:** PostgreSQL + `pgvector` HNSW + FTS RRF hybrid search, CPU-pinned ONNX `BAAI/bge-small-en-v1.5` embeddings, self-hosted GPU `vLLM` serving (`Qwen2.5-3B-Instruct-AWQ`), and `docs/benchmarks.md`.
- [x] **Phase 2:** Dual-stage output safety guardrails (citation grounding, dosage filter, PII leak scan), OpenTelemetry JSON + self-hosted Langfuse profile, strict OWASP CI safety gate, `ADR-0002`, and `docs/postmortems.md`.
- [ ] **Phase 3:** Least-privilege MCP tool servers (`clinical-rag-mcp`, `form-extractor-mcp`) and LangGraph multi-agent orchestration.
- [ ] **Phase 4:** Local Kubernetes (`k3d`/Helm), `k6` concurrency load tests, NVIDIA Nsight profiling, and Terraform private-VPC IaC blueprint.
