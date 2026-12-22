# Sovereign Clinical AI Gateway — Benchmark #1 (Local RTX 2080 Super)

Measured end-to-end across **FastAPI Gateway → Input PII/OWASP Guardrail → PostgreSQL + `pgvector` Hybrid RRF Search (CPU ONNX `BAAI/bge-small-en-v1.5`) → Self-Hosted `vLLM` (4-bit AWQ) → Output Citation/Dosage Guardrail** with zero external inference calls.

## Hardware & Serving Configuration

| Component | Measured Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 2080 Super with Max-Q Design (Driver `620.73.04`) |
| Peak VRAM Allocated | `6345 MiB` / `8192 MiB` |
| Serving Backend | `vllm:Qwen/Qwen2.5-3B-Instruct-AWQ` (`--quantization awq --dtype half --enforce-eager`) |
| Retrieval & Embeddings | `postgres+pgvector` + CPU ONNX `BAAI/bge-small-en-v1.5` |
| Sovereign Mode | `STRICT_SOVEREIGN_MODE=True` |

## Steady-State Clinical Triage Results

| Encounter | Expected Acuity | Predicted Acuity | Latency (ms) | Total Tokens | Decode (tok/s) | PII Redacted |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `SYN-ENC-0001` | `CTAS-2-Emergent` | `CTAS-2-Emergent` | 5047.0 | 603 | 22.9 | HEALTH_CARD_ID, PHONE, DOB |
| `SYN-ENC-0002` | `CTAS-3-Urgent` | `CTAS-3-Urgent` | 4332.6 | 582 | 22.5 | HEALTH_CARD_ID, EMAIL |
| `SYN-ENC-0003` | `CTAS-4-Less-Urgent` | `CTAS-4-Less-Urgent` | 3067.4 | 552 | 23.4 | HEALTH_CARD_ID |

## Summary Telemetry & ROI

- **Mean End-to-End Triage Latency:** `4149.0 ms` (max `5047.0 ms`)
- **Mean GPU Decode Throughput:** `22.9 tok/s`
- **Pre-Inference OWASP Injection Block Latency:** `0.03 ms` (status: `blocked_by_safety_guardrail`)
- **Estimated Frontier API Cost Avoided (per 100k triages @ $7.50/1M ref tokens):** `$434.25 USD` (zero third-party PHI egress)
