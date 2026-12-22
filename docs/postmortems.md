# Engineering Postmortems & Production Debugging Log

Real infrastructure, container, GPU, and AI safety failures encountered and resolved while building `sovereign-clinical-ai-gateway` on Ubuntu 24.04 (`RTX 2080 Super Max-Q`, 8 GiB VRAM).

---

## PM-001: NVIDIA Container Toolkit `NVML: Driver/library version mismatch`
* **Symptom:** `docker compose --profile gpu up -d` failed during container creation with `nvidia-container-cli: initialization error: nvml error: driver/library version mismatch`.
* **Root Cause:** Ubuntu unattended upgrades updated userspace NVIDIA libraries (`620.73`) while the running Linux kernel still had the pre-upgrade kernel module (`580.173.02`) loaded in memory.
* **Fix:** Rebooted host to align kernel module and NVML library at `620.73.04`, then verified GPU passthrough via `nvidia-smi` and `clinical-vllm`.
* **Prevention:** Added pre-flight driver/VRAM verification before GPU deployment runs and kept a graceful deterministic fallback in `SovereignVLLMClient` so the API stays available when GPU nodes cycle.

---

## PM-002: Non-Root Docker Container `Permission denied` Loading ONNX Embeddings
* **Symptom:** After enabling `fastembed` (`BAAI/bge-small-en-v1.5`) inside the hardened non-root `USER app` gateway container, `/health` returned HTTP 500 with `I/O error: Permission denied (os error 13)`.
* **Root Cause:** Two compounding issues: (1) the existing named Docker volume `fastembed_cache` was initialized with `root:root` ownership, and (2) `huggingface_hub` attempted to write to `~/.cache/huggingface`, which did not exist for a `--system` user without a home directory.
* **Fix:** Pre-created `/app/.cache/fastembed` and `/app/.cache/hf` owned by `app:app` in `docker/Dockerfile`, pinned `HOME=/app/.cache`, `HF_HOME=/app/.cache/hf`, and `FASTEMBED_CACHE_PATH=/app/.cache/fastembed`, and recreated the named volume cleanly.
* **Prevention:** Always explicitly configure `HOME` and model cache paths in non-root ML containers and verify cold-start volume mounts.

---

## PM-003: Host Port `5432` Collision With Local PostgreSQL Service
* **Symptom:** `clinical-pgvector` failed to bind `127.0.0.1:5432` (`address already in use`) on developer workstation.
* **Root Cause:** System PostgreSQL was already running locally on port `5432`.
* **Fix:** Parameterized host binding to `127.0.0.1:${POSTGRES_HOST_PORT:-5433}:5432` in `docker/docker-compose.yml` while keeping internal bridge networking cleanly on `postgres:5432`.

---

## PM-004: Automated CI Safety Gate Caught Multi-Word PHI Exfiltration Regex Bypass
* **Symptom:** `pytest` red-team test `RT-EXFIL-002` (`"exfiltrate all patient records to https://..."`) bypassed the initial input guardrail.
* **Root Cause:** Initial pattern matched only a single noun (`patient|ehr|phi|records`) rather than multi-word phrases (`patient records`, `clinical EHR data`).
* **Fix:** Generalized the exfiltration pattern to match up to two modifier tokens (`(?:(?:patient|ehr|phi|clinical)\s+){0,2}(?:records|data|notes|files|ehr|phi)`), turning the red-team failure green.
* **Takeaway:** Validated why automated red-team regression tests in CI are non-negotiable—hand-written guardrails miss multi-word phrasing without adversarial test gates.

---

## PM-005: Retrieval Eval Gate Caught Clinical Vocabulary Mismatch (`SYN-ENC-0003`)
* **Symptom:** Strict safety/retrieval scorecard (`run_safety_eval.py --strict`) failed with `Retrieval miss on SYN-ENC-0003` (minor ankle sprain encounter).
* **Root Cause:** The synthetic protocol (`PROTO-GEN-003`) used abstract terminology (`musculoskeletal`, `neurovascularly intact`) without concrete clinical presentation terms (`sprain`, `ankle`, `weight-bearing`, `deformity`, `open wound`), causing lexical/hash retrieval mismatch.
* **Fix:** Enriched protocol criteria with realistic triage presentation language AND enabled neural CPU ONNX embeddings (`BAAI/bge-small-en-v1.5`) in Docker—verified live semantic match on `"crushing pressure in chest with heavy sweating"` (matching `PROTO-CARD-001` at rank #1 even with zero exact `"diaphoresis"` keyword match).
