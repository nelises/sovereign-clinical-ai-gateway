.PHONY: install lint format test eval benchmark synth-data ingest run up down

PYTHON := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
UVICORN := .venv/bin/uvicorn

install:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

lint:
	$(RUFF) check src tests scripts

format:
	$(RUFF) format src tests scripts

test:
	$(PYTEST)

eval:
	$(PYTHON) scripts/run_safety_eval.py --strict

benchmark:
	$(PYTHON) scripts/benchmark_vllm.py

synth-data:
	$(PYTHON) scripts/generate_synthetic_data.py

ingest:
	$(PYTHON) scripts/ingest_protocols.py

run:
	$(UVICORN) clinical_gateway.api.main:app --reload --host 0.0.0.0 --port 8000

up:
	docker compose -f docker/docker-compose.yml up --build -d

down:
	docker compose -f docker/docker-compose.yml down
