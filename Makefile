.PHONY: install lint format test test-integration eval evaluate-model synth-data run fetch-model up up-gpu down

BIN := .venv/bin
COMPOSE := docker compose -f docker/docker-compose.yml
TEST_DB := postgresql://clinical:test@127.0.0.1:5543/clinical_rag

install:
	python3 -m venv .venv
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

lint:
	$(BIN)/ruff check src tests scripts
	$(BIN)/ruff format --check src tests scripts

format:
	$(BIN)/ruff format src tests scripts

test:
	$(BIN)/pytest

# Same tests plus the Postgres store, in a throwaway database.
test-integration:
	docker run -d --rm --name clinical-test-pg -p 127.0.0.1:5543:5432 -e POSTGRES_USER=clinical \
	  -e POSTGRES_PASSWORD=test -e POSTGRES_DB=clinical_rag pgvector/pgvector:pg16 >/dev/null
	until docker exec clinical-test-pg pg_isready -h 127.0.0.1 -U clinical >/dev/null 2>&1; do sleep 1; done
	TEST_DATABASE_URL=$(TEST_DB) $(BIN)/pytest; status=$$?; docker stop clinical-test-pg >/dev/null; exit $$status

eval:
	$(BIN)/python scripts/run_safety_eval.py

# Needs `make up-gpu`.
evaluate-model:
	$(BIN)/python scripts/evaluate_model.py

synth-data:
	$(BIN)/python scripts/generate_synthetic_data.py

run:
	RETRIEVAL_BACKEND=memory $(BIN)/uvicorn clinical_gateway.api.main:app --reload --port 8000

# One-time download. The serving network has no internet access by design.
fetch-model:
	docker run --rm -v docker_hf_cache:/root/.cache/huggingface --entrypoint hf \
	  vllm/vllm-openai:v0.35.0 download Qwen/Qwen2.5-3B-Instruct-AWQ

up:
	$(COMPOSE) up --build -d --wait

up-gpu:
	$(COMPOSE) --profile gpu up --build -d --wait

down:
	$(COMPOSE) --profile gpu down
