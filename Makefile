# Quick re-run of the study project. Run `make help` for the list.
# Needs: make, uv (https://docs.astral.sh/uv/). Python 3.14 is installed by uv.
# Windows: use WSL, or copy the commands from the README ("How to run").

RUN := uv run python -m recsys
RAW_EVENTS := data/raw/events.csv
EVENTS := data/processed/events.parquet
CATEGORIES := data/processed/item_categories.parquet
PORT ?= 8765

.DEFAULT_GOAL := help
.PHONY: help setup check lint test data baselines tracking rerank holdout \
        test-fold serve-train latency serve mlflow-ui docker smoke

help: ## Show this list
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "} {printf "  make %-12s %s\n", $$1, $$2}'

# --- Setup and checks (no data needed) -------------------------------------

setup: ## Install the locked dependencies
	uv sync --locked

check: lint test ## Lint + tests: the same two commands CI runs, no data needed

lint:
	uv run ruff check src tests

test:
	uv run pytest -v

# --- Data (needs KAGGLE_API_TOKEN in .env for the first download) ----------

$(RAW_EVENTS):
	@test -f .env || (echo "Missing .env: put KAGGLE_API_TOKEN=... in it to download the data."; exit 1)
	uv run recsys-download --all

$(EVENTS): $(RAW_EVENTS)
	$(RUN).data

$(CATEGORIES): $(RAW_EVENTS) $(EVENTS)
	$(RUN).catalog

data: $(EVENTS) $(CATEGORIES) ## Download and clean the data (skipped if already built)

# --- Experiments (val fold only) ------------------------------------------

baselines: data ## Compare baselines, item-item and ALS on the val fold
	$(RUN).baselines

tracking: data ## Log MLflow runs and apply the champion gate
	$(RUN).tracking

rerank: data ## Credit re-rank sweep + chart (SIMULATED prices and risk)
	$(RUN).rerank

holdout: data ## Rehearse the final scoring on val (logs nothing)
	$(RUN).holdout

# The test fold is scored ONCE. The code refuses a second run and a dirty git tree.
test-fold: data ## Score the TEST fold once (refuses if already scored or tree is dirty)
	$(RUN).holdout --fold test

# --- Serving --------------------------------------------------------------

serve-train: data ## Fit on the whole export and print the run id (needs a clean git tree)
	$(RUN).serve train
	@echo "Now run: make serve RECSYS_MODEL_RUN_ID=<run id above>"

latency: ## p50/p95/p99 latency (needs RECSYS_MODEL_RUN_ID)
	@test -n "$(RECSYS_MODEL_RUN_ID)" || (echo "Set RECSYS_MODEL_RUN_ID=<run id> (from make serve-train)."; exit 1)
	RECSYS_MODEL_RUN_ID=$(RECSYS_MODEL_RUN_ID) $(RUN).serve latency

serve: ## Start the API on port 8765 (needs RECSYS_MODEL_RUN_ID); docs at /docs
	@test -n "$(RECSYS_MODEL_RUN_ID)" || (echo "Set RECSYS_MODEL_RUN_ID=<run id> (from make serve-train)."; exit 1)
	RECSYS_MODEL_RUN_ID=$(RECSYS_MODEL_RUN_ID) uv run uvicorn recsys.serve:create_app --factory --port $(PORT)

docker: ## Everything in Docker: data, model, API at http://localhost:8765/docs
	@test -f .env || echo "No .env: the first start needs KAGGLE_API_TOKEN=... in it."
	IMAGE_COMMIT=$$(git rev-parse HEAD) docker compose up --build

smoke: ## Container smoke test on tiny synthetic data (the CI job; needs Docker)
	sh docker/smoke.sh

mlflow-ui: ## Browse the logged MLflow runs
	uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
