.PHONY: help install sync test test-all test-slow lint format typecheck check cov \
        app evaluate benchmark perf clean

UV ?= uv

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install sync: ## Install all dependencies from uv.lock
	$(UV) sync --locked

test: ## Fast tests (no BERT download, no large synthetic ontologies)
	$(UV) run pytest -m "not slow"

test-slow: ## Integration tests that load the real bert-base-uncased model
	$(UV) run pytest -m slow

test-all: ## Every test
	$(UV) run pytest

cov: ## Fast tests with a coverage report for the scoring modules
	$(UV) run pytest -m "not slow" --cov=wiseowl --cov-report=term-missing \
		--cov-report=html:reports/coverage

lint: ## Ruff lint
	$(UV) run ruff check src tests app scripts

format: ## Ruff format and autofix
	$(UV) run ruff format src tests app scripts
	$(UV) run ruff check --fix src tests app scripts

typecheck: ## mypy
	$(UV) run mypy

check: lint typecheck test ## Everything CI runs

app: ## Launch the Streamlit interface
	$(UV) run wiseowl serve

evaluate: ## Score the worked insurance example
	$(UV) run wiseowl evaluate examples/insurance/insurance.ttl --output runs

benchmark: ## Reproduce Table I (downloads ~1 GB of ontologies on first run)
	$(UV) run wiseowl benchmark --all --download --output reports

perf: ## Per-stage performance profile
	$(UV) run python scripts/profile_performance.py

clean: ## Remove caches and generated reports
	rm -rf .pytest_cache .ruff_cache .mypy_cache reports/coverage
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
