.PHONY: install dev lint typecheck test test-cov format clean help up down

SHELL := /bin/bash
PYTHON := uv run python
PYTEST := uv run pytest

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies
	uv sync

dev: ## Install all dependencies including dev
	uv sync --all-extras

lint: ## Run ruff linter
	uv run ruff check .

format: ## Format code with ruff
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Run mypy type checker
	uv run mypy ml/ tests/

test: ## Run tests
	$(PYTEST) tests/unit/ -v

test-cov: ## Run tests with coverage
	$(PYTEST) tests/unit/ --cov=ml --cov-report=term-missing --cov-report=html

test-all: ## Run all tests including integration
	$(PYTEST) tests/ -v

ci: lint typecheck test ## Run full CI checks locally

# Docker Compose profiles
up: ## Start services (use PROFILE=core|ml|platform|observability)
	docker compose --profile $${PROFILE:-core} up -d

down: ## Stop all services
	docker compose down

import-run: ## Import Colab results from a zip file (usage: make import-run ZIP=path/to/forge_results.zip)
	@if [ -z "$(ZIP)" ]; then echo "Usage: make import-run ZIP=path/to/forge_results.zip"; exit 1; fi
	mkdir -p results
	unzip -o "$(ZIP)" -d results/
	@echo "Imported results:"
	@ls -la results/*.json | wc -l
	@echo "files in results/"

rescore: ## Recompute all metrics from saved raw records
	$(PYTHON) -m ml.evaluation.rescore

baselines: ## Run fast baselines on deduped eval splits
	$(PYTHON) -m ml.evaluation.run_baselines

dataset: ## Generate full dataset pipeline (augment, dedup, validate, parquet)
	$(PYTHON) -m ml.datasets.pipeline

clean: ## Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/ htmlcov/ .coverage
