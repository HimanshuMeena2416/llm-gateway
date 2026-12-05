.PHONY: help install test lint fmt cover check serve serve-offline demo clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## install the package with dev extras
	python -m pip install -e '.[dev]'

test: ## run the test suite
	python -m pytest

cover: ## run tests with a coverage report
	python -m pytest --cov=gateway --cov-report=term-missing

lint: ## check style and imports
	python -m ruff check gateway tests

fmt: ## autofix what ruff can
	python -m ruff check --fix gateway tests

check: ## validate the offline config (no API keys needed)
	python -m gateway.cli check -c config.offline.yaml

serve: ## run the gateway on :8080 using config.yaml (copy from the example)
	python -m gateway.cli serve -c config.example.yaml --port 8080

serve-offline: ## run the gateway on :8080 with no API keys at all
	python -m gateway.cli serve -c config.offline.yaml --port 8080

demo: ## run the offline demo (no API keys, no network)
	python examples/demo.py

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov **/__pycache__
