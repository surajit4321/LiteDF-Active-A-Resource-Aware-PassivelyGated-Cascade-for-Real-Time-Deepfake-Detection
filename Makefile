.DEFAULT_GOAL := help
SHELL := /bin/bash
PY ?= python

.PHONY: help install install-dev verify smoke test lint format clean strip-notebooks \
        index preprocess manifest check

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --- setup -------------------------------------------------------------------

install:  ## Install the package (data half; install torch separately)
	$(PY) -m pip install -e .

install-dev:  ## Install with dev, torch and notebook extras
	$(PY) -m pip install -e ".[full,dev]"
	-nbstripout --install

# --- checks ------------------------------------------------------------------

verify:  ## Check environment, ffmpeg, CUDA and imports
	$(PY) scripts/verify_setup.py

check:  ## Confirm the patched modules are the ones loaded
	$(PY) scripts/check_install.py

smoke:  ## 30 pipeline invariants on synthetic data (no DFDC needed)
	$(PY) scripts/smoke_test.py
	$(PY) scripts/smoke_test_train.py

test:  ## Run the test suite
	$(PY) -m pytest -q

test-fast:  ## Tests that need neither torch nor DFDC
	$(PY) -m pytest -q -m "not torch and not slow and not dfdc"

lint:  ## ruff + black --check
	ruff check ldf scripts tests
	black --check --diff ldf scripts tests

format:  ## Apply black and ruff --fix
	black ldf scripts tests
	ruff check --fix ldf scripts tests

ci: lint test smoke  ## Everything CI runs

# --- pipeline ----------------------------------------------------------------

index:  ## Stage 1: parse DFDC metadata into an index with identity groups
	$(PY) scripts/scan_dfdc.py --config config.yaml

preprocess:  ## Stage 2: decode, crop faces, extract MFCC -> .npz shards
	$(PY) scripts/preprocess_dfdc.py --config config.yaml

manifest:  ## Stage 3: identity-disjoint train/val/test split
	$(PY) scripts/build_manifest.py --config config.yaml

# --- housekeeping ------------------------------------------------------------

strip-notebooks:  ## Remove stored outputs from every notebook
	nbstripout notebooks/*.ipynb

clean:  ## Remove caches and build artifacts (never touches data or runs)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info
