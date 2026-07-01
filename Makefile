# Makefile for the ORB capacity study.
# All targets assume a virtual environment at .venv (created by `make setup`).

PY := .venv/bin/python
PIP := .venv/bin/pip
SEED ?= 42

.PHONY: help setup install test lint format synth validate baseline capacity \
        monte-carlo surfaces decay charts report all clean

help:
	@echo "ORB capacity study - available targets:"
	@echo "  setup        Create .venv and install the package (editable) + dev deps"
	@echo "  test         Run the pytest suite"
	@echo "  lint         Run ruff lint checks"
	@echo "  format       Run ruff formatter"
	@echo "  synth        Generate the deterministic synthetic SPY dataset"
	@echo "  validate     Validate the active dataset"
	@echo "  baseline     Run the frozen baseline ORB backtest"
	@echo "  capacity     Run the deterministic capacity analysis"
	@echo "  monte-carlo  Run the Monte Carlo robustness engine"
	@echo "  surfaces     Generate the 3D Monte Carlo robustness surfaces + heatmaps"
	@echo "  decay        Run historical alpha-decay and regime analysis"
	@echo "  charts       Generate all charts"
	@echo "  report       Build result tables and the paper assets"
	@echo "  all          Run the full reproduction pipeline"
	@echo "  clean        Remove generated caches"

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[plot,parquet,dev]"

install:
	$(PIP) install -e ".[plot,parquet,dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m ruff format src tests

synth:
	$(PY) -m orb_capacity.cli generate-synthetic --seed $(SEED)

validate:
	$(PY) -m orb_capacity.cli validate-data

baseline:
	$(PY) -m orb_capacity.cli run-baseline

capacity:
	$(PY) -m orb_capacity.cli run-capacity

monte-carlo:
	$(PY) -m orb_capacity.cli run-monte-carlo --seed $(SEED)

surfaces:
	$(PY) -m orb_capacity.cli generate-surfaces --seed $(SEED)

decay:
	$(PY) -m orb_capacity.cli run-decay

charts:
	$(PY) -m orb_capacity.cli generate-charts

report:
	$(PY) -m orb_capacity.cli build-report

all:
	$(PY) -m orb_capacity.cli run-all --seed $(SEED)

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
