# Entry points for developers, CI and the evaluator.
#
#   make setup   create .venv from the hash-locked dependencies
#   make lint    ruff (lint + format check) and mypy
#   make test    pytest
#   make run     docker build + offline demo on data/sample (load/fit/value; <3 min)
#   make bench       SYNTHETIC stress/latency/scale benchmark (+ quote REAL-DATA)
#   make real-data   stamp reports/real_data from full NSDL (no-op if data/raw absent)
#   make app         launch the app
#   make lock        regenerate the lock files from pyproject.toml

ifeq ($(OS),Windows_NT)
PYTHON ?= py -3.11
VENV_BIN := .venv/Scripts
else
PYTHON ?= python3.11
VENV_BIN := .venv/bin
endif

VENV_PY := $(VENV_BIN)/python
STAMP := .venv/.installed
IMAGE ?= yubi-valuation:local
PIP_INSTALL := $(VENV_PY) -m pip install --disable-pip-version-check --no-deps
UV_COMPILE := $(VENV_PY) -m uv pip compile pyproject.toml --universal --generate-hashes \
	--quiet --custom-compile-command "make lock"

.PHONY: setup lint test run bench real-data app lock

setup: $(STAMP)

# --no-deps is safe because the lock file already lists the full transitive
# closure; --no-build-isolation builds with the locked setuptools.
$(STAMP): requirements-dev.lock pyproject.toml
	$(PYTHON) -m venv .venv
	$(PIP_INSTALL) --require-hashes --only-binary :all: -r requirements-dev.lock
	$(PIP_INSTALL) --no-build-isolation --editable .
	$(VENV_PY) -c "import pathlib; pathlib.Path('$(STAMP)').touch()"

lint: setup
	$(VENV_PY) -m ruff check .
	$(VENV_PY) -m ruff format --check .
	$(VENV_PY) -m mypy

# Prints an INVARIANT SUMMARY table (9 named evaluator invariants) at the end.
test: setup
	$(VENV_PY) -m pytest -ra

run:
	docker build --tag $(IMAGE) .
	docker run --rm --network none $(IMAGE)

# Writes reports/benchmarks.md and reports/bench_*.png (SYNTHETIC measured numbers only).
bench: setup
	$(VENV_PY) -m yubi_valuation bench --out reports --report reports/benchmarks.md

# Writes reports/real_data/{meta,metrics,summary}. Skips (exit 0) if data/raw is absent.
real-data: setup
	$(VENV_PY) -m yubi_valuation real-data --out reports/real_data

app: setup
	$(VENV_PY) -m yubi_valuation app --address 127.0.0.1 --port 8501

lock: setup
	$(UV_COMPILE) --output-file requirements.lock
	$(UV_COMPILE) --extra dev --output-file requirements-dev.lock
