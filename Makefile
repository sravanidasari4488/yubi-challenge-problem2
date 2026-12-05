# Entry points for developers, CI and the evaluator.
#
#   make setup   create .venv from the hash-locked dependencies
#   make lint    ruff (lint + format check) and mypy
#   make test    pytest
#   make run     build the image, then run end-to-end on data/sample with no network
#   make bench   stress-workload benchmark
#   make app     launch the app
#   make lock    regenerate the lock files from pyproject.toml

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

.PHONY: setup lint test run bench app lock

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

test: setup
	$(VENV_PY) -m pytest

run:
	docker build --tag $(IMAGE) .
	docker run --rm --network none $(IMAGE)

bench: setup
	$(VENV_PY) -m yubi_valuation bench

app: setup
	$(VENV_PY) -m yubi_valuation app

lock: setup
	$(UV_COMPILE) --output-file requirements.lock
	$(UV_COMPILE) --extra dev --output-file requirements-dev.lock
