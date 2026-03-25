.PHONY: install install-dev test lint type-check format run clean

# ── Variables ────────────────────────────────────────────────────────────────
PYTHON   := python3
VENV     := .venv
PIP      := $(VENV)/bin/pip
PYTEST   := $(VENV)/bin/pytest
RUFF     := $(VENV)/bin/ruff
MYPY     := $(VENV)/bin/mypy
RUNNER   := $(VENV)/bin/gesture-control

# ── Setup targets ────────────────────────────────────────────────────────────

$(VENV):
	$(PYTHON) -m venv $(VENV)

install: $(VENV)         ## Install runtime dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev: $(VENV)     ## Install runtime + dev dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt
	$(PIP) install -e ".[dev,yaml,i3]"

# ── Quality gates ────────────────────────────────────────────────────────────

test:                    ## Run test suite with coverage report
	$(PYTEST) tests/ --cov=gesture_control --cov-report=term-missing -v

lint:                    ## Lint with Ruff
	$(RUFF) check gesture_control/ tests/

type-check:              ## Static type checking with mypy
	$(MYPY) gesture_control/

format:                  ## Auto-format with Ruff
	$(RUFF) format gesture_control/ tests/

check: lint type-check   ## Run all quality checks

# ── Run ──────────────────────────────────────────────────────────────────────

run:                     ## Launch gesture control (auto-detect backend)
	$(RUNNER) --config config.yaml

run-debug:               ## Launch with debug panel + verbose logging
	$(RUNNER) --config config.yaml --debug

run-xdotool:             ## Launch with xdotool backend explicitly
	$(RUNNER) --backend xdotool

# ── Housekeeping ─────────────────────────────────────────────────────────────

clean:                   ## Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc"     -delete 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info .mypy_cache .ruff_cache .pytest_cache htmlcov/

# ── Help ─────────────────────────────────────────────────────────────────────

help:                    ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help
