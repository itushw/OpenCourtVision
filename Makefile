# One-command setup for a clean machine. Uses the synthetic MatchReport v2 fixtures
# and the registry tests. It does not read tests/fixtures (17 Oct match data) and it
# does not download models.

.PHONY: dev

PYTHON ?= python3

dev:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -e ".[dev]"
	.venv/bin/python -m pytest -q tests/test_match_report_v2.py tests/test_feature_policy.py tests/test_model_registry.py
