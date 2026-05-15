PYTHON  = .venv/bin/python
RUFF    = .venv/bin/ruff
MYPY    = .venv/bin/mypy
PYTEST  = .venv/bin/pytest
AUDIT   = .venv/bin/pip-audit
BANDIT  = .venv/bin/bandit

.PHONY: lint format format-check typecheck test audit security qa install-hooks

lint:
	$(RUFF) check src/ tests/

format:
	$(RUFF) format src/ tests/

format-check:
	$(RUFF) format --check src/ tests/

typecheck:
	$(MYPY) src/

test:
	$(PYTEST) tests/

audit:
	$(AUDIT)

security:
	$(BANDIT) -r src/ -c pyproject.toml -q

install-hooks:
	$(PYTHON) -m pre_commit install

# Run every gate in the same order CI does.
qa: lint format-check typecheck test audit security
	@echo ""
	@echo "All quality gates passed."
