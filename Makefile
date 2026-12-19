PY ?= .venv/bin/python
export TMPDIR ?= $(HOME)/.mcnw-scratch/tmp

.PHONY: install lint type test audit ci docker
install:
	uv venv .venv --python 3.12 && uv pip install -e '.[dev]'
lint:
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests
type:
	$(PY) -m mypy
test:
	mkdir -p $(TMPDIR) && $(PY) -m pytest -q -p no:cacheprovider --basetemp $(TMPDIR)/pytest
audit:
	$(PY) -m pip_audit --skip-editable
ci: lint type test audit
docker:
	docker build -t media-context-note-writer:local .
