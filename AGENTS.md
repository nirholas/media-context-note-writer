# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, Copilot and others) working in this repository.

## What this is

Media Context Note Writer is a Python service that drafts Community Notes, through X's AI Note Writer API, for
posts that pair real media with a false story (wrong time, wrong place, game or film shown as real, AI image shown
as a photo). The package is `mcnw` in `src/mcnw/`, installed as the `mcnw` command. Precision matters more than
coverage: when any link in the evidence chain is unproven, the writer abstains.

## Setup and commands

System packages: ffmpeg and Tesseract (`apt install ffmpeg tesseract-ocr`). Python 3.11 or later; the Makefile and
CI use 3.12.

```bash
make install   # uv venv .venv --python 3.12 && uv pip install -e '.[dev]'
make lint      # ruff check src tests && ruff format --check src tests
make type      # mypy (strict, configured in pyproject.toml)
make test      # pytest; TMPDIR defaults to ~/.mcnw-scratch/tmp
make audit     # pip-audit --skip-editable
make ci        # all four of the above, as CI runs them
make docker    # docker build -t media-context-note-writer:local .
```

Without `make`: `pip install -e '.[dev]'`, then `ruff check src tests`, `ruff format --check src tests`, `mypy` and
`pytest -q`, which is what `.github/workflows/ci.yml` runs.

The tests use fakes (`tests/conftest.py`) and recorded fixtures, need no keys, and need no internet access (a few
start local servers on 127.0.0.1). These
commands call paid APIs or real services, so don't run them unless the user asks: `mcnw run`, `mcnw serve` with
real keys, `mcnw eval record`, `mcnw eval smoke` and `mcnw eval components` (which fetches public pages).
`mcnw eval build` downloads the public Community Notes data with `curl` and `funzip`.

## Code map

- `src/mcnw/cli.py`: the `mcnw` command line
- `src/mcnw/app.py`: wiring, the run loop, and the `/healthz` and `/metrics` server
- `src/mcnw/config.py`: settings (TOML, pydantic, `extra="forbid"`), secrets loading, `SUBMIT_ACK` phrases
- `src/mcnw/pipeline.py`: the per-post pipeline: media, cues and claim, search, source verification, context,
  verdict, draft, checks, verifier
- `src/mcnw/verdict.py`: the deterministic write-or-abstain gate
- `src/mcnw/media/`: download, safe image decoding, ffmpeg keyframes, perceptual hashes, OCR
- `src/mcnw/evidence/`: page parsing and dates, source verification, Wayback proof, optional TinEye search
- `src/mcnw/grok/`: xAI client (live, record and replay transports) and prompts with JSON schemas
- `src/mcnw/draft/checks.py`: deterministic note checks
- `src/mcnw/safety/`: SSRF-safe fetching (`net.py`) and untrusted-text handling (`text.py`)
- `src/mcnw/ops/`: kill switch, budget, submission guard, SQLite store, logs, metrics
- `src/mcnw/submit.py`: the only `POST /2/notes` call
- `src/mcnw/xapi/`: X API client and eligible-posts feed
- `src/mcnw/eval/`: dataset builder, record and replay, component evals, smoke test
- `eval/`: committed labels, component results and the synthetic smoke-test set
- `deploy/`: systemd unit, example keys file and the runbook

## Rules that must not be weakened

- A model never decides to write. Models supply facts tied to quotes; code checks the quotes and `verdict.py`
  decides. Don't move a write decision into a prompt.
- Dry-run stays the default. Submission goes only through `submission_permission()` in `ops/guards.py`, and
  `submit.py` re-checks it right before posting. Don't add another path to `POST /2/notes`.
- Every fetch of a URL that came from untrusted input goes through `SafeFetcher` in `safety/net.py`.
- Untrusted text (posts, OCR, page text, search snippets, suggestions) goes through `safety.text.clean` and
  `fence` before it reaches a prompt.
- Secrets come only from the environment or a mode-600 env file. Never put them in the TOML config, logs,
  `doctor` output or the health endpoint.
- Don't commit X content or third-party pages: `eval/fixtures/`, `eval/private/` and `eval/cache/` are
  gitignored for that reason.

## Conventions

- Ruff with a 120-character line length and the rule set in `pyproject.toml`; `mypy --strict` must pass.
- Target Python 3.11 syntax.
- Add or update tests in `tests/` with any behavior change, and keep `make ci` passing.
- Notes stay neutral: no opinion or verdict words, no second person, nothing about the author.
