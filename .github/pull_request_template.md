## What this changes

## How I tested it

- [ ] `make ci` (ruff, ruff format --check, mypy --strict, pytest, pip-audit)
- [ ] Tests added or updated for any behavior change
- [ ] No new path to `POST /2/notes`, no untrusted fetch outside `SafeFetcher`, dry-run still the default
- [ ] No keys, X content or third-party pages committed
