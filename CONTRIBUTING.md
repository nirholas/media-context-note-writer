# Contributing

Thanks for helping improve Media Context Note Writer.

## Getting set up

You need Python 3.11 or later (3.12 is what CI uses), ffmpeg and Tesseract.

```bash
sudo apt install ffmpeg tesseract-ocr
make install   # uv venv .venv --python 3.12 && uv pip install -e '.[dev]'
make ci        # ruff, ruff format --check, mypy --strict, pytest, pip-audit
```

The tests use fakes and recorded fixtures, so they need no API keys and cost nothing.

## Pull requests

- Add or update tests for any behavior change, and make sure `make ci` passes.
- Keep precision first. A change that lets the writer write in more cases should explain why each new case is
  still proven by code, not by a model's judgement, and should not loosen the gate thresholds without evidence
  (for example a new component eval or a replay result).
- Don't add paths that can submit a note, fetch untrusted URLs outside `SafeFetcher`, or put untrusted text into a
  prompt without `safety.text`. See [AGENTS.md](AGENTS.md) for the full list.
- Don't commit API keys, X post content, or pages fetched from third parties.

## Reporting problems

Open an issue with what you ran, the relevant output of `mcnw doctor` and the structured log lines for the post.
Remove keys and any personal data first. For security problems, follow [SECURITY.md](SECURITY.md) instead.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
