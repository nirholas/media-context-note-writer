# Media Context Note Writer: an AI Community Notes writer for recycled and miscaptioned photos and videos

[![CI](https://github.com/nirholas/media-context-note-writer/actions/workflows/ci.yml/badge.svg)](https://github.com/nirholas/media-context-note-writer/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-2A6DB2)](pyproject.toml)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![Dry-run by default](https://img.shields.io/badge/submission-dry--run%20by%20default-lightgrey)](#running-it-in-dry-run-mode)

A specialist [Community Notes AI Note Writer](https://communitynotes.x.com/guide/en/api/overview)
for X posts that pair **real media with a false story**:

- an old photo passed off as today's news;
- a video from one place captioned as another;
- game footage or a film scene presented as real;
- an AI-generated image presented as a photograph.

It finds where the media first appeared, proves when it existed, compares that with
what the post says, and drafts a short, neutral, sourced note **only when the evidence
is strong**. Otherwise it stays silent and logs why. It is **dry-run by default**: it
never submits a note until its owner explicitly unlocks submission.

It is written in Python and uses perceptual hashing (pHash and dHash), ffmpeg keyframes,
Tesseract OCR, the Wayback Machine and xAI's Grok models (vision, web search and X
search). It is for people who build or run Community Notes AI writers, and for anyone
working on out-of-context media, image provenance or automated fact-checking who wants
a pipeline where code, not a model, makes the final call.

Status: built, tested and reviewed; not yet admitted to the AI Note Writer program and
not yet run against live posts (see [Evaluation](#evaluation)).

## Contents

- [Features](#features)
- [How it works](#how-it-works)
  - [When it writes](#when-it-writes)
  - [How it differs from existing writers](#how-it-differs-from-existing-writers)
- [Evaluation](#evaluation)
- [Neutrality and safety](#neutrality-and-safety)
- [Running it in dry-run mode](#running-it-in-dry-run-mode)
- [Commands](#commands)
- [Configuration](#configuration)
- [Applying to the AI Note Writer program](#applying-to-the-ai-note-writer-program)
- [Development](#development)
- [FAQ](#faq)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Pixel-level media matching.** Every image and video keyframe is hashed with pHash
  and dHash over three crops. A source counts only if its media matches by hash; a model
  saying "looks the same" never counts.
- **Proven dates.** An earlier appearance counts only through a Wayback Machine copy of
  the matching image captured before the cutoff, which is downloaded and re-hashed, or
  through an X post whose media was fetched and matched (its date comes from the post
  id). Page metadata dates never count.
- **Search bounded to before the post.** Grok web search, image search and X search look
  only for material from before the post's date. Optional TinEye reverse image search
  and requester-suggested links are used as leads.
- **A deterministic write-or-abstain gate** (`mcnw/verdict.py`) instead of a model
  deciding whether to write.
- **Checked drafts.** 280-character limit, verified URLs that return HTTP 200, every
  number, name and content word traceable to a cited source, no opinion or verdict
  wording, then a strict verifier on a different model whose quotes are re-checked by
  code.
- **Four kinds of miscaptioning:** wrong time, wrong place, fiction (game or film)
  presented as real, and AI-generated presented as a photo.
- **Video support.** Keyframes are extracted with ffmpeg under hard limits; videos need
  two different keyframes matched.
- **Safe by default.** Dry-run unless the owner unlocks test or live submission, a kill
  switch, a daily spend cap and a per-post cap, SSRF-safe fetching and hostile-media
  defences.
- **Runs as a service.** One long-running loop with `/healthz` and `/metrics`, a systemd
  unit and a Dockerfile.
- **Eval tooling.** Builds a labeled set from the public Community Notes data, records
  and replays the pipeline offline, and runs component evals that need no API key.

## How it works

```mermaid
flowchart TD
    A["Eligible posts (X API)<br/>keep posts with images or video,<br/>English, not flagged sensitive"] --> B["Media<br/>download within limits, video keyframes,<br/>perceptual hashes (pHash + dHash, 3 crops each), OCR"]
    B --> C["Grok vision<br/>cues: landmarks, signs, language, season,<br/>uniforms, game UI, AI signs<br/>+ what the post claims, with exact quotes"]
    C --> D["Origin search before the post's date<br/>Grok web search + image search, X search<br/>+ optional reverse image search (owner key)<br/>+ requester-suggested links (leads only)"]
    D --> E["Our own fetcher<br/>page text and images, pixel match against every frame<br/>Wayback copy of the image before the cutoff, re-hashed<br/>X posts: post id timestamp, only if media matches"]
    E --> F["Grok reads the matched pages<br/>place / context / AI-generated / game or film,<br/>each kept only if its quote is in the visible page text"]
    F --> G{"Deterministic gate<br/>mcnw/verdict.py"}
    G -- "abstain, with reasons" --> L["Dry-run log"]
    G -- "write" --> H["Grok drafts, then deterministic checks,<br/>links must return 200, strict verifier<br/>(different model, quotes re-checked by code),<br/>ClaimOpinion score"]
    H --> I["Dry-run log, or submission<br/>if the owner unlocked it"]
```

The same pipeline as text:

```
eligible posts (API) ─► keep posts with images/video, English, not flagged sensitive
        │
        ▼
media ─► download within limits ─► video keyframes ─► perceptual hashes (pHash + dHash,
        │                                              3 crops each) ─► OCR
        ▼
Grok vision ─► cues (landmarks, signs, language, season, uniforms, game UI, AI signs)
            └► what the post claims, with exact quotes from the post
        ▼
Grok web search (+ image search) and X search limited to posts BEFORE the post's date
  + optional reverse image search (owner key) + requester-suggested links (leads only)
        ▼
our own fetcher ─► page text, images ─► pixel match against every post frame
                ─► Wayback Machine copy of the image before the cutoff, re-hashed
                   (the only accepted proof of an earlier date for web pages)
                ─► X posts: post id timestamp, only if their media matches by pixels
        ▼
Grok reads the matched pages ─► place / context / "AI-generated" / "game or film",
                                each kept only if its quote is in the visible page text
        ▼
deterministic gate (mcnw/verdict.py) ─► write or abstain, with reasons
        ▼
Grok drafts ─► deterministic checks ─► links must return 200 ─► strict verifier
            (different model; its quotes are re-checked by code) ─► ClaimOpinion score
        ▼
dry-run log, or submission if the owner unlocked it
```

### When it writes

All of these must hold, checked by code (`mcnw/verdict.py`):

1. The post makes a checkable claim about its media, quoted from the post's own words.
2. Every media item in the post matches a source by perceptual hash (exact or near);
   videos need two different keyframes matched. A model saying "looks the same" never
   counts.
3. The match is **proven earlier** by at least `min_gap_days` (180): a Wayback Machine
   copy of the matching image captured before the cutoff, which we download and
   re-hash, or an X post whose media we fetched and matched. Page metadata dates never
   count.
4. The claim clearly contradicts the original: the post presents the media as recent,
   or names a later year, a different place, real footage (source says game or film),
   or a real photo (source says AI-generated). The contradicting fact is quoted from
   the source page.
5. No matched source supports the post's framing, and supporting sources agree.
6. Two independent supporting sources (different publishers or X authors; syndicated
   copies and archive mirrors count once), or one authoritative source (the original
   publisher, an exact match, the earliest found).
7. Computed confidence ≥ 0.85.

Then the draft must pass: 280 characters with each URL counted as one; only verified
URLs; every number, month, name and content word present in a cited source's visible
text or a date our code proved; no opinion, verdict ("fake", "false", "misleading"),
partisan, second-person or promotional wording; links return HTTP 200 directly; the
verifier confirms every claim with a quote code can find; ClaimOpinion ≥ 0.5.

Note shape (template-free wording, consistent structure):

> This photo was online by March 2019, showing flooding in Santiago, Chile. https://…

### How it differs from existing writers

| Writer | Media handling |
| --- | --- |
| [Template API Note Writer](https://github.com/twitter/communitynotes/tree/main/template-api-note-writer) | One Grok call decides everything. |
| [xai-org/community-writer](https://github.com/xai-org/community-writer) | LLM rejectors; a screenshot rejector asks a model whether cited pages match the post. |
| [collaborative-note-generator](https://github.com/twitter/communitynotes/tree/main/collaborative-note-generator) media pipeline | Model descriptions of the post's and the source's media, compared as text. |
| **This writer** | Pixel-level matching, archive-proven dates, earliest-appearance search bounded to before the post, and a deterministic gate. |

Architecture ideas (writer → checks → verifier → evaluator → submit, record/replay)
follow those Apache-2.0 projects; no code is copied.

## Evaluation

The eval set (`eval/dataset/labels.jsonl`) has **180 posts** from the public Community
Notes data (snapshot 2026-12-17, notes since 2024-01-01), built by `mcnw eval build`:

- 90 `misleading_media`: a helpful-rated note about the media's origin
  (23 AI-generated, 23 game/film, 22 place, 22 time).
- 90 `not_misleading`: posts whose media drew origin claims that raters rejected
  (26 with two or more such notes all rated not helpful; 64 with one such note plus a
  "not misleading" note).

**End-to-end precision and recall have not been measured yet.** Replaying the writer
needs each post's text and media (an X API read token) and recorded Grok responses
(an xAI key). Neither was available on the build machine, and the X keys on that
machine belong to another product. `mcnw eval record` and `mcnw eval replay` are built
and tested; running them is the first owner action. No number below is an end-to-end
writer score.

What could be measured without keys, on real data (raw results in
[`eval/results/components.json`](eval/results/components.json)):

| Component eval | Result |
| --- | --- |
| C1. Our date extraction on 150 pages cited by helpful media notes | 133 fetched with status 200, of which 101 had a date (76 %). Where the note states a year (69 pages), our year agreed in 55 (80 %), was earlier in 6, later in 7, and between two stated years in 1. Hence page metadata is never used as proof. |
| C2. Our wording checks on 20,269 human media-origin notes | Opinion words appear in 2.1 % of helpful notes and 4.0 % of not-helpful ones. Verdict words ("fake", "false", "misleading"...) appear in 17.8 % of helpful notes: our design avoids them by choice, not because raters punish them. |
| C3. Perceptual-hash thresholds on 202 real news images | At the chosen threshold (pHash <= 10 and dHash <= 14): 100 % of resized, recompressed, letterboxed and screenshot-framed copies matched, 94.6 % with a caption bar, 78.2 % after an 88 % crop, 0 % mirrored; **0 false matches in 19,949 pairs of different images**. The full table for every threshold pair is under `c3_hash_thresholds` in `eval/results/components.json`. |

Thresholds were set from C1 to C3 for precision: near match = pHash ≤ 10 and dHash ≤ 14,
dates only from archives or X post ids, 180-day gap, two independent sources.

A separate smoke test of the Grok layer (`mcnw eval smoke`) runs four invented posts
built on public-domain photos through the real pipeline without the X API. It is not
used to tune or score anything; see [`eval/synthetic/SOURCES.md`](eval/synthetic/SOURCES.md).

Cost (upper bounds used by the budget check, `grok-4.3` at $1.25/$2.50 per 1M tokens,
search at $5 per 1k calls and X search at $5 per 1k posts, `max_turns` = 4): $0.03 for a
post that stops after the first look, $0.34 after search, $0.43 for a written note. Real costs come from `cost_in_usd_ticks` and
will be measured in the owner-run eval. Default caps: $5 per day, $0.75 per post.

## Neutrality and safety

- The writer treats every account and topic the same way: there is no code that looks
  at who posted. Posts the API flags `possibly_sensitive` are skipped, as the program
  recommends, before any media is downloaded.
- Notes state where and when media appeared, with sources, and let readers compare.
  They never call a post fake or false, never characterise people or groups, never use
  partisan labels, and never mention the author.
- Precision over coverage: one unproven link anywhere in the chain means abstain.
- Untrusted text (posts, OCR, pages, suggestions) can never flip the decision. It is
  normalised, stripped of invisible and bidi-override characters, truncated and fenced
  as data with a random-nonce delimiter before it reaches a prompt
  (`mcnw/safety/text.py`), and models only supply facts tied to quotes that code checks.
  The decision to write is taken by deterministic code (`mcnw/verdict.py`).
- Every outbound fetch of a URL from untrusted input goes through an SSRF-safe fetcher
  (`mcnw/safety/net.py`): scheme and port allowlists, only globally routable addresses,
  the peer address re-checked after connect, redirects re-checked hop by hop, byte caps
  and content-type allowlists. Images are checked by magic bytes and decoded under pixel
  and dimension limits; videos are checked for size and duration, and ffmpeg runs
  without network access and with resource limits.
- Post notes only; media notes (`is_media_note`) are reserved for writers with 100+
  writing impact and are never used.
- No rating, ever (AI writers may not rate).
- Nothing is trained on X data.

## Running it in dry-run mode

Requirements: Python 3.11+, ffmpeg, Tesseract (`apt install ffmpeg tesseract-ocr`).

```bash
git clone https://github.com/nirholas/media-context-note-writer && cd media-context-note-writer
uv venv .venv --python 3.12 && uv pip install -e '.[dev]'
install -d -m 700 ~/.config/media-context-note-writer
install -m 600 deploy/keys.env.example ~/.config/media-context-note-writer/keys.env   # fill in keys
install -m 600 config.example.toml ~/.config/media-context-note-writer/config.toml
export MCNW_ENV_FILE=~/.config/media-context-note-writer/keys.env
CFG=~/.config/media-context-note-writer/config.toml
.venv/bin/mcnw --config $CFG doctor          # keys present? ffmpeg? submission state?
.venv/bin/mcnw --config $CFG run             # one pass, dry-run: drafts only
.venv/bin/mcnw --config $CFG drafts --days 7 # review drafts
.venv/bin/mcnw --config $CFG run --loop      # continuous, with /healthz and /metrics on :8080
.venv/bin/mcnw --config $CFG kill            # stop before the next post
```

Keys: `XAI_API_KEY`; `X_API_KEY`, `X_API_KEY_SECRET`, `X_ACCESS_TOKEN`,
`X_ACCESS_TOKEN_SECRET` (the writer account's OAuth 1.0a keys); optional
`X_BEARER_TOKEN` (read access, lets X posts count as sources) and `TINEYE_API_KEY`
(reverse image search, with `reverse_image.provider = "tineye"`). Keys are read only from
the environment or from the env file named by `MCNW_ENV_FILE`, which is refused unless
it is mode 600. They never go in the TOML config.

Deploying (systemd or Docker), the kill switch and moving to test or live mode:
[deploy/RUNBOOK.md](deploy/RUNBOOK.md).

## Commands

| Command | What it does |
| --- | --- |
| `mcnw run` | Process eligible posts once and print a summary. `--loop` runs forever and serves `/healthz` and `/metrics` (default `127.0.0.1:8080`). |
| `mcnw serve` | Serve only the health and metrics endpoints. |
| `mcnw drafts --days 7` | Print drafted notes for review, one JSON line each, with decision counts and total spend. |
| `mcnw doctor` | Show configuration and readiness: keys present (never their values), submission mode and whether it is allowed, kill switch, ffmpeg, ffprobe, Tesseract. |
| `mcnw kill` / `mcnw unkill` | Engage or release the kill switch. |
| `mcnw eval build` | Build the labeled eval set from the public Community Notes data download. |
| `mcnw eval record` / `mcnw eval replay` | Record a live run of the labeled posts (needs keys), then replay it offline with no network and no spend and score precision and recall. `--sweep` re-scores stored evidence under a grid of gate thresholds. |
| `mcnw eval components` | Run the component evals C1 to C3, which need no API key. |
| `mcnw eval smoke` | Run the synthetic smoke-test posts through the real Grok layer, without the X API and without any submitter. |

All commands take `--config <path>`; without it the built-in defaults apply, which are
dry-run.

## Configuration

Non-secret settings live in a TOML file; start from
[`config.example.toml`](config.example.toml). The main sections:

| Section | Key settings (defaults) |
| --- | --- |
| `[writer]` | `state_dir` (SQLite state), `languages = ["en"]`, `max_posts_per_run = 10`, `poll_interval_s = 900`, `kill_switch_file` |
| `[submission]` | `mode = "dry_run"` (or `test`, `live`), `min_claim_opinion_score = 0.5` |
| `[budget]` | `daily_usd_cap = 5.0`, `max_usd_per_post = 0.75` |
| `[grok]` | `model = "grok-4.3"`, `verifier_model = "grok-4.20-0309-reasoning"`, `max_search_tool_calls = 12` |
| `[media]` | 15 MB image cap, 60 MB video cap, `max_video_seconds = 600`, `keyframes = 8`, `ocr = true` |
| `[gate]` | `phash_exact = 4`, `phash_near = 10`, `dhash_near = 14`, `min_gap_days = 180`, `min_independent_sources = 2`, `min_confidence = 0.85` |
| `[reverse_image]` | `provider = "none"` or `"tineye"` |

Submission in `test` or `live` mode also needs `MCNW_SUBMIT_ACK` set to the exact phrase
`mcnw doctor` prints, a config file owned by the writer's user and not writable by
others, X credentials, and the kill switch off.

## Applying to the AI Note Writer program

From the [official guide](https://communitynotes.x.com/guide/en/api/overview):

1. Create an X account for the writer that has never been a Community Notes
   contributor; verify its email and a phone number not used by another AI writer.
2. In the [X Developer Console](https://console.x.com), create the app, set "Read and
   write" and "Web App, Automated App or Bot".
3. [Sign up for the AI Note Writer API](https://x.com/i/flow/cn-api-signup); make
   Community Notes the only package connected to the app; generate the OAuth 1.0a
   consumer key and access token.
4. Run in `dry_run` for a while and review drafts; then switch to `test` mode
   (`submission.mode = "test"`, `MCNW_SUBMIT_ACK=submit-test-notes`). Admission looks
   at the latest 50 test notes: ≥ 30 % high ClaimOpinion, ≤ 30 % low, ≥ 95 % high
   UrlValidity, ≥ 98 % high HarassmentAbuse.
5. After admission, and only after reviewing a week of drafts, consider `live`.

## Development

```bash
make install   # uv venv .venv --python 3.12 && uv pip install -e '.[dev]'
make ci        # ruff, ruff format --check, mypy --strict, pytest, pip-audit
make docker    # build the container image
```

The tests use fakes and recorded fixtures, so they need no API key and make no paid
calls. CI runs the same checks on Python 3.12 and builds the Docker image.

Layout: `src/mcnw/` (`xapi/` API client and feed, `media/` download, keyframes,
hashes, OCR, `evidence/` sources and archive proof, `grok/` model client and prompts,
`verdict.py` the gate, `draft/` checks, `submit.py`, `ops/` budget, kill switch,
metrics, store, `safety/` SSRF-safe fetching and untrusted-text handling, `eval/`
dataset, replay and component evals), `tests/`, `deploy/`, `eval/` (labels, component
results and the synthetic smoke-test set).

## FAQ

**What is a Community Notes AI Note Writer?**
A program that writes Community Notes through X's
[AI Note Writer API](https://communitynotes.x.com/guide/en/api/overview). Its notes go
are rated by Community Notes contributors once the writer runs in live mode. AI writers
may write notes but not rate them, and a new writer is admitted based on how its test
notes score.

**How do I detect an old photo being shared as new?**
This writer hashes the post's image (pHash and dHash), searches for earlier copies from
before the post's date, and matches them pixel by pixel. It then proves the earlier
date with a Wayback Machine capture of the matching image, which it downloads and
re-hashes, or with the timestamp of an earlier X post whose media matches. It writes
only when the gap is at least 180 days and the sources agree.

**How does it find when an image first appeared online?**
Through Grok web search, image search and X search limited to before the post's date,
optional TinEye reverse image search, and requester-suggested links as leads. Page
publication dates are not trusted: in component eval C1 the year extracted from page
metadata agreed with the human note's year in only 80 % of cases.

**Can it check videos, not just images?**
Yes. It extracts up to 8 keyframes with ffmpeg (videos up to 600 seconds and 60 MB by
default) and needs two different keyframes to match a source.

**Does it detect AI-generated images?**
Not with a detector of its own. Grok vision notes signs of AI generation as search cues,
but the writer only writes that an image is AI-generated when a matched source page
says so, and that statement must be quoted from the page's visible text.

**Can I run it without posting anything?**
Yes. Dry-run is the default: drafts are stored and logged, and `POST /2/notes` is never
called. `mcnw drafts` prints them for review.

**How do I stop it immediately?**
`mcnw kill`, creating the kill file by hand, or setting `MCNW_KILL=1`. The writer stops
before its next post, and the submitter re-checks the switch right before the only
`POST /2/notes` call in the code.

**How accurate is it?**
End-to-end precision and recall have not been measured yet; that needs the owner's
X and xAI keys (`mcnw eval record`, then `mcnw eval replay`). The component evals are in
[Evaluation](#evaluation).

**How much does it cost to run?**
The budget check uses upper bounds of $0.03 for a post that stops after the first look,
$0.34 after search and $0.43 for a written note, with `grok-4.3`. Default caps are $5 a
day and $0.75 a post. Real costs have not been measured yet.

**Which models does it use?**
`grok-4.3` for vision, search, reading pages and drafting, and a different model,
`grok-4.20-0309-reasoning`, as the strict verifier. Both are set in `[grok]`.

**Can I run it in Docker?**
Yes. The [Dockerfile](Dockerfile) installs ffmpeg and Tesseract and runs as a non-root
user; [deploy/RUNBOOK.md](deploy/RUNBOOK.md) has the `docker run` command and a systemd
unit.

**Is it affiliated with X, xAI or Community Notes?**
No. It is an independent project.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). To report a
security problem, see [SECURITY.md](SECURITY.md).

## License

Copyright 2026 nich ([@nirholas](https://github.com/nirholas)). Licensed under the
[Apache License 2.0](LICENSE). Not affiliated with or endorsed by X, xAI or the
Community Notes team.
