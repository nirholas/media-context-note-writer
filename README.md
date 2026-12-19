# Media Context Note Writer

A specialist [Community Notes AI Note Writer](https://communitynotes.x.com/guide/en/api/overview)
for posts that pair **real media with a false story**:

- an old photo passed off as today's news;
- a video from one place captioned as another;
- game footage or a film scene presented as real;
- an AI-generated image presented as a photograph.

It finds where the media first appeared, proves when it existed, compares that with
what the post says, and drafts a short, neutral, sourced note **only when the evidence
is strong**. Otherwise it stays silent and logs why. It is **dry-run by default**: it
never submits a note until its owner explicitly unlocks submission.

Status: built, tested and reviewed; not yet admitted to the AI Note Writer program and
not yet run against live posts (see [Evaluation](#evaluation)).

## How it works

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

What could be measured without keys, on real data:

| Component eval | Result |
| --- | --- |
| C1. Our date extraction on 150 pages cited by helpful media notes | 133 fetched with status 200, of which 101 had a date (76 %). Where the note states a year (69 pages), our year agreed in 55 (80 %), was earlier in 6, later in 7, and between two stated years in 1. Hence page metadata is never used as proof. |
| C2. Our wording checks on 20,269 human media-origin notes | Opinion words appear in 2.1 % of helpful notes and 4.0 % of not-helpful ones. Verdict words ("fake", "false", "misleading"...) appear in 17.8 % of helpful notes: our design avoids them by choice, not because raters punish them. |
| C3. Perceptual-hash thresholds on 202 real news images | At the chosen threshold (pHash <= 10 and dHash <= 14): 100 % of resized, recompressed, letterboxed and screenshot-framed copies matched, 94.6 % with a caption bar, 78.2 % after an 88 % crop, 0 % mirrored; **0 false matches in 19,949 pairs of different images**. Full table in `LEDGER.md`. |

Thresholds were set from C1 to C3 for precision: near match = pHash ≤ 10 and dHash ≤ 14,
dates only from archives or X post ids, 180-day gap, two independent sources.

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
- Untrusted text (posts, OCR, pages, suggestions) can never flip the decision: see
  [SECURITY-REVIEW.md](SECURITY-REVIEW.md).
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
(reverse image search, with `reverse_image.provider = "tineye"`).

Deploying (systemd or Docker), the kill switch and moving to test or live mode:
[deploy/RUNBOOK.md](deploy/RUNBOOK.md).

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
make ci        # ruff, ruff format --check, mypy --strict, pytest, pip-audit
```

Layout: `src/mcnw/` (`xapi/` API client and feed, `media/` download, keyframes,
hashes, OCR, `evidence/` sources and archive proof, `grok/` model client and prompts,
`verdict.py` the gate, `draft/` checks, `submit.py`, `ops/` budget, kill switch,
metrics, store, `eval/` dataset, replay and component evals), `tests/`, `deploy/`.

Decisions, evidence and open items: [LEDGER.md](LEDGER.md).

## License

Apache-2.0. Not affiliated with or endorsed by X, xAI or the Community Notes team.
