# Security policy

## Reporting a vulnerability

Please don't report security problems in public issues. Report them privately through GitHub's
[private vulnerability reporting](https://github.com/nirholas/media-context-note-writer/security/advisories/new).
Include the steps to reproduce the problem and its impact.

## Scope

The writer reads attacker-controlled posts, media, web pages and search results, holds xAI and X API keys, and
can post notes under its owner's account once unlocked. Problems that are in scope include:

- submitting a note, or calling `POST /2/notes`, without the owner's unlock (`submission.mode`, the exact
  `MCNW_SUBMIT_ACK` phrase and the kill switch)
- untrusted text (post text, OCR, page text, search snippets, requester suggestions) changing the write-or-abstain
  decision or getting unverified claims or URLs into a note
- server-side request forgery: making `SafeFetcher` reach private, loopback, link-local or metadata addresses,
  including through redirects or DNS rebinding
- hostile images or videos that escape the decoding limits, make ffmpeg read local files or the network, or
  exhaust memory or CPU
- leaking API keys through logs, `mcnw doctor`, `/healthz`, `/metrics` or stored state
- bypassing the daily or per-post spend caps

## Supported versions

Only the latest commit on `main` is supported.
