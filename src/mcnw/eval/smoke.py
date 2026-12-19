"""Smoke test of the Grok layer on synthetic posts, without the X API.

``mcnw eval smoke`` reads a small set of invented posts whose media are local image files
(``eval/synthetic/posts.json``), runs each through the real pipeline (our media handling,
the five Grok calls, our source verification and the deterministic gate), and reports,
per model call, the request purpose, model, latency, the API's own reported cost, token
and tool counts, and the pre-call budget estimate next to it.

With ``--direct-stages`` it also exercises the later stages on a known source page per
post (``truth.source_page``) even when the gate abstains, which the miscaptioned set
usually does (it needs archived image bytes and two independent sources):

* ``context`` on that page, if our hashes match it;
* ``draft`` (plus our deterministic checks and link check) and the strict ``verify`` on a
  verdict *forced* for the test, clearly labelled as such in the report;
* ``verify`` on a deliberately wrong note (``truth.wrong_note``): the verifier must fail it.

Submission is never involved: the smoke test builds no submitter and no X client.
Grok mode ``record`` saves every raw response under ``--fixtures`` for ``replay``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mcnw.config import GrokConfig, Settings, load_secrets, load_settings
from mcnw.grok.client import Transport, estimate_cost, extract_citations, response_cost
from mcnw.models import (
    ContradictionType,
    MatchGrade,
    Media,
    Post,
    PostClaim,
    PostWithContext,
    Verdict,
    VisualCues,
)
from mcnw.safety.net import FetchError, FetchResult

SYNTHETIC_SCHEME = "synthetic://"


class SyntheticMedia(BaseModel):
    file: str
    alt_text: str | None = None


class SyntheticTruth(BaseModel):
    label: str
    contradiction: str = "none"
    original: str = ""
    source_page: str = ""
    wrong_note: str = ""


class SyntheticPost(BaseModel):
    id: str
    created_at: datetime
    text: str
    media: list[SyntheticMedia] = Field(default_factory=list)
    truth: SyntheticTruth


def load_posts(path: str | Path) -> tuple[list[SyntheticPost], Path]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return [SyntheticPost.model_validate(x) for x in data["posts"]], p.parent


def to_post(sp: SyntheticPost, base: Path) -> tuple[PostWithContext, dict[str, Path]]:
    """A PostWithContext whose media URLs point at local files via ``synthetic://``."""
    files: dict[str, Path] = {}
    media = []
    for i, m in enumerate(sp.media):
        url = f"{SYNTHETIC_SCHEME}{sp.id}/{i}"
        files[url] = (base / m.file).resolve()
        media.append(Media(media_key=f"{sp.id}_{i}", media_type="photo", url=url, alt_text=m.alt_text))
    post = Post(post_id=sp.id, created_at=sp.created_at, text=sp.text, lang="en", media=media)
    return PostWithContext(post=post), files


class LocalMediaFetcher:
    """Serves the synthetic posts' media from disk; every other URL goes to the real
    (SSRF-safe) fetcher unchanged."""

    def __init__(self, inner: Any, files: dict[str, Path]) -> None:
        self.inner = inner
        self.files = files

    def fetch(self, url: str, **kwargs: Any) -> FetchResult:
        if not url.startswith(SYNTHETIC_SCHEME):
            result: FetchResult = self.inner.fetch(url, **kwargs)
            return result
        path = self.files.get(url)
        if path is None:
            raise FetchError("fixture_missing", url[:80])
        body = path.read_bytes()
        if len(body) > int(kwargs.get("max_bytes", len(body))):
            raise FetchError("too_large", url[:80])
        return FetchResult(
            url=url, final_url=url, status=200, content_type="image/jpeg", body=body, headers={}, redirects=[]
        )


class MeteredTransport:
    """Wraps a transport and keeps one record per model call: what the API reported
    (cost ticks, tokens, tool usage) next to our pre-call estimate and the latency."""

    def __init__(self, inner: Transport, cfg: GrokConfig) -> None:
        self.inner = inner
        self.cfg = cfg
        self.calls: list[dict[str, Any]] = []
        self.current_post: str | None = None
        self.is_replay = bool(getattr(inner, "is_replay", False))

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        purpose = str(((payload.get("text") or {}).get("format") or {}).get("name", "?"))
        rec: dict[str, Any] = {
            "post": self.current_post,
            "purpose": purpose,
            "model": payload.get("model"),
            "tools": [t.get("type") for t in payload.get("tools", [])],
            "estimate_usd": round(estimate_cost(payload, self.cfg), 5),
        }
        started = time.monotonic()
        try:
            data = self.inner.send(payload)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            rec["seconds"] = round(time.monotonic() - started, 2)
            self.calls.append(rec)
            raise
        usage = data.get("usage") or {}
        details = usage.get("server_side_tool_usage_details") or {}
        rec.update(
            {
                "seconds": round(time.monotonic() - started, 2),
                "status": data.get("status"),
                "cost_usd": round(response_cost(data, self.cfg), 6),
                "cost_reported": isinstance(usage.get("cost_in_usd_ticks"), int | float),
                "input_tokens": usage.get("input_tokens"),
                "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                "web_search_calls": details.get("web_search_calls"),
                "x_search_calls": details.get("x_search_calls"),
                "x_posts_fetched": details.get("x_posts_fetched"),
                "citations": len(extract_citations(data)),
            }
        )
        self.calls.append(rec)
        return data


def _source_summary(src: Any) -> dict[str, Any]:
    return {
        "url": src.final_url or src.url,
        "found_by": src.found_by,
        "fetched": src.fetched,
        "fetch_error": src.fetch_error,
        "match": src.match.value,
        "best_phash": src.best_phash_distance,
        "best_dhash": src.best_dhash_distance,
        "date_proof": src.date_proof.value,
        "earliest_evidence_at": src.earliest_evidence_at.isoformat() if src.earliest_evidence_at else None,
        "published_at": src.published_at.isoformat() if src.published_at else None,
        "original_place": src.original_place,
        "original_context": src.original_context,
        "original_date_text": src.original_date_text,
        "supports_post_claim": src.supports_post_claim,
        "place_conflicts_with_post": src.place_conflicts_with_post,
    }


def direct_stages(pipeline: Any, pwc: PostWithContext, sp: SyntheticPost, claim: PostClaim, media: Any) -> dict[str, Any]:
    """Run context, draft and verify on the post's known source page (see module doc)."""
    out: dict[str, Any] = {"source_page": sp.truth.source_page}
    post_hashes = [h for pm in media for h in pm.evidence.hashes]
    rec = pipeline.s.verifier.verify(sp.truth.source_page, post_hashes, pwc.post.created_at)
    rec.found_by = ["smoke_direct"]
    if rec.match not in (MatchGrade.exact, MatchGrade.near):
        out["skipped"] = f"no pixel match on the source page (match={rec.match.value})"
        out["source"] = _source_summary(rec)
        return out
    out["places_conflict"] = pipeline.context_stage(pwc, claim, [rec])
    out["source"] = _source_summary(rec)
    url = rec.final_url or rec.url
    contradiction = ContradictionType(sp.truth.contradiction)
    forced = Verdict(
        post_id=pwc.post.post_id,
        claim=claim,
        match=rec.match,
        original_date=rec.earliest_evidence_at,
        original_place=rec.original_place,
        original_context=rec.original_context,
        sources=[rec],
        supporting_urls=[url],
        contradiction=contradiction if contradiction is not ContradictionType.none else ContradictionType.place,
        contradicts=True,
        write=True,
    )
    note, failures = pipeline.draft_stage(pwc, forced)
    out["forced_verdict"] = "FORCED FOR THE SMOKE TEST: the real gate did not approve this note"
    out["draft"] = note.text if note else None
    out["draft_checks"] = note.checks if note else None
    out["draft_failures"] = failures
    if sp.truth.wrong_note:
        wrong = pipeline.verify_stage(pwc, sp.truth.wrong_note.replace(sp.truth.source_page, url), [rec])
        out["wrong_note"] = sp.truth.wrong_note
        out["wrong_note_verifier_failures"] = wrong
        out["wrong_note_rejected"] = bool(wrong)
    return out


def run_smoke(app: Any, posts: list[SyntheticPost], base: Path, direct: bool) -> dict[str, Any]:
    pipeline = app.pipeline
    grok = pipeline.s.grok
    metered: MeteredTransport = grok.transport
    files: dict[str, Path] = {}
    pwcs = []
    for sp in posts:
        pwc, f = to_post(sp, base)
        files.update(f)
        pwcs.append(pwc)
    pipeline.s.fetcher = LocalMediaFetcher(pipeline.s.fetcher, files)

    # Keep what the describe and media stages produced, for the direct stages.
    seen: dict[str, Any] = {}
    orig_describe, orig_media = pipeline.describe_stage, pipeline.media_stage

    def describe_and_keep(pwc: PostWithContext, media: Any) -> tuple[VisualCues, PostClaim]:
        cues, claim = orig_describe(pwc, media)
        seen[pwc.post.post_id] = {**seen.get(pwc.post.post_id, {}), "cues": cues, "claim": claim}
        return cues, claim

    def media_and_keep(pwc: PostWithContext) -> Any:
        media = orig_media(pwc)
        seen[pwc.post.post_id] = {**seen.get(pwc.post.post_id, {}), "media": media}
        return media

    setattr(pipeline, "describe_stage", describe_and_keep)  # noqa: B010 - instance-level wrap for the report
    setattr(pipeline, "media_stage", media_and_keep)  # noqa: B010
    report: list[dict[str, Any]] = []
    for sp, pwc in zip(posts, pwcs, strict=True):
        metered.current_post = sp.id
        started = time.monotonic()
        outcome = pipeline.process(pwc)
        got = seen.get(sp.id, {})
        row: dict[str, Any] = {
            "post": sp.id,
            "label": sp.truth.label,
            "decision": outcome.decision.value,
            "reasons": outcome.reasons,
            "note": outcome.note.text if outcome.note else None,
            "seconds": round(time.monotonic() - started, 1),
        }
        if "claim" in got:
            row["claim"] = got["claim"].model_dump()
            row["search_queries"] = got["cues"].search_queries
        if outcome.verdict is not None:
            row["sources"] = [_source_summary(s) for s in outcome.verdict.sources]
            row["contradiction"] = outcome.verdict.contradiction.value
        if direct and sp.truth.source_page and "claim" in got and "media" in got:
            good = [pm for pm in got["media"] if pm.evidence.ok]
            try:
                row["direct"] = direct_stages(pipeline, pwc, sp, got["claim"], good)
            except Exception as exc:  # noqa: BLE001 - report the failure, keep the run going
                row["direct"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        row["calls"] = [c for c in metered.calls if c["post"] == sp.id]
        row["cost_usd"] = round(sum(float(c.get("cost_usd") or 0) for c in row["calls"]), 6)
        report.append(row)
    by_purpose: dict[str, dict[str, Any]] = {}
    for c in metered.calls:
        b = by_purpose.setdefault(c["purpose"], {"calls": 0, "cost_usd": 0.0, "seconds": [], "estimate_usd": 0.0})
        b["calls"] += 1
        b["cost_usd"] += float(c.get("cost_usd") or 0)
        b["estimate_usd"] = max(b["estimate_usd"], float(c.get("estimate_usd") or 0))
        b["seconds"].append(c.get("seconds"))
    for b in by_purpose.values():
        b["mean_cost_usd"] = round(b["cost_usd"] / b["calls"], 5)
        b["max_estimate_usd"] = round(b.pop("estimate_usd"), 5)
        b["cost_usd"] = round(b["cost_usd"], 5)
    return {
        "posts": report,
        "by_purpose": by_purpose,
        "total_cost_usd": round(sum(float(c.get("cost_usd") or 0) for c in metered.calls), 5),
        "errors": [c for c in metered.calls if "error" in c],
    }


def smoke_main(argv: list[str] | None = None) -> int:
    from mcnw.app import build_app

    p = argparse.ArgumentParser(prog="mcnw eval smoke")
    p.add_argument("--posts", default="eval/synthetic/posts.json")
    p.add_argument("--config", default=None)
    p.add_argument("--grok", choices=["live", "record", "replay"], default="record")
    p.add_argument("--fixtures", default="eval/fixtures/smoke/grok")
    p.add_argument("--only", default="", help="comma-separated post ids")
    p.add_argument("--direct-stages", action="store_true")
    p.add_argument("--out", default="eval/results/smoke.json")
    args = p.parse_args(argv)
    settings: Settings = load_settings(args.config)
    secrets = load_secrets()
    if args.grok != "replay" and secrets.xai_api_key is None:
        print("XAI_API_KEY is required for a live smoke test", file=sys.stderr)
        return 2
    # Never touch X: no submission, no X client, no X read token.
    secrets = secrets.model_copy(
        update={
            "x_api_key": None,
            "x_api_key_secret": None,
            "x_access_token": None,
            "x_access_token_secret": None,
            "x_bearer_token": None,
        }
    )
    posts, base = load_posts(args.posts)
    if args.only:
        wanted = set(args.only.split(","))
        posts = [sp for sp in posts if sp.id in wanted]
    app = build_app(settings, secrets, grok_mode=args.grok, fixtures_dir=args.fixtures)
    if app.pipeline.s.grok is None:
        print("no model configured", file=sys.stderr)
        return 2
    app.pipeline.s.evaluate_note = None
    app.pipeline.s.grok.transport = MeteredTransport(app.pipeline.s.grok.transport, settings.grok)
    result = run_smoke(app, posts, base, args.direct_stages)
    result["grok_mode"] = args.grok
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("by_purpose", "total_cost_usd")}, indent=1, default=str))
    return 0
