"""End-to-end replay eval.

``mcnw eval record``  (owner, needs keys) fetches each labeled post through the X API,
runs the full pipeline live, and saves every model response and every HTTP body the
pipeline read under ``eval/fixtures/`` (gitignored: X content and third-party pages
are not redistributed).

``mcnw eval replay`` re-runs the pipeline from those fixtures only, with no network and
no spend, and scores it against the labels:

* a **true positive** is a note written on a ``misleading_media`` post whose stated
  original year agrees with the helpful human note (when that note gives a year);
* a **false positive** is a note on a ``not_misleading`` post, or a note on a
  ``misleading_media`` post that contradicts the human note's year;
* precision = TP / (TP + FP), recall = TP / positives, abstain rate = abstains / posts.

``--sweep`` re-scores the stored evidence under a grid of gate thresholds without any
model call, which is how the thresholds are tuned for precision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any

from mcnw.config import GateConfig, Settings, load_secrets, load_settings
from mcnw.evidence.pages import registrable_domain
from mcnw.media.phash import grade
from mcnw.models import Decision, PostClaim, PostWithContext, SourceRecord
from mcnw.safety.net import FetchError, FetchResult, SafeFetcher
from mcnw.verdict import decide
from mcnw.xapi.eligible import parse_eligible_response

FIXTURES = Path("eval/fixtures")


def _key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()


class RecordingFetcher:
    """Wraps SafeFetcher; saves each successful body for replay."""

    def __init__(self, inner: SafeFetcher, directory: Path) -> None:
        self.inner = inner
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def fetch(self, url: str, **kwargs: Any) -> FetchResult:
        try:
            res = self.inner.fetch(url, **kwargs)
        except FetchError as exc:
            (self.dir / f"{_key(url)}.err").write_text(exc.reason, encoding="utf-8")
            raise
        meta = {
            "url": res.url,
            "final_url": res.final_url,
            "status": res.status,
            "content_type": res.content_type,
            "headers": res.headers,
            "redirects": res.redirects,
        }
        (self.dir / f"{_key(url)}.json").write_text(json.dumps(meta), encoding="utf-8")
        (self.dir / f"{_key(url)}.body").write_bytes(res.body)
        return res


class ReplayFetcher:
    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def fetch(self, url: str, **kwargs: Any) -> FetchResult:
        meta_p = self.dir / f"{_key(url)}.json"
        if not meta_p.exists():
            err = self.dir / f"{_key(url)}.err"
            raise FetchError(err.read_text(encoding="utf-8") if err.exists() else "fixture_missing", url[:80])
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        body = (self.dir / f"{_key(url)}.body").read_bytes()
        max_bytes = int(kwargs.get("max_bytes", len(body)))
        if len(body) > max_bytes:
            raise FetchError("too_large", "replayed body over limit")
        return FetchResult(
            url=meta["url"],
            final_url=meta["final_url"],
            status=meta["status"],
            content_type=meta["content_type"],
            body=body,
            headers=meta["headers"],
            redirects=meta["redirects"],
        )


def load_labels(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _tweets_lookup(bearer: str, ids: list[str]) -> dict[str, Any]:
    """GET /2/tweets with the fields the eligible-posts endpoint returns."""
    import requests

    resp = requests.get(
        "https://api.x.com/2/tweets",
        params={
            "ids": ",".join(ids),
            "tweet.fields": "author_id,created_at,referenced_tweets,note_tweet,lang,possibly_sensitive,attachments",
            "expansions": "attachments.media_keys,referenced_tweets.id",
            "media.fields": "alt_text,duration_ms,height,media_key,preview_image_url,type,url,width,variants",
        },
        headers={"Authorization": f"Bearer {bearer}"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, dict) else {}


def record_main(argv: list[str] | None = None) -> int:
    from mcnw.app import build_app

    p = argparse.ArgumentParser(prog="mcnw eval record")
    p.add_argument("--labels", default="eval/dataset/labels.jsonl")
    p.add_argument("--config", default=None)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)
    bearer = os.environ.get("X_BEARER_TOKEN", "")
    if not bearer:
        print("X_BEARER_TOKEN (read access to GET /2/tweets) is required to record posts", file=sys.stderr)
        return 2
    labels = load_labels(args.labels)
    if args.limit:
        labels = labels[: args.limit]
    posts_dir = FIXTURES / "posts"
    posts_dir.mkdir(parents=True, exist_ok=True)
    missing = [r["tweet_id"] for r in labels if not (posts_dir / f"{r['tweet_id']}.json").exists()]
    for i in range(0, len(missing), 100):
        batch = missing[i : i + 100]
        data = _tweets_lookup(bearer, batch)
        for item in data.get("data", []) or []:
            one = {"data": [item], "includes": data.get("includes", {})}
            (posts_dir / f"{item['id']}.json").write_text(json.dumps(one), encoding="utf-8")
        for err in data.get("errors", []) or []:
            rid = str(err.get("resource_id") or err.get("value") or "")
            if rid:
                (posts_dir / f"{rid}.unavailable").write_text(json.dumps(err), encoding="utf-8")
    settings = load_settings(args.config)
    secrets = load_secrets()
    if secrets.xai_api_key is None:
        print("XAI_API_KEY is required to record model responses", file=sys.stderr)
        return 2
    app = build_app(settings, secrets, grok_mode="record", fixtures_dir=str(FIXTURES / "grok"))
    rec_fetcher = RecordingFetcher(app.pipeline.s.fetcher, FIXTURES / "http")
    app.pipeline.s.fetcher = rec_fetcher  # type: ignore[assignment]
    app.pipeline.s.verifier.fetcher = rec_fetcher
    if app.pipeline.s.verifier.wayback is not None:
        app.pipeline.s.verifier.wayback.fetcher = rec_fetcher
    app.pipeline.s.evaluate_note = None  # the eval measures the writer, not the evaluator
    results = run_posts(app.pipeline, labels, posts_dir)
    out = Path("eval/results/recorded-run.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps(score(results)["summary"], indent=1))
    return 0


def run_posts(pipeline: Any, labels: list[dict[str, Any]], posts_dir: Path) -> list[dict[str, Any]]:
    results = []
    for row in labels:
        tid = row["tweet_id"]
        path = posts_dir / f"{tid}.json"
        if not path.exists():
            results.append({"label": row, "decision": "unavailable", "reasons": ["post_unavailable"]})
            continue
        posts: list[PostWithContext] = parse_eligible_response(json.loads(path.read_text(encoding="utf-8")))
        if not posts:
            results.append({"label": row, "decision": "unavailable", "reasons": ["post_unparseable"]})
            continue
        outcome = pipeline.process(posts[0])
        result: dict[str, Any] = {
            "label": row,
            "decision": outcome.decision.value,
            "reasons": outcome.reasons,
            "note": outcome.note.text if outcome.note else None,
            "verdict": outcome.verdict.model_dump(mode="json") if outcome.verdict else None,
            "post_time": posts[0].post.created_at.isoformat(),
            "cost_usd": outcome.cost_usd,
        }
        results.append(result)
    return results


def _year_ok(result: dict[str, Any]) -> bool:
    years = set(result["label"].get("years_in_note") or [])
    if not years:
        return True
    verdict = result.get("verdict") or {}
    od = verdict.get("original_date") or ""
    note_years = set(re.findall(r"\b(19\d\d|20\d\d)\b", result.get("note") or ""))
    return (od[:4] in years) or bool(note_years & years)


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    positives: int = 0
    negatives: int = 0
    abstain: int = 0
    total: int = 0


def score(results: list[dict[str, Any]]) -> dict[str, Any]:
    s = Score()
    fp_cases, domain_overlap, strong_dates, written = [], 0, 0, 0
    for r in results:
        if r["decision"] == "unavailable":
            continue
        s.total += 1
        positive = r["label"]["label"] == "misleading_media"
        s.positives += positive
        s.negatives += not positive
        if r["decision"] != Decision.write.value:
            s.abstain += 1
            continue
        written += 1
        if positive and _year_ok(r):
            s.tp += 1
        else:
            s.fp += 1
            fp_cases.append(r["label"]["tweet_id"])
        ref_domains = {registrable_domain(u) for u in r["label"].get("urls_in_note") or []}
        cited = re.findall(r"https?://\S+", r.get("note") or "")
        if ref_domains & {registrable_domain(u) for u in cited}:
            domain_overlap += 1
        srcs = (r.get("verdict") or {}).get("sources") or []
        if any(x.get("date_proof") in ("snowflake", "archived") for x in srcs):
            strong_dates += 1
    precision = s.tp / (s.tp + s.fp) if (s.tp + s.fp) else None
    recall = s.tp / s.positives if s.positives else None
    summary = {
        "posts_scored": s.total,
        "positives": s.positives,
        "negatives": s.negatives,
        "notes_written": written,
        "true_positives": s.tp,
        "false_positives": s.fp,
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "abstain_rate": round(s.abstain / s.total, 4) if s.total else None,
        "source_quality": {
            "notes_citing_a_domain_the_helpful_note_cited": domain_overlap,
            "notes_with_snowflake_or_archive_date_proof": strong_dates,
        },
        "cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in results), 4),
    }
    return {"summary": summary, "false_positive_tweet_ids": fp_cases}


def sweep(results: list[dict[str, Any]], base: GateConfig) -> list[dict[str, Any]]:
    """Re-decide stored evidence under alternative thresholds (no model calls).

    Only the verdict is recomputed. A post the new gate would write is counted as
    written even if the recorded run never drafted it (drafting checks are not re-run),
    so sweep note counts are an upper bound; drafting checks can only remove notes."""
    grid = product((2, 4, 6), (8, 10, 12, 14), (7, 30, 90), (1, 2), (0.85, 0.9, 0.95))
    rows = []
    for exact, near, gap, indep, conf in grid:
        if exact > near:
            continue
        gate = base.model_copy(
            update={
                "phash_exact": exact,
                "phash_near": near,
                "min_gap_days": gap,
                "min_independent_sources": indep,
                "min_confidence": conf,
            }
        )
        rescored = []
        for r in results:
            v = r.get("verdict")
            if not v or r["decision"] == "unavailable":
                rescored.append(r)
                continue
            sources = [SourceRecord.model_validate(x) for x in v["sources"]]
            for src in sources:
                if src.best_phash_distance is not None and src.match.value != "visual":
                    src.match = grade(
                        src.best_phash_distance,
                        src.best_dhash_distance or 64,
                        exact=exact,
                        near=near,
                        dhash_near=gate.dhash_near,
                    )
            new = decide(
                post_id=v["post_id"],
                post_time=datetime.fromisoformat(r["post_time"]),
                claim=PostClaim.model_validate(v["claim"]),
                sources=sources,
                places_conflict=bool(v.get("contradiction") == "place"),
                gate=gate,
            )
            rescored.append(
                {**r, "decision": "write" if new.write else "abstain", "verdict": new.model_dump(mode="json")}
            )
        sc = score(rescored)["summary"]
        rows.append(
            {
                "phash_exact": exact,
                "phash_near": near,
                "min_gap_days": gap,
                "min_independent_sources": indep,
                "min_confidence": conf,
                **sc,
            }
        )
    rows.sort(key=lambda x: (-(x["precision"] or 0), -(x["recall"] or 0)))
    return rows


def replay_main(argv: list[str] | None = None) -> int:
    from mcnw.app import build_app

    p = argparse.ArgumentParser(prog="mcnw eval replay")
    p.add_argument("--labels", default="eval/dataset/labels.jsonl")
    p.add_argument("--config", default=None)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--out", default="eval/results/replay.json")
    args = p.parse_args(argv)
    settings: Settings = load_settings(args.config)
    if not (FIXTURES / "grok").exists() or not (FIXTURES / "posts").exists():
        print(
            "No fixtures under eval/fixtures/. Record them first with `mcnw eval record` "
            "(needs X_BEARER_TOKEN and XAI_API_KEY).",
            file=sys.stderr,
        )
        return 2
    app = build_app(settings, load_secrets({}), grok_mode="replay", fixtures_dir=str(FIXTURES / "grok"))
    rf = ReplayFetcher(FIXTURES / "http")
    app.pipeline.s.fetcher = rf  # type: ignore[assignment]
    app.pipeline.s.verifier.fetcher = rf
    if app.pipeline.s.verifier.wayback is not None:
        app.pipeline.s.verifier.wayback.fetcher = rf
    app.pipeline.s.evaluate_note = None
    labels = load_labels(args.labels)
    results = run_posts(app.pipeline, labels, FIXTURES / "posts")
    scored = score(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"summary": scored["summary"], "false_positives": scored["false_positive_tweet_ids"]}
    if args.sweep:
        payload["sweep_top"] = sweep(results, settings.gate)[:15]
    out.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=1))
    return 0
