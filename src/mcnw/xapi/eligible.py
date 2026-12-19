"""Fetch eligible posts, keep only those with images or video, track what was seen."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from mcnw.models import Media, Post, PostWithContext, SuggestedSource
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS
from mcnw.ops.store import Store
from mcnw.xapi.client import XClient

logger = logging.getLogger("mcnw.fetch")

MEDIA_TYPES = {"photo", "video", "animated_gif"}


def _parse_post(item: dict[str, Any], media_by_key: dict[str, dict[str, Any]]) -> Post:
    media: list[Media] = []
    for key in item.get("attachments", {}).get("media_keys", []) or []:
        raw = media_by_key.get(key)
        if raw is None:
            continue
        m = dict(raw)
        m["media_type"] = m.pop("type", m.get("media_type", "unknown"))
        media.append(Media.model_validate(m))
    text = item.get("text", "") or ""
    note_tweet = (item.get("note_tweet") or {}).get("text")
    if note_tweet:
        text = note_tweet
    return Post(
        post_id=str(item["id"]),
        author_id=str(item.get("author_id")) if item.get("author_id") else None,
        created_at=datetime.fromisoformat(str(item["created_at"]).replace("Z", "+00:00")),
        text=text,
        lang=item.get("lang"),
        possibly_sensitive=bool(item.get("possibly_sensitive", False)),
        media=media,
    )


def parse_eligible_response(resp: dict[str, Any]) -> list[PostWithContext]:
    includes = resp.get("includes", {}) or {}
    media_by_key = {m["media_key"]: m for m in includes.get("media", []) or [] if "media_key" in m}
    posts_by_id = {str(t["id"]): t for t in includes.get("tweets", []) or [] if "id" in t}
    out: list[PostWithContext] = []
    for item in resp.get("data", []) or []:
        try:
            post = _parse_post(item, media_by_key)
        except (KeyError, ValueError) as exc:
            log(logger, logging.WARNING, "unparseable post skipped", error=str(exc))
            continue
        quoted = replied = None
        for ref in item.get("referenced_tweets", []) or []:
            ref_item = posts_by_id.get(str(ref.get("id")))
            if ref_item is None:
                continue
            try:
                parsed = _parse_post(ref_item, media_by_key)
            except (KeyError, ValueError):
                continue
            if ref.get("type") == "quoted" and quoted is None:
                quoted = parsed
            elif ref.get("type") == "replied_to" and replied is None:
                replied = parsed
        suggestions = [
            SuggestedSource(url=str(s["url"]), count=int(s.get("count", 1)))
            for s in item.get("suggested_source_links_with_counts", []) or []
            if isinstance(s, dict) and s.get("url")
        ]
        explanations = [
            str(s.get("suggestion", ""))
            for s in item.get("note_request_suggestions", []) or []
            if isinstance(s, dict) and s.get("suggestion")
        ]
        for s in item.get("note_request_suggestions", []) or []:
            if isinstance(s, dict) and s.get("source_link"):
                suggestions.append(SuggestedSource(url=str(s["source_link"]), count=1))
        shown = any(
            (isinstance(m, dict) and m.get("matchStatus", m.get("match_status")) == "matched_and_shown")
            for m in item.get("matched_media_notes", []) or []
        )
        out.append(
            PostWithContext(
                post=post,
                quoted_post=quoted,
                in_reply_to_post=replied,
                suggested_sources=suggestions,
                request_explanations=explanations,
                has_shown_media_note=shown,
            )
        )
    return out


def scope_reason(pwc: PostWithContext, languages: list[str]) -> str | None:
    """Why a post is out of scope for this writer, or None when it is in scope."""
    post = pwc.post
    if not any(m.media_type in MEDIA_TYPES for m in post.media):
        return "no_media"
    if post.possibly_sensitive:
        return "possibly_sensitive"
    if post.lang and languages and post.lang not in languages:
        return f"language_{post.lang}"
    if pwc.has_shown_media_note:
        return "media_note_already_shown"
    return None


@dataclass
class FetchStats:
    pages: int = 0
    posts: int = 0
    in_scope: int = 0
    skipped: dict[str, int] = field(default_factory=dict)


def iter_media_posts(
    client: XClient,
    store: Store,
    *,
    test_mode: bool,
    want: int,
    languages: list[str],
    feed_size: str = "small",
    max_pages: int = 5,
    page_size: int = 50,
    stats: FetchStats | None = None,
) -> Iterator[PostWithContext]:
    """Yield up to ``want`` unprocessed, in-scope media posts, paging as needed."""
    stats = stats or FetchStats()
    token = None
    yielded = 0
    while stats.pages < max_pages and yielded < want:
        resp = client.posts_eligible_for_notes(
            test_mode=test_mode, max_results=page_size, feed_size=feed_size, pagination_token=token
        )
        stats.pages += 1
        for pwc in parse_eligible_response(resp):
            stats.posts += 1
            store.mark_seen(pwc.post.post_id)
            if store.is_processed(pwc.post.post_id):
                continue
            reason = scope_reason(pwc, languages)
            if reason is not None:
                stats.skipped[reason] = stats.skipped.get(reason, 0) + 1
                METRICS.inc("posts_out_of_scope_total", reason=reason.split("_")[0])
                store.mark_processed(pwc.post.post_id)
                continue
            stats.in_scope += 1
            yielded += 1
            yield pwc
            if yielded >= want:
                break
        token = (resp.get("meta") or {}).get("next_token")
        if not token:
            break
    log(
        logger,
        logging.INFO,
        "fetch done",
        pages=stats.pages,
        posts=stats.posts,
        in_scope=stats.in_scope,
        skipped=stats.skipped,
    )
