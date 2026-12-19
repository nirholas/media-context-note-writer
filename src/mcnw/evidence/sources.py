"""Fetch and verify candidate originals with our own code.

For every candidate URL this module, without any model involvement:

* fetches the page through the SSRF-safe fetcher and reads its visible text, title and
  (unverified) publication metadata;
* downloads the page's images and compares their perceptual hashes with every frame of
  the post's media, recording which post frames matched;
* proves *when the matching image existed* independently of the page: it asks the
  Wayback Machine for captures made before the cutoff date, downloads the **archived
  copy of the image** (or the archived snapshot of the page and its archived images),
  and re-hashes those bytes against the post. Only a match on archived bytes proves a
  date. Page metadata is recorded but never proves anything: pages can be edited, and
  an attacker controls their own metadata;
* for X posts, uses the post id's embedded timestamp, but only when the post's media
  could be fetched through an owner-enabled X read token and matched by pixels.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from urllib.parse import quote

from PIL import Image

from mcnw.config import GateConfig, MediaConfig
from mcnw.evidence.pages import (
    choose_published,
    parse_page,
    registrable_domain,
    snowflake_time,
    unwrap_url,
    x_post_ref,
    youtube_id,
    youtube_thumbnails,
)
from mcnw.media.image import MediaError, decode_image
from mcnw.media.phash import best_distance, grade, hash_variants, informative
from mcnw.models import DateProof, FrameHash, MatchGrade, SourceImage, SourceRecord
from mcnw.ops.logs import log
from mcnw.safety.net import PUBLIC_WEB_POLICY, X_MEDIA_POLICY, FetchError, FetchResult
from mcnw.safety.text import clean, looks_like_injection

logger = logging.getLogger("mcnw.sources")

HTML_TYPES = ("text/html", "application/xhtml+xml")
IMAGE_TYPES = ("image/",)
MAX_HTML_BYTES = 3 * 1024 * 1024
MAX_SOURCE_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGES_PER_SOURCE = 10
MAX_ARCHIVED_IMAGES = 6
WAYBACK = "https://web.archive.org"


class Fetcher(Protocol):
    def fetch(
        self,
        url: str,
        *,
        max_bytes: int,
        content_types: tuple[str, ...] | None = ...,
        method: str = ...,
        policy: Any = ...,
        headers: dict[str, str] | None = ...,
    ) -> FetchResult: ...


@dataclass
class XPostMedia:
    author: str
    media_urls: list[str]


def capture_ts(url: str) -> str | None:
    """The 14-digit capture timestamp in a Wayback Machine URL, if any."""
    m = re.search(r"web\.archive\.org/web/(\d{14})", url or "")
    return m.group(1) if m else None


def ts_to_dt(ts: str) -> datetime:
    return datetime.strptime(ts[:14], "%Y%m%d%H%M%S").replace(tzinfo=UTC)


class Wayback:
    """Captures from the Wayback CDX API (https://archive.org/developers/wayback-cdx-server.html)."""

    def __init__(self, fetcher: Fetcher) -> None:
        self.fetcher = fetcher
        self._cache: dict[tuple[str, str], list[str]] = {}

    def captures_before(self, url: str, cutoff: datetime) -> list[str]:
        """Up to two 200-status capture timestamps at or before ``cutoff`` (the earliest
        and the latest), earliest first. Empty when there are none or the API fails."""
        to = cutoff.astimezone(UTC).strftime("%Y%m%d%H%M%S")
        key = (url, to)
        if key in self._cache:
            return self._cache[key]
        out: list[str] = []
        for limit in ("1", "-1"):
            api = (
                f"{WAYBACK}/cdx/search/cdx?url={quote(url, safe='')}&output=json&fl=timestamp,statuscode"
                f"&filter=statuscode:200&to={to}&limit={limit}"
            )
            try:
                res = self.fetcher.fetch(api, max_bytes=64 * 1024, content_types=None, policy=PUBLIC_WEB_POLICY)
                if res.status == 200 and res.body.strip():
                    rows = json.loads(res.body.decode("utf-8", "replace"))
                    if isinstance(rows, list) and len(rows) >= 2 and rows[-1]:
                        ts = str(rows[-1][0])[:14]
                        if ts.isdigit() and len(ts) == 14 and ts not in out and ts <= to:
                            out.append(ts)
            except (FetchError, ValueError):
                continue
        out.sort()
        self._cache[key] = out
        return out

    def first_capture(self, url: str) -> datetime | None:
        """Earliest capture of a URL (used by the component eval)."""
        caps = self.captures_before(url, datetime.now(tz=UTC))
        return ts_to_dt(caps[0]) if caps else None


def _groups(post_hashes: list[FrameHash]) -> dict[str, list[tuple[str, str]]]:
    groups: dict[str, list[tuple[str, str]]] = {}
    for h in post_hashes:
        groups.setdefault(f"{h.media_key}:{h.frame}", []).append((h.phash, h.dhash))
    return groups


def match_frames(
    post_hashes: list[FrameHash], variants: list[tuple[str, str]], gate: GateConfig
) -> tuple[MatchGrade, int, int, list[str]]:
    """Grade one image against every post frame. Returns (best grade, best pHash and
    dHash distances, the post frames it matches at near or better)."""
    best = (65, 65)
    matched: list[str] = []
    best_grade = MatchGrade.none
    for frame_id, frame_variants in _groups(post_hashes).items():
        dp, dd = best_distance(frame_variants, variants)
        g = grade(dp, dd, exact=gate.phash_exact, near=gate.phash_near, dhash_near=gate.dhash_near)
        if g is not MatchGrade.none:
            matched.append(frame_id)
            if best_grade is not MatchGrade.exact:
                best_grade = g
        best = min(best, (dp, dd))
    return best_grade, best[0], best[1], matched


_RANK = {MatchGrade.none: 0, MatchGrade.visual: 0, MatchGrade.near: 1, MatchGrade.exact: 2}


class SourceVerifier:
    def __init__(
        self,
        fetcher: Fetcher,
        media_cfg: MediaConfig,
        gate: GateConfig,
        wayback: Wayback | None = None,
        x_media_lookup: Callable[[str], XPostMedia | None] | None = None,
    ) -> None:
        self.fetcher = fetcher
        self.media_cfg = media_cfg
        self.gate = gate
        self.wayback = wayback
        # Optional: post id -> verified author and media URLs (owner-enabled X read token).
        self.x_media_lookup = x_media_lookup

    # ------------------------------------------------------------------ images
    def _image_variants(self, url: str, policy: Any = PUBLIC_WEB_POLICY) -> list[tuple[str, str]] | None:
        try:
            res = self.fetcher.fetch(url, max_bytes=MAX_SOURCE_IMAGE_BYTES, content_types=IMAGE_TYPES, policy=policy)
            if res.status != 200:
                return None
            img = decode_image(
                res.body, max_pixels=self.media_cfg.max_pixels, max_dimension=self.media_cfg.max_dimension
            )
        except (FetchError, MediaError):
            return None
        return self._variants_of(img)

    def _archived_variants(self, url: str, cutoff_ts: str) -> tuple[list[tuple[str, str]], str] | None:
        """Hash an archived copy, but only if the bytes really were captured at or
        before ``cutoff_ts``. The Wayback Machine redirects a timestamped URL to the
        nearest capture, which may be newer; the final URL carries the real timestamp."""
        try:
            res = self.fetcher.fetch(
                url, max_bytes=MAX_SOURCE_IMAGE_BYTES, content_types=IMAGE_TYPES, policy=PUBLIC_WEB_POLICY
            )
            if res.status != 200:
                return None
            ts = capture_ts(res.final_url or url)
            if (
                ts is None
                or ts > cutoff_ts
                or any((capture_ts(r) or "99999999999999") > cutoff_ts for r in res.redirects)
            ):
                return None
            img = decode_image(
                res.body, max_pixels=self.media_cfg.max_pixels, max_dimension=self.media_cfg.max_dimension
            )
        except (FetchError, MediaError):
            return None
        variants = self._variants_of(img)
        return (variants, ts) if variants else None

    @staticmethod
    def _variants_of(img: Image.Image) -> list[tuple[str, str]] | None:
        w, h = img.size
        if w < 120 or h < 90 or not informative(img):  # icons, pixels, blank cards
            return None
        return [(p, d) for _, p, d in hash_variants(img)]

    def _match_live_images(
        self, rec: SourceRecord, urls: list[str], post_hashes: list[FrameHash], policy: Any = PUBLIC_WEB_POLICY
    ) -> None:
        best: tuple[int, int] = (65, 65)
        matched: set[str] = set()
        best_grade = MatchGrade.none
        for url in urls[:MAX_IMAGES_PER_SOURCE]:
            variants = self._image_variants(url, policy)
            if variants is None:
                continue
            rec.images.append(SourceImage(url=url, phash=variants[0][0], dhash=variants[0][1]))
            g, dp, dd, frames = match_frames(post_hashes, variants, self.gate)
            best = min(best, (dp, dd))
            if frames:
                matched.update(f"{f}|{url}" for f in frames)
                if _RANK[g] > _RANK[best_grade]:
                    best_grade = g
                    rec.matched_image_url = url
        rec.match = best_grade
        rec.matched_frames = sorted(matched)
        if best[0] <= 64:
            rec.best_phash_distance, rec.best_dhash_distance = best

    # ------------------------------------------------------------------ archive proof
    def _prove_with_archive(self, rec: SourceRecord, post_hashes: list[FrameHash], cutoff: datetime) -> None:
        """Set date_proof=archived only from archived image bytes captured at or before
        the cutoff that match the post's media. ``matched_frames`` is then narrowed to
        the post frames those archived bytes match, so coverage only counts what was
        proven; the date is the latest of the per-media-item earliest proofs, so a
        multi-image post is never dated by its oldest image alone."""
        if self.wayback is None:
            return
        cutoff_ts = cutoff.astimezone(UTC).strftime("%Y%m%d%H%M%S")
        proofs: list[tuple[str, list[str], str]] = []  # (capture ts, frames, evidence url)
        tried: set[str] = set()

        def try_image(img_url: str, ts: str, evidence: str | None = None) -> None:
            arch = f"{WAYBACK}/web/{ts}im_/{img_url}"
            if arch in tried:
                return
            tried.add(arch)
            got = self._archived_variants(arch, cutoff_ts)
            if got is None:
                return
            variants, real_ts = got
            frames = match_frames(post_hashes, variants, self.gate)[3]
            if frames:
                proofs.append((real_ts, [f"{f}|{img_url}" for f in frames], evidence or arch))

        if rec.matched_image_url:
            for ts in self.wayback.captures_before(rec.matched_image_url, cutoff):
                try_image(rec.matched_image_url, ts)
        page_url = rec.final_url or rec.url
        for ts in self.wayback.captures_before(page_url, cutoff):
            snap = f"{WAYBACK}/web/{ts}id_/{page_url}"
            try:
                res = self.fetcher.fetch(
                    snap, max_bytes=MAX_HTML_BYTES, content_types=HTML_TYPES, policy=PUBLIC_WEB_POLICY
                )
            except FetchError:
                continue
            snap_ts = capture_ts(res.final_url or snap)
            if res.status != 200 or snap_ts is None or snap_ts > cutoff_ts:
                continue
            page = parse_page(res.body.decode("utf-8", "replace"), page_url)
            for img_url in page.images[:MAX_ARCHIVED_IMAGES]:
                try_image(unwrap_url(img_url), ts, f"{WAYBACK}/web/{snap_ts}/{page_url}")
        if not proofs:
            rec.matched_frames = []
            return
        earliest_by_media: dict[str, str] = {}
        frames: set[str] = set()
        for ts, fr, _ in proofs:
            frames.update(fr)
            for f in fr:
                key = f.split(":", 1)[0]
                earliest_by_media[key] = min(ts, earliest_by_media.get(key, ts))
        date_ts = max(earliest_by_media.values())
        rec.date_proof = DateProof.archived
        rec.earliest_evidence_at = ts_to_dt(date_ts)
        rec.page_first_archived = ts_to_dt(min(p[0] for p in proofs))
        rec.proof_detail = min(proofs)[2]
        rec.matched_frames = sorted(frames)

    # ------------------------------------------------------------------ main
    def verify(self, url: str, post_hashes: list[FrameHash], post_time: datetime) -> SourceRecord:
        rec = SourceRecord(url=url, domain=registrable_domain(unwrap_url(url)))
        cutoff = post_time - timedelta(days=self.gate.min_gap_days)
        ref = x_post_ref(url)
        try:
            if ref:
                return self._verify_x(rec, ref, post_hashes)
            if youtube_id(url):
                rec.kind = "youtube"
            res = self.fetcher.fetch(url, max_bytes=MAX_HTML_BYTES, content_types=HTML_TYPES, policy=PUBLIC_WEB_POLICY)
            rec.final_url = res.final_url
            if res.status != 200:
                raise FetchError("http_status", str(res.status))
            charset = "utf-8"
            ctype_header = res.headers.get("Content-Type", "")
            if "charset=" in ctype_header:
                charset = ctype_header.split("charset=", 1)[1].split(";")[0].strip() or "utf-8"
            try:
                html = res.body.decode(charset, "replace")
            except LookupError:
                html = res.body.decode("utf-8", "replace")
            page = parse_page(html, res.final_url)
            if looks_like_injection(page.text) or looks_like_injection(page.title):
                rec.fetch_error = "suspected_prompt_injection_in_page"
                return rec
            rec.fetched = True
            rec.title = clean(page.title, 300)
            rec.text_excerpt = clean(page.text, 30_000)
            rec.date_candidates = [f"{o}:{d.isoformat()}" for o, d in page.published][:20]
            rec.published_at = choose_published(page.published)
            rec.date_proof = DateProof.metadata if rec.published_at else DateProof.none
            yt = youtube_id(url)
            image_urls = youtube_thumbnails(yt) + page.images if yt else page.images
        except FetchError as exc:
            rec.fetch_error = exc.reason
            log(logger, logging.INFO, "source fetch failed", url=url, reason=exc.reason)
            return rec

        self._match_live_images(rec, image_urls, post_hashes)
        if rec.match is not MatchGrade.none:
            self._prove_with_archive(rec, post_hashes, cutoff)
        return rec

    def _verify_x(self, rec: SourceRecord, ref: tuple[str, str], post_hashes: list[FrameHash]) -> SourceRecord:
        rec.kind = "x_post"
        rec.final_url = rec.url
        if self.x_media_lookup is None:
            # Without a read token we cannot see the post's pixels or confirm it exists,
            # so it is recorded but can never support a note.
            rec.fetch_error = "x_lookup_unavailable"
            return rec
        info = self.x_media_lookup(ref[1])
        if info is None:
            rec.fetch_error = "x_post_unavailable"
            return rec
        if ref[0] not in ("i", "i/web") and info.author.lower() != ref[0]:
            rec.fetch_error = "x_handle_mismatch"
            return rec
        rec.fetched = True
        rec.x_author = info.author.lower()
        rec.published_at = snowflake_time(ref[1])
        rec.date_candidates = [f"snowflake:{rec.published_at.isoformat()}"] if rec.published_at else []
        self._match_live_images(rec, info.media_urls, post_hashes, policy=X_MEDIA_POLICY)
        if rec.match is not MatchGrade.none and rec.published_at is not None:
            rec.date_proof = DateProof.snowflake
            rec.earliest_evidence_at = rec.published_at
            rec.proof_detail = f"x post id {ref[1]}"
        return rec
