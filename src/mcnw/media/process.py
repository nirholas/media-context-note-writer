"""Download a post's media within limits and turn it into frames, hashes and OCR text."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from PIL import Image

from mcnw.config import MediaConfig
from mcnw.media import ocr, video
from mcnw.media.image import MediaError, decode_image
from mcnw.media.phash import hash_variants, informative
from mcnw.models import FrameHash, Media, MediaEvidence
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS
from mcnw.safety.net import X_MEDIA_POLICY, FetchError, SafeFetcher

logger = logging.getLogger("mcnw.media")


@dataclass
class ProcessedMedia:
    evidence: MediaEvidence
    frames: list[Image.Image] = field(default_factory=list)


def pick_video_variant(media: Media, max_bytes: int) -> str | None:
    """Lowest-bitrate MP4 variant (smallest download that still hashes well)."""
    mp4s = []
    for v in media.variants:
        url = v.get("url")
        ctype = str(v.get("content_type", ""))
        if isinstance(url, str) and ctype == "video/mp4":
            bitrate = v.get("bit_rate", v.get("bitrate", 0))
            mp4s.append((int(bitrate) if isinstance(bitrate, int | float) else 0, url))
    if not mp4s:
        return None
    mp4s.sort()
    # Skip the very lowest rung when a better one exists; 256 kbps frames hash poorly.
    if len(mp4s) > 1 and mp4s[0][0] < 400_000:
        return mp4s[1][1]
    return mp4s[0][1]


POSTER_FRAME = -1  # frame id of a video's poster image: hashed, never counted as a keyframe


def _hashes(media_key: str, frames: list[Image.Image], poster: bool = False) -> list[FrameHash]:
    out: list[FrameHash] = []
    for i, frame in enumerate(frames):
        if poster and i == len(frames) - 1:
            i = POSTER_FRAME
        if not informative(frame):
            continue  # uniform frames match anything; they are not evidence
        for variant, ph, dh in hash_variants(frame):
            out.append(FrameHash(media_key=media_key, frame=i, variant=variant, phash=ph, dhash=dh))
    return out


def process_media(media: Media, fetcher: SafeFetcher, cfg: MediaConfig) -> ProcessedMedia:
    ev = MediaEvidence(media_key=media.media_key, media_type=media.media_type, ok=False)
    has_poster = False
    try:
        if media.media_type == "photo":
            if not media.url:
                raise MediaError("no_url")
            res = fetcher.fetch(
                media.url,
                max_bytes=cfg.max_image_bytes,
                policy=X_MEDIA_POLICY,
                content_types=("image/",),
            )
            if res.status != 200:
                raise MediaError("http_status", str(res.status))
            img = decode_image(res.body, max_pixels=cfg.max_pixels, max_dimension=cfg.max_dimension)
            frames = [img]
            ev.width, ev.height = img.size
        elif media.media_type in ("video", "animated_gif"):
            if media.duration_ms and media.duration_ms / 1000 > cfg.max_video_seconds:
                raise MediaError("video_too_long", f"{media.duration_ms / 1000:.0f}s (API metadata)")
            url = pick_video_variant(media, cfg.max_video_bytes)
            if url is None:
                raise MediaError("no_mp4_variant")
            res = fetcher.fetch(
                url,
                max_bytes=cfg.max_video_bytes,
                policy=X_MEDIA_POLICY,
                content_types=("video/mp4", "application/octet-stream"),
            )
            if res.status != 200:
                raise MediaError("http_status", str(res.status))
            frames, duration, w, h = video.keyframes(
                res.body,
                count=cfg.keyframes,
                max_seconds=cfg.max_video_seconds,
                timeout_s=cfg.ffmpeg_timeout_s,
                max_pixels=cfg.max_pixels,
                max_dimension=cfg.max_dimension,
            )
            ev.duration_s, ev.width, ev.height = duration, w, h
            # The poster image is often the most-shared still; hash it too when present.
            if media.preview_image_url:
                try:
                    prev = fetcher.fetch(
                        media.preview_image_url,
                        max_bytes=cfg.max_image_bytes,
                        policy=X_MEDIA_POLICY,
                        content_types=("image/",),
                    )
                    if prev.status == 200:
                        frames.append(
                            decode_image(prev.body, max_pixels=cfg.max_pixels, max_dimension=cfg.max_dimension)
                        )
                        has_poster = True
                except (FetchError, MediaError):
                    pass
        else:
            raise MediaError("unsupported_type", media.media_type)
        ev.frames = len(frames)
        ev.hashes = _hashes(media.media_key, frames, poster=has_poster)
        ev.frame_sha256 = [hashlib.sha256(f.tobytes()).hexdigest()[:16] for f in frames]
        if cfg.ocr and ocr.available():
            texts = [ocr.ocr_image(f, timeout_s=cfg.ocr_timeout_s) for f in frames[:3]]
            ev.ocr_text = "\n".join(t for t in texts if t)[:4000]
        ev.ok = True
        METRICS.inc("media_processed_total", type=media.media_type, result="ok")
        return ProcessedMedia(ev, frames)
    except (MediaError, FetchError) as exc:
        reason = getattr(exc, "reason", type(exc).__name__)
        ev.error = str(reason)
        METRICS.inc("media_processed_total", type=media.media_type, result=str(reason))
        log(logger, logging.INFO, "media refused", media_key=media.media_key, reason=str(reason))
        return ProcessedMedia(ev, [])
