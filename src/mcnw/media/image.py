"""Safe image decoding.

Hostile images are refused before full decode: format allowlist by magic bytes, header
dimensions checked against ``max_pixels`` and ``max_dimension``, Pillow's decompression
bomb warning promoted to an error, and only the first frame of animated files decoded.
"""

from __future__ import annotations

import io
import warnings

from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "GIF"}


class MediaError(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


def sniff_image(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    return None


def decode_image(data: bytes, *, max_pixels: int, max_dimension: int) -> Image.Image:
    """Decode untrusted bytes to an RGB image, or raise MediaError."""
    fmt = sniff_image(data)
    if fmt is None:
        raise MediaError("format_blocked", "not JPEG/PNG/WebP/GIF by magic bytes")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        old_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            img = Image.open(io.BytesIO(data), formats=[fmt])
            w, h = img.size
            if w <= 0 or h <= 0 or w > max_dimension or h > max_dimension:
                raise MediaError("dimensions_blocked", f"{w}x{h}")
            if w * h > max_pixels:
                raise MediaError("too_many_pixels", f"{w}x{h}")
            if getattr(img, "n_frames", 1) > 1:
                img.seek(0)
            img.load()
            rgb = img.convert("RGB")
        except MediaError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise MediaError("decompression_bomb", str(exc)) from exc
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            raise MediaError("decode_failed", type(exc).__name__) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = old_limit
    return rgb


def to_jpeg(img: Image.Image, max_side: int = 1536, quality: int = 85) -> bytes:
    """Re-encode for the vision model: bounded size, metadata stripped."""
    im = img.copy()
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()
