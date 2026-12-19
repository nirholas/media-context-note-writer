"""Perceptual hashes (pHash, dHash) and match grading.

pHash: 32x32 grayscale, 2-D DCT-II, top-left 8x8 low-frequency block, thresholded
at its median. dHash: 9x8 grayscale, horizontal gradient sign. Both are 64-bit and are
compared by Hamming distance.

Each image is hashed in several variants (full frame, centre 80 % crop, uniform border
trimmed) because reposted media is often cropped, letterboxed or screenshotted. Two
images are compared by the minimum distance over variant pairs.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops

from mcnw.models import MatchGrade


@lru_cache(maxsize=4)
def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n).reshape(-1, 1)
    i = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] = np.sqrt(1.0 / n)
    return np.asarray(m, dtype=np.float64)


def _gray(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(img.convert("L").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)


def _bits_to_hex(bits: np.ndarray) -> str:
    value = 0
    for b in bits.flatten():
        value = (value << 1) | int(bool(b))
    return f"{value:016x}"


def phash(img: Image.Image) -> str:
    pixels = _gray(img, (32, 32))
    d = _dct_matrix(32)
    dct = d @ pixels @ d.T
    block = dct[:8, :8]
    return _bits_to_hex(block > np.median(block))


def dhash(img: Image.Image) -> str:
    pixels = _gray(img, (9, 8))
    bits = pixels[:, 1:] > pixels[:, :-1]
    return _bits_to_hex(bits)


def hamming(a: str, b: str) -> int:
    return int(bin(int(a, 16) ^ int(b, 16)).count("1"))


def trim_border(img: Image.Image, tolerance: int = 12) -> Image.Image:
    """Remove a uniform border (letterboxing, screenshot frames)."""
    rgb = img.convert("RGB")
    bg = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
    diff = ImageChops.difference(rgb, bg).convert("L").point(lambda p: 255 if p > tolerance else 0)
    box = diff.getbbox()
    if not box:
        return rgb
    w, h = rgb.size
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw < w * 0.3 or bh < h * 0.3:
        return rgb
    return rgb.crop(box)


def center_crop(img: Image.Image, frac: float = 0.8) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def variants(img: Image.Image) -> dict[str, Image.Image]:
    return {"full": img, "center80": center_crop(img), "trimmed": trim_border(img)}


def hash_variants(img: Image.Image) -> list[tuple[str, str, str]]:
    """[(variant, phash, dhash)] for one image."""
    return [(name, phash(v), dhash(v)) for name, v in variants(img).items()]


def best_distance(a: list[tuple[str, str]], b: list[tuple[str, str]]) -> tuple[int, int]:
    """Min pHash distance over variant pairs, and the dHash distance of that pair."""
    best: tuple[int, int] = (65, 65)
    for pa, da in a:
        for pb, db in b:
            dp = hamming(pa, pb)
            dd = hamming(da, db)
            if (dp, dd) < best:
                best = (dp, dd)
    return best


def grade(phash_d: int, dhash_d: int, *, exact: int, near: int, dhash_near: int) -> MatchGrade:
    """Both hashes must agree for a near match; that halves false positives on
    look-alike scenes (crowds, fires, floods) at a small cost in recall."""
    if phash_d <= exact and dhash_d <= dhash_near:
        return MatchGrade.exact
    if phash_d <= near and dhash_d <= dhash_near:
        return MatchGrade.near
    return MatchGrade.none


def informative(img: Image.Image, min_std: float = 14.0) -> bool:
    """False for near-uniform frames (black/white cards, fades, title slates). Such frames
    hash alike regardless of content, so they must never count as a match."""
    pixels = _gray(img, (32, 32))
    return bool(pixels.std() >= min_std)
