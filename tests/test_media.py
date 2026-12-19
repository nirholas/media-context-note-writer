from __future__ import annotations

import io
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from mcnw.config import MediaConfig
from mcnw.media import ocr, video
from mcnw.media.image import MediaError, decode_image, sniff_image
from mcnw.media.phash import best_distance, dhash, grade, hamming, hash_variants, phash, trim_border
from mcnw.media.process import pick_video_variant, process_media
from mcnw.models import MatchGrade, Media
from tests.conftest import FakeFetcher, jpeg_bytes, make_image, ok

ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _png_header_only(width: int, height: int) -> bytes:
    """A PNG whose IHDR declares huge dimensions: the classic decompression bomb shape."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 1024)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def test_decompression_bomb_refused_before_decode() -> None:
    with pytest.raises(MediaError) as exc:
        decode_image(_png_header_only(60000, 60000), max_pixels=40_000_000, max_dimension=100_000)
    assert exc.value.reason in ("too_many_pixels", "decompression_bomb")
    with pytest.raises(MediaError) as exc:
        decode_image(_png_header_only(20000, 100), max_pixels=40_000_000, max_dimension=12_000)
    assert exc.value.reason == "dimensions_blocked"


def test_format_allowlist_by_magic_bytes() -> None:
    assert sniff_image(b"<svg xmlns='http://www.w3.org/2000/svg'/>") is None
    with pytest.raises(MediaError) as exc:
        decode_image(b"<svg/>", max_pixels=10**7, max_dimension=10**4)
    assert exc.value.reason == "format_blocked"
    with pytest.raises(MediaError) as exc:
        decode_image(b"GIF89a" + b"\x00" * 3, max_pixels=10**7, max_dimension=10**4)
    assert exc.value.reason == "decode_failed"


def test_truncated_jpeg_is_refused_or_decoded_safely() -> None:
    data = jpeg_bytes(make_image(3))[:2000]
    try:
        img = decode_image(data, max_pixels=10**7, max_dimension=10**4)
        assert img.mode == "RGB"
    except MediaError as exc:
        assert exc.reason == "decode_failed"


def test_phash_robust_to_benign_edits_and_distinct_across_images() -> None:
    a = make_image(1)
    b = make_image(2)
    resized = Image.open(io.BytesIO(jpeg_bytes(a.resize((320, 210)), 40)))
    bordered = ImageOps.pad(a, (640, 640), color="white")
    va = [(p, d) for _, p, d in hash_variants(a)]
    for edited in (resized, bordered):
        dp, dd = best_distance(va, [(p, d) for _, p, d in hash_variants(edited)])
        assert grade(dp, dd, exact=4, near=10, dhash_near=14) in (MatchGrade.exact, MatchGrade.near), (dp, dd)
    dp, dd = best_distance(va, [(p, d) for _, p, d in hash_variants(b)])
    assert grade(dp, dd, exact=4, near=10, dhash_near=14) is MatchGrade.none, (dp, dd)


def test_hash_basics() -> None:
    img = make_image(5)
    assert len(phash(img)) == 16 and len(dhash(img)) == 16
    assert hamming(phash(img), phash(img)) == 0
    assert hamming("ffffffffffffffff", "0000000000000000") == 64


def test_trim_border_removes_letterbox() -> None:
    img = make_image(9, (400, 300))
    boxed = ImageOps.expand(img, border=50, fill="black")
    assert trim_border(boxed).size == img.size


def test_pick_video_variant_prefers_small_but_usable() -> None:
    m = Media(
        media_key="7_1",
        media_type="video",
        variants=[
            {"content_type": "application/x-mpegURL", "url": "https://video.twimg.com/a.m3u8"},
            {"content_type": "video/mp4", "bit_rate": 256000, "url": "https://video.twimg.com/low.mp4"},
            {"content_type": "video/mp4", "bit_rate": 832000, "url": "https://video.twimg.com/mid.mp4"},
            {"content_type": "video/mp4", "bit_rate": 2176000, "url": "https://video.twimg.com/high.mp4"},
        ],
    )
    assert pick_video_variant(m, 10**8) == "https://video.twimg.com/mid.mp4"


def test_process_photo_end_to_end() -> None:
    url = "https://pbs.twimg.com/media/abc.jpg"
    f = FakeFetcher({url: ok(url, jpeg_bytes(make_image(1)), "image/jpeg")})
    pm = process_media(Media(media_key="3_1", media_type="photo", url=url), f, MediaConfig(ocr=False))  # type: ignore[arg-type]
    assert pm.evidence.ok and pm.evidence.frames == 1 and len(pm.evidence.hashes) == 3


def test_process_photo_refuses_bomb_and_oversize() -> None:
    url = "https://pbs.twimg.com/media/bomb.png"
    f = FakeFetcher({url: ok(url, _png_header_only(60000, 60000), "image/png")})
    pm = process_media(Media(media_key="3_2", media_type="photo", url=url), f, MediaConfig(ocr=False))  # type: ignore[arg-type]
    assert not pm.evidence.ok and pm.evidence.error in ("too_many_pixels", "decompression_bomb", "dimensions_blocked")
    big = "https://pbs.twimg.com/media/big.jpg"
    f = FakeFetcher({big: ok(big, b"\xff\xd8\xff" + b"0" * 2000, "image/jpeg")})
    pm = process_media(
        Media(media_key="3_3", media_type="photo", url=big), f, MediaConfig(ocr=False, max_image_bytes=1000)
    )  # type: ignore[arg-type]
    assert not pm.evidence.ok and pm.evidence.error == "too_large"


def test_long_video_refused_from_api_metadata_without_download() -> None:
    f = FakeFetcher({})
    m = Media(
        media_key="7_2",
        media_type="video",
        duration_ms=3 * 3600 * 1000,
        variants=[{"content_type": "video/mp4", "bit_rate": 832000, "url": "https://video.twimg.com/x.mp4"}],
    )
    pm = process_media(m, f, MediaConfig(ocr=False))  # type: ignore[arg-type]
    assert pm.evidence.error == "video_too_long"
    assert f.calls == []


def test_non_mp4_video_payload_refused_before_ffmpeg() -> None:
    hls = b"#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:0\n#EXTINF:10.0,\nfile:///etc/passwd\n"
    with pytest.raises(MediaError) as exc:
        video.keyframes(hls, count=2, max_seconds=60, timeout_s=10, max_pixels=10**7, max_dimension=10**4)
    assert exc.value.reason == "format_blocked"


@ffmpeg
def test_keyframes_and_real_duration_limit(tmp_path: Path) -> None:
    out = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=6:size=320x240:rate=10",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(out),
        ],
        check=True,
    )
    data = out.read_bytes()
    frames, dur, w, h = video.keyframes(
        data, count=4, max_seconds=60, timeout_s=30, max_pixels=10**7, max_dimension=10**4
    )
    assert len(frames) == 4 and 5.5 < dur < 6.5 and (w, h) == (320, 240)
    # Metadata lied (or was absent): ffprobe's duration still enforces the limit.
    with pytest.raises(MediaError) as exc:
        video.keyframes(data, count=4, max_seconds=3, timeout_s=30, max_pixels=10**7, max_dimension=10**4)
    assert exc.value.reason == "video_too_long"


@ffmpeg
def test_video_with_huge_dimensions_refused(tmp_path: Path) -> None:
    out = tmp_path / "wide.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=1600x64:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(out),
        ],
        check=True,
    )
    with pytest.raises(MediaError) as exc:
        video.keyframes(out.read_bytes(), count=2, max_seconds=60, timeout_s=30, max_pixels=10**7, max_dimension=1000)
    assert exc.value.reason == "dimensions_blocked"


@pytest.mark.skipif(not ocr.available(), reason="tesseract not installed")
def test_ocr_reads_text() -> None:
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((20, 60), "FLOOD WARNING 2019", fill="black", font=ImageFont.load_default(size=56))
    assert "2019" in ocr.ocr_image(img)
