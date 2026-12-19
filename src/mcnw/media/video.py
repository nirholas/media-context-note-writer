"""Keyframe extraction with ffmpeg, under hard limits.

Hostile-video defences:

* The file must start with an ISO-BMFF ``ftyp`` box (MP4/MOV); anything else, notably
  HLS playlists that could make ffmpeg read local files, is refused before ffmpeg runs.
* ffmpeg and ffprobe run with ``-protocol_whitelist file`` and a forced demuxer, no
  network, no stdin, a wall-clock timeout, and CPU-time, address-space and output-size
  rlimits in the child process.
* Duration is checked twice: from the API's ``duration_ms`` before download and from
  ffprobe after. Frames are sampled evenly and capped.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

from mcnw.media.image import MediaError, decode_image


def is_iso_bmff(data: bytes) -> bool:
    return len(data) >= 12 and data[4:8] == b"ftyp"


def _limits(cpu_s: int, mem_bytes: int, fsize_bytes: int) -> None:  # pragma: no cover - child
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))


def _run(cmd: list[str], timeout_s: int, mem_bytes: int = 2 * 1024**3) -> subprocess.CompletedProcess[bytes]:
    preexec = None
    if sys.platform.startswith("linux"):

        def preexec() -> None:  # pragma: no cover - runs in the child
            _limits(timeout_s, mem_bytes, 256 * 1024 * 1024)

    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout_s,
            check=False,
            stdin=subprocess.DEVNULL,
            preexec_fn=preexec,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError("ffmpeg_timeout", f"> {timeout_s}s") from exc
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg_missing", cmd[0]) from exc


def probe(path: Path, timeout_s: int = 20) -> dict[str, float | int]:
    if shutil.which("ffprobe") is None:
        raise MediaError("ffmpeg_missing", "ffprobe")
    proc = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-f",
            "mov,mp4,m4a,3gp,3g2,mj2",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        timeout_s,
    )
    if proc.returncode != 0:
        raise MediaError("probe_failed", proc.stderr.decode("utf-8", "replace")[:200])
    try:
        info = json.loads(proc.stdout or b"{}")
        duration = float(info.get("format", {}).get("duration") or 0.0)
        streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        width = int(streams[0].get("width") or 0) if streams else 0
        height = int(streams[0].get("height") or 0) if streams else 0
    except (ValueError, TypeError, IndexError) as exc:
        raise MediaError("probe_failed", "unparseable ffprobe output") from exc
    if not streams:
        raise MediaError("no_video_stream")
    return {"duration": duration, "width": width, "height": height}


def keyframes(
    data: bytes,
    *,
    count: int,
    max_seconds: int,
    timeout_s: int,
    max_pixels: int,
    max_dimension: int,
) -> tuple[list[Image.Image], float, int, int]:
    """Return (frames, duration_s, width, height) for an MP4/MOV payload."""
    if not is_iso_bmff(data):
        raise MediaError("format_blocked", "video is not MP4/MOV (no ftyp box)")
    if shutil.which("ffmpeg") is None:
        raise MediaError("ffmpeg_missing", "ffmpeg")
    with tempfile.TemporaryDirectory(prefix="mcnw-") as tmp:
        src = Path(tmp) / "in.mp4"
        src.write_bytes(data)
        info = probe(src)
        duration = float(info["duration"])
        width, height = int(info["width"]), int(info["height"])
        if duration <= 0:
            raise MediaError("bad_duration", str(duration))
        if duration > max_seconds:
            raise MediaError("video_too_long", f"{duration:.0f}s > {max_seconds}s")
        if width > max_dimension or height > max_dimension or width * height > max_pixels:
            raise MediaError("dimensions_blocked", f"{width}x{height}")
        frames: list[Image.Image] = []
        # Even sampling that skips the first and last 5 % (titles, end cards).
        for i in range(count):
            t = duration * (0.05 + 0.9 * (i + 0.5) / count)
            out = Path(tmp) / f"f{i:02d}.png"
            proc = _run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    "mov,mp4,m4a,3gp,3g2,mj2",
                    "-ss",
                    f"{t:.3f}",
                    "-i",
                    str(src),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(1280,iw)':-2",
                    "-y",
                    str(out),
                ],
                timeout_s,
            )
            if proc.returncode != 0 or not out.exists():
                continue
            frames.append(decode_image(out.read_bytes(), max_pixels=max_pixels, max_dimension=max_dimension))
        if not frames:
            raise MediaError("no_frames")
        return frames, duration, width, height
