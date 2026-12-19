"""OCR with the Tesseract CLI. Output is untrusted text (see ``mcnw.safety.text``)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_image(img: Image.Image, *, timeout_s: int = 20, lang: str = "eng") -> str:
    """Return recognised text, or "" when Tesseract is missing or fails."""
    if not available():
        return ""
    im = img.copy()
    im.thumbnail((2000, 2000))
    with tempfile.TemporaryDirectory(prefix="mcnw-ocr-") as tmp:
        path = Path(tmp) / "in.png"
        im.save(path, format="PNG")
        try:
            proc = subprocess.run(
                ["tesseract", str(path), "stdout", "-l", lang, "--psm", "11"],
                capture_output=True,
                timeout=timeout_s,
                check=False,
                stdin=subprocess.DEVNULL,
                # One thread: Tesseract's OpenMP pool spins and stalls on busy hosts.
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
        except (subprocess.TimeoutExpired, OSError):
            return ""
    if proc.returncode != 0:
        return ""
    text = proc.stdout.decode("utf-8", "replace")
    lines = [ln.strip() for ln in text.splitlines()]
    # Drop single-character noise lines Tesseract emits on photos.
    return "\n".join(ln for ln in lines if len(ln) > 2)[:4000]
