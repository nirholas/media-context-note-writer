from __future__ import annotations

import io
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mcnw.config import Settings
from mcnw.safety.net import FetchError, FetchResult


def make_image(seed: int = 1, size: tuple[int, int] = (640, 420)) -> Image.Image:
    """A structured synthetic 'photo': gradients plus random shapes, distinct per seed."""
    rng = np.random.default_rng(seed)
    w, h = size
    x = np.linspace(0, 1, w)[None, :]
    y = np.linspace(0, 1, h)[:, None]
    base = np.stack(
        [
            (np.sin(x * rng.uniform(2, 9)) * 0.5 + 0.5) * 255 * np.ones_like(y),
            (np.cos(y * rng.uniform(2, 9)) * 0.5 + 0.5) * 255 * np.ones_like(x),
            ((x + y) / 2) * 255,
        ],
        axis=-1,
    ).astype("uint8")
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    for _ in range(12):
        x0, y0 = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        x1, y1 = x0 + int(rng.integers(30, 200)), y0 + int(rng.integers(30, 160))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=color)
    return img


def jpeg_bytes(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


class FakeFetcher:
    """Serves canned responses by URL; anything else is a fetch error."""

    def __init__(self, routes: dict[str, FetchResult | Callable[[], FetchResult] | str]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def fetch(self, url: str, **kwargs: Any) -> FetchResult:
        self.calls.append(url)
        r = self.routes.get(url)
        if r is None:
            for key, val in self.routes.items():
                if key.endswith("*") and url.startswith(key[:-1]):
                    r = val
                    break
        if r is None:
            raise FetchError("network_error", "no route in test")
        if isinstance(r, str):
            raise FetchError(r)
        res = r() if callable(r) else r
        max_bytes = kwargs.get("max_bytes")
        if max_bytes is not None and len(res.body) > max_bytes:
            raise FetchError("too_large")
        return res


def ok(url: str, body: bytes, ctype: str = "text/html") -> FetchResult:
    return FetchResult(url=url, final_url=url, status=200, content_type=ctype, body=body, headers={})


class FakeGrokTransport:
    """Answers each call by its schema name ("describe", "search", ...)."""

    def __init__(
        self,
        answers: dict[str, dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]],
        citations: list[str] | None = None,
    ) -> None:
        self.answers = answers
        self.citations = citations or []
        self.payloads: list[dict[str, Any]] = []

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        name = payload["text"]["format"]["name"]
        ans = self.answers[name]
        data = ans(payload) if callable(ans) else ans
        return {
            "id": f"resp-{name}",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(data),
                            "annotations": [{"type": "url_citation", "url": u} for u in self.citations],
                        }
                    ],
                }
            ],
            "usage": {"input_tokens": 1000, "output_tokens": 200, "cost_in_usd_ticks": 25_000_000},
        }


@pytest.fixture
def settings(tmp_path: Any) -> Settings:
    s = Settings()
    s.writer.state_dir = str(tmp_path / "state")
    s.writer.kill_switch_file = str(tmp_path / "state" / "KILL")
    s.media.ocr = False
    return s


POST_TIME = datetime(2026, 11, 20, 15, 0, tzinfo=UTC)
