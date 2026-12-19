"""Optional reverse image search. Off by default (``reverse_image.provider = "none"``).

Provider implemented: TinEye's commercial search API (https://services.tineye.com/developers/tineyeapi/),
which returns matching pages with crawl dates and can sort by the oldest crawl. It
needs the owner's ``TINEYE_API_KEY``; it has not been exercised against the live API
from this repository (no key was available), so the response parsing is defensive.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import requests

from mcnw.ops.logs import log

logger = logging.getLogger("mcnw.reverse")


class ReverseImageSearch(Protocol):
    def search(self, jpeg: bytes) -> list[dict[str, str]]: ...


class NoReverseSearch:
    def search(self, jpeg: bytes) -> list[dict[str, str]]:
        return []


class TinEyeSearch:
    URL = "https://api.tineye.com/rest/search/"

    def __init__(self, api_key: str, max_results: int = 20, session: requests.Session | None = None) -> None:
        self._key = api_key
        self.max_results = max_results
        self.session = session or requests.Session()
        self.session.trust_env = False

    def search(self, jpeg: bytes) -> list[dict[str, str]]:
        try:
            resp = self.session.post(
                self.URL,
                headers={"x-api-key": self._key},
                files={"image_upload": ("media.jpg", jpeg, "image/jpeg")},
                data={"sort": "crawl_date", "order": "asc", "limit": str(self.max_results)},
                timeout=60,
            )
        except requests.RequestException as exc:
            log(logger, logging.WARNING, "reverse search failed", error=type(exc).__name__)
            return []
        if resp.status_code != 200:
            log(logger, logging.WARNING, "reverse search http error", status=resp.status_code)
            return []
        try:
            data: Any = resp.json()
        except ValueError:
            return []
        out: list[dict[str, str]] = []
        matches = (data.get("results") or {}).get("matches") or [] if isinstance(data, dict) else []
        for m in matches:
            if not isinstance(m, dict):
                continue
            for b in m.get("backlinks") or []:
                if isinstance(b, dict) and isinstance(b.get("backlink"), str):
                    out.append({"url": b["backlink"], "crawl_date": str(b.get("crawl_date", ""))})
        return out[: self.max_results]
