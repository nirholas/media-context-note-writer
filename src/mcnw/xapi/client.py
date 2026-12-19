"""Community Notes / X API client (OAuth 1.0a) with rate-limit handling.

Endpoints used (https://docs.x.com/x-api/community-notes/introduction):

* ``GET  /2/notes/search/posts_eligible_for_notes``
* ``POST /2/evaluate_note``
* ``POST /2/notes``           (only through ``mcnw.submit``, behind the submission guard)
* ``GET  /2/notes/search/notes_written``
* ``GET  /2/notes/quota``
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlencode

from mcnw.config import Secrets
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS

API_BASE = "https://api.x.com"
logger = logging.getLogger("mcnw.xapi")


class XApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message
        super().__init__(f"X API {status}: {message}")


class RateLimited(XApiError):
    def __init__(self, wait_s: float, message: str = "rate limited") -> None:
        self.wait_s = wait_s
        super().__init__(429, message)


class _Response(Protocol):
    status_code: int
    headers: Any
    text: str

    def json(self) -> Any: ...


class _Session(Protocol):
    def request(self, method: str, url: str, **kwargs: Any) -> _Response: ...


def api_error_message(text: str) -> str:
    try:
        body = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text[:500]
    parts: list[str] = []
    for err in body.get("errors", []) if isinstance(body, dict) else []:
        if isinstance(err, dict) and "message" in err:
            parts.append(str(err["message"]))
    if isinstance(body, dict) and body.get("detail"):
        parts.append(str(body["detail"]))
    if parts:
        return "; ".join(parts)[:500]
    if isinstance(body, dict) and body.get("title"):
        return str(body["title"])
    return text[:500]


def rate_limit_wait(resp: _Response, now: float | None = None, default: float = 60.0) -> float:
    """Seconds to wait after a 429, from Retry-After or x-rate-limit-reset."""
    now = time.time() if now is None else now
    headers = {str(k).lower(): str(v) for k, v in dict(resp.headers or {}).items()}
    retry_after = headers.get("retry-after", "").strip()
    if retry_after.isdigit():
        return float(retry_after)
    reset = headers.get("x-rate-limit-reset", "").strip()
    if reset.isdigit():
        return max(float(reset) - now, 1.0)
    return default


class XClient:
    def __init__(
        self,
        session: _Session,
        *,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        max_wait_s: float = 900.0,
    ) -> None:
        self.session = session
        self.max_retries = max_retries
        self.sleep = sleep
        self.max_wait_s = max_wait_s

    @classmethod
    def from_secrets(cls, secrets: Secrets, **kwargs: Any) -> XClient:
        from requests_oauthlib import OAuth1Session

        if not secrets.has_x:
            raise XApiError(0, "X API credentials are not configured")
        assert secrets.x_api_key and secrets.x_api_key_secret
        assert secrets.x_access_token and secrets.x_access_token_secret
        session = OAuth1Session(
            secrets.x_api_key.get_secret_value(),
            client_secret=secrets.x_api_key_secret.get_secret_value(),
            resource_owner_key=secrets.x_access_token.get_secret_value(),
            resource_owner_secret=secrets.x_access_token_secret.get_secret_value(),
        )
        session.trust_env = False
        return cls(session, **kwargs)

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        retry: bool = True,
    ) -> dict[str, Any]:
        """``retry=False`` sends exactly once: used for POST /2/notes, where a resend
        after a timeout could create a duplicate note."""
        url = API_BASE + path + (("?" + urlencode(params)) if params else "")
        retries = self.max_retries if retry else 0
        attempt = 0
        while True:
            attempt += 1
            kwargs: dict[str, Any] = {"timeout": 30}
            if body is not None:
                kwargs["json"] = body
            try:
                resp = self.session.request(method, url, **kwargs)
            except Exception as exc:
                if attempt > retries:
                    raise XApiError(0, f"network error: {type(exc).__name__}") from exc
                self.sleep(min(2.0**attempt, 60.0))
                continue
            METRICS.inc("x_api_requests_total", path=path.split("?")[0], status=str(resp.status_code))
            if resp.status_code == 429:
                wait = rate_limit_wait(resp)
                log(logger, logging.WARNING, "rate limited", path=path, wait_s=wait, attempt=attempt)
                if attempt > retries or wait > self.max_wait_s:
                    raise RateLimited(wait, api_error_message(resp.text))
                self.sleep(wait)
                continue
            if resp.status_code >= 500 and attempt <= retries:
                self.sleep(min(2.0**attempt, 60.0))
                continue
            if resp.status_code >= 400:
                raise XApiError(resp.status_code, api_error_message(resp.text))
            try:
                data = resp.json()
            except ValueError as exc:  # an HTML error page from a proxy, a truncated body...
                raise XApiError(resp.status_code, "response is not JSON") from exc
            if not isinstance(data, dict):
                raise XApiError(resp.status_code, "unexpected response shape")
            return data

    # ----------------------------------------------------------------- endpoints
    def posts_eligible_for_notes(
        self,
        *,
        test_mode: bool,
        max_results: int,
        feed_size: str = "small",
        pagination_token: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "test_mode": "true" if test_mode else "false",
            "max_results": max(1, min(int(max_results), 100)),
            "post_selection": f"feed_size:{feed_size},feed_lang:en",
            "tweet.fields": "author_id,created_at,referenced_tweets,media_metadata,note_tweet,"
            "note_request_suggestions,suggested_source_links_with_counts,lang,possibly_sensitive,"
            "matched_media_notes",
            "expansions": "attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys",
            "media.fields": "alt_text,duration_ms,height,media_key,preview_image_url,type,url,width,variants",
        }
        if pagination_token:
            params["pagination_token"] = pagination_token
        return self.request("GET", "/2/notes/search/posts_eligible_for_notes", params=params)

    def evaluate_note(self, post_id: str, note_text: str) -> float:
        data = self.request("POST", "/2/evaluate_note", body={"post_id": post_id, "note_text": note_text})
        score = data.get("data", {}).get("claim_opinion_score")
        if not isinstance(score, int | float):
            raise XApiError(200, "evaluate_note returned no claim_opinion_score")
        return float(score)

    def create_note(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Callers: only mcnw.submit.Submitter, after submission_permission() allowed it.
        return self.request("POST", "/2/notes", body=payload, retry=False)

    def quota(self) -> dict[str, Any]:
        return dict(self.request("GET", "/2/notes/quota").get("data", {}))

    def notes_written(self, *, test_mode: bool, max_results: int = 50) -> dict[str, Any]:
        return self.request(
            "GET",
            "/2/notes/search/notes_written",
            params={
                "test_mode": "true" if test_mode else "false",
                "max_results": max_results,
                "note.fields": "id,info,status,test_result",
            },
        )


def make_x_media_lookup(bearer: str, session: Any | None = None) -> Any:
    """post id -> XPostMedia (verified author, image URLs), via GET /2/tweets/:id with an
    app bearer token that has read access. Owner-enabled; returns None when the post is
    unavailable. Video sources contribute their preview image."""
    import requests

    from mcnw.evidence.sources import XPostMedia

    sess = session or requests.Session()
    sess.trust_env = False

    def lookup(post_id: str) -> XPostMedia | None:
        if not post_id.isdigit():
            return None
        try:
            resp = sess.get(
                f"{API_BASE}/2/tweets/{post_id}",
                params={
                    "expansions": "author_id,attachments.media_keys",
                    "user.fields": "username",
                    "media.fields": "type,url,preview_image_url",
                },
                headers={"Authorization": f"Bearer {bearer}"},
                timeout=20,
            )
        except requests.RequestException:
            return None
        if resp.status_code != 200:
            return None
        data = resp.json()
        users = (data.get("includes") or {}).get("users") or []
        media = (data.get("includes") or {}).get("media") or []
        if not data.get("data") or not users:
            return None
        urls = [m.get("url") or m.get("preview_image_url") for m in media]
        return XPostMedia(author=str(users[0].get("username", "")), media_urls=[u for u in urls if isinstance(u, str)])

    return lookup
