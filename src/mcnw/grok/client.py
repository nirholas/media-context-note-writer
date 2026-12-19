"""xAI Responses API client with structured outputs, retries, cost accounting and
record/replay fixtures.

Transport is pluggable:

* :class:`LiveTransport` calls ``POST {base_url}/responses``.
* :class:`RecordingTransport` wraps a live transport and saves every raw response.
* :class:`ReplayTransport` answers only from saved responses and raises
  :class:`FixtureMissing` otherwise; the pipeline turns that into an abstain.

Fixture keys are a SHA-256 of the canonical request with images replaced by the
SHA-256 of their bytes, so replays are byte-for-byte reproducible.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import requests

from mcnw.config import GrokConfig
from mcnw.ops.guards import Budget
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS

logger = logging.getLogger("mcnw.grok")

TICKS_PER_USD = 10_000_000_000


class GrokError(Exception):
    pass


class FixtureMissing(GrokError):
    pass


class Transport(Protocol):
    def send(self, payload: dict[str, Any]) -> dict[str, Any]: ...


_NONCE = re.compile(r"(<<UNTRUSTED_[A-Z0-9_]*?_|<<END_|END_)[0-9a-f]{12}")


def canonical_key(payload: dict[str, Any]) -> str:
    def scrub(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: scrub(v) for k, v in sorted(obj.items())}
        if isinstance(obj, list):
            return [scrub(v) for v in obj]
        if isinstance(obj, str) and obj.startswith("data:image/"):
            return "img-sha256:" + hashlib.sha256(obj.encode()).hexdigest()
        if isinstance(obj, str):
            # fence() puts a fresh random nonce in every prompt; replay must not depend on it.
            return _NONCE.sub(r"\1NONCE", obj)
        return obj

    blob = json.dumps(scrub(payload), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class LiveTransport:
    def __init__(
        self,
        api_key: str,
        cfg: GrokConfig,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.sleep = sleep

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.cfg.base_url.rstrip("/") + "/responses"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self.session.post(url, headers=headers, json=payload, timeout=self.cfg.timeout_s)
            except requests.RequestException as exc:
                if attempt > self.cfg.max_retries:
                    raise GrokError(f"network error: {type(exc).__name__}") from exc
                self.sleep(min(5.0 * 2**attempt, 120.0))
                continue
            METRICS.inc("grok_requests_total", status=str(resp.status_code))
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt > self.cfg.max_retries:
                    raise GrokError(f"xAI API {resp.status_code} after {attempt} attempts")
                retry_after = resp.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else min(5.0 * 2**attempt, 120.0)
                self.sleep(min(wait, 300.0))
                continue
            if resp.status_code != 200:
                # Body may echo the request; keep it short and never include headers.
                raise GrokError(f"xAI API {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            if not isinstance(data, dict):
                raise GrokError("unexpected response shape")
            return data


class RecordingTransport:
    def __init__(self, inner: Transport, directory: str | Path) -> None:
        self.inner = inner
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = self.inner.send(payload)
        key = canonical_key(payload)
        (self.dir / f"{key}.json").write_text(
            json.dumps({"key": key, "response": data}, ensure_ascii=False), encoding="utf-8"
        )
        return data


class ReplayTransport:
    is_replay = True  # replayed responses cost nothing and are never charged

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        key = canonical_key(payload)
        path = self.dir / f"{key}.json"
        if not path.exists():
            raise FixtureMissing(key)
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data["response"])


@dataclass
class GrokResult:
    data: dict[str, Any]
    text: str
    citations: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    response_id: str | None = None
    tool_calls: int = 0


def image_part(jpeg: bytes, detail: str = "high") -> dict[str, Any]:
    b64 = base64.b64encode(jpeg).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}", "detail": detail}


def text_part(text: str) -> dict[str, Any]:
    return {"type": "input_text", "text": text}


def web_search_tool(image_search: bool = True) -> dict[str, Any]:
    return {"type": "web_search", "enable_image_understanding": True, "enable_image_search": image_search}


def x_search_tool(to_date: str | None = None, from_date: str | None = None) -> dict[str, Any]:
    tool: dict[str, Any] = {
        "type": "x_search",
        "enable_image_understanding": True,
        "enable_video_understanding": True,
    }
    if to_date:
        tool["to_date"] = to_date
    if from_date:
        tool["from_date"] = from_date
    return tool


def extract_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return str(data["output_text"])
    parts: list[str] = []
    for item in data.get("output", []) or []:
        if isinstance(item, dict) and item.get("type") == "message":
            for block in item.get("content", []) or []:
                if isinstance(block, dict) and block.get("type") == "output_text":
                    parts.append(str(block.get("text", "")))
    return "".join(parts)


def extract_citations(data: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    for c in data.get("citations", []) or []:
        if isinstance(c, str):
            urls.append(c)
        elif isinstance(c, dict) and isinstance(c.get("url"), str):
            urls.append(c["url"])
    for item in data.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for block in item.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            for ann in block.get("annotations", []) or []:
                if isinstance(ann, dict) and isinstance(ann.get("url"), str):
                    urls.append(ann["url"])
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def count_tool_calls(data: dict[str, Any]) -> int:
    usage = data.get("usage") or {}
    n = usage.get("num_server_side_tools_used")
    if isinstance(n, int):
        return n
    return sum(
        1
        for item in data.get("output", []) or []
        if isinstance(item, dict) and str(item.get("type", "")).endswith("_call")
    )


def response_cost(data: dict[str, Any], cfg: GrokConfig) -> float:
    usage = data.get("usage") or {}
    ticks = usage.get("cost_in_usd_ticks")
    if isinstance(ticks, int | float) and ticks > 0:
        return float(ticks) / TICKS_PER_USD
    inp = float(usage.get("input_tokens") or 0)
    cached = float((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    out = float(usage.get("output_tokens") or 0)
    tokens = (inp - cached) * cfg.input_per_m / 1e6 + cached * cfg.cached_input_per_m / 1e6 + out * cfg.output_per_m / 1e6
    details = usage.get("server_side_tool_usage_details")
    if isinstance(details, dict):
        # Live responses itemise tool use: web search per call, X search per post and
        # per profile fetched (num_sources_used stays 0 for X search).
        return (
            tokens
            + float(details.get("web_search_calls") or 0) * cfg.web_search_per_k / 1000
            + float(details.get("x_posts_fetched") or 0) * cfg.x_search_per_k_posts / 1000
            + float(details.get("x_users_fetched") or 0) * cfg.x_search_per_k_profiles / 1000
        )
    tools = count_tool_calls(data)
    return (
        tokens
        + tools * cfg.web_search_per_k / 1000
        + float(usage.get("num_sources_used") or 0) * cfg.x_search_per_k_posts / 1000
    )


def estimate_cost(payload: dict[str, Any], cfg: GrokConfig, max_output_tokens: int = 4000) -> float:
    """Upper-bound estimate used for the budget check before a call."""
    text_chars = 0
    images = 0
    for msg in payload.get("input", []):
        content = msg.get("content")
        if isinstance(content, str):
            text_chars += len(content)
        else:
            for part in content or []:
                if part.get("type") == "input_text":
                    text_chars += len(part.get("text", ""))
                elif part.get("type") == "input_image":
                    images += 1
    has_tools = bool(payload.get("tools"))
    # Search results flow back as input tokens: budget 4k tokens per tool call.
    input_tokens = text_chars / 3.5 + images * 1800 + (cfg.max_search_tool_calls * 4000 if has_tools else 0)
    tool_fees = (
        cfg.max_search_tool_calls * cfg.web_search_per_k / 1000
        + cfg.max_x_posts_fetched * cfg.x_search_per_k_posts / 1000
        if has_tools
        else 0.0
    )
    reasoning_out = max_output_tokens * 3
    return input_tokens * cfg.input_per_m / 1e6 + reasoning_out * cfg.output_per_m / 1e6 + tool_fees


class GrokClient:
    def __init__(self, transport: Transport, cfg: GrokConfig, budget: Budget | None = None) -> None:
        self.transport = transport
        self.cfg = cfg
        self.budget = budget
        self.post_spend: dict[str, float] = {}

    def call(
        self,
        *,
        purpose: str,
        system: str,
        user: list[dict[str, Any]],
        schema: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        post_id: str | None = None,
        model: str | None = None,
    ) -> GrokResult:
        payload: dict[str, Any] = {
            "model": model or self.cfg.model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "text": {"format": {"type": "json_schema", "name": purpose, "schema": schema, "strict": True}},
            "store": False,
        }
        if tools:
            payload["tools"] = tools
            payload["max_turns"] = self.cfg.max_turns
        spent = self.post_spend.get(post_id or "", 0.0)
        if self.budget is not None:
            self.budget.check(estimate_cost(payload, self.cfg), spent)
        started = time.monotonic()
        data = self.transport.send(payload)
        cost = response_cost(data, self.cfg)
        if self.budget is not None and not getattr(self.transport, "is_replay", False):
            self.budget.charge(f"grok:{purpose}", cost, post_id)
        self.post_spend[post_id or ""] = spent + cost
        METRICS.inc("grok_cost_usd_total", cost, purpose=purpose)
        text = extract_text(data)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GrokError(f"{purpose}: response is not JSON") from exc
        if not isinstance(parsed, dict):
            raise GrokError(f"{purpose}: response JSON is not an object")
        log(
            logger,
            logging.INFO,
            "grok call",
            purpose=purpose,
            post_id=post_id,
            cost_usd=round(cost, 5),
            seconds=round(time.monotonic() - started, 2),
            tool_calls=count_tool_calls(data),
        )
        return GrokResult(
            data=parsed,
            text=text,
            citations=extract_citations(data),
            cost_usd=cost,
            response_id=data.get("id"),
            tool_calls=count_tool_calls(data),
        )
