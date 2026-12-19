"""Wiring: build services from settings and secrets, run one pass or a loop, serve health."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mcnw.config import Secrets, Settings, SubmissionMode
from mcnw.evidence.reverse import NoReverseSearch, ReverseImageSearch, TinEyeSearch
from mcnw.evidence.sources import SourceVerifier, Wayback
from mcnw.grok.client import GrokClient, LiveTransport, RecordingTransport, ReplayTransport, Transport
from mcnw.models import Decision, PostOutcome
from mcnw.ops.guards import Budget, KillSwitch, submission_permission
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS
from mcnw.ops.store import Store
from mcnw.pipeline import Pipeline, Services
from mcnw.safety.net import SafeFetcher
from mcnw.submit import Submitter
from mcnw.xapi.client import RateLimited, XApiError, XClient, make_x_media_lookup
from mcnw.xapi.eligible import FetchStats, iter_media_posts

logger = logging.getLogger("mcnw.app")


@dataclass
class App:
    settings: Settings
    secrets: Secrets
    store: Store
    kill: KillSwitch
    budget: Budget
    pipeline: Pipeline
    submitter: Submitter
    x: XClient | None


def build_app(
    settings: Settings,
    secrets: Secrets,
    *,
    grok_mode: str = "live",
    fixtures_dir: str | None = None,
    env: dict[str, str] | None = None,
) -> App:
    state = Path(settings.writer.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    store = Store(state / "writer.sqlite3")
    kill = KillSwitch(settings.writer.kill_switch_file, env)
    budget = Budget(store, settings.budget.daily_usd_cap, settings.budget.max_usd_per_post)
    fetcher = SafeFetcher()
    x_lookup = None
    if secrets.x_bearer_token is not None:
        x_lookup = make_x_media_lookup(secrets.x_bearer_token.get_secret_value())
    verifier = SourceVerifier(fetcher, settings.media, settings.gate, Wayback(fetcher), x_lookup)
    grok: GrokClient | None = None
    transport: Transport | None = None
    if grok_mode == "replay":
        transport = ReplayTransport(fixtures_dir or "eval/fixtures/grok")
    elif secrets.xai_api_key is not None:
        live = LiveTransport(secrets.xai_api_key.get_secret_value(), settings.grok)
        transport = RecordingTransport(live, fixtures_dir) if grok_mode == "record" and fixtures_dir else live
    if transport is not None:
        grok = GrokClient(transport, settings.grok, budget)
    reverse: ReverseImageSearch = NoReverseSearch()
    if settings.reverse_image.provider == "tineye" and secrets.tineye_api_key is not None:
        reverse = TinEyeSearch(secrets.tineye_api_key.get_secret_value(), settings.reverse_image.max_results)
    x = XClient.from_secrets(secrets) if secrets.has_x else None
    services = Services(
        settings=settings,
        fetcher=fetcher,
        verifier=verifier,
        grok=grok,
        reverse=reverse,
        evaluate_note=x.evaluate_note if x else None,
    )
    return App(
        settings, secrets, store, kill, budget, Pipeline(services), Submitter(settings, secrets, kill, store, x, env), x
    )


# Abstain reasons caused by our side (money, keys, network, fixtures), not by the post:
# the post is retried on a later run instead of being marked processed.
TRANSIENT_PREFIXES = (
    "budget_exceeded",
    "fixture_missing",
    "no_model_configured",
    "error:",
    "submit_skipped",
    "submit_failed_unknown_state",
)
MAX_ATTEMPTS = 3  # retryable outcomes are retried at most this many times per post
TRANSIENT_MEDIA_ERRORS = ("network_error", "deadline", "dns_failed", "http_status", "ffmpeg_timeout", "ffmpeg_missing")


def is_final(outcome: PostOutcome) -> bool:
    """True when the decision is about the post itself and should not be retried."""
    if outcome.decision is Decision.error:
        return False
    for r in outcome.reasons:
        if r.startswith(TRANSIENT_PREFIXES):
            return False
        if r.startswith("media_unavailable:") and any(e in r for e in TRANSIENT_MEDIA_ERRORS):
            return False
    return True


def run_once(app: App) -> dict[str, Any]:
    """One pass over the eligible feed. Returns a summary."""
    summary: dict[str, Any] = {"processed": 0, "decisions": {}, "stopped": None}
    if app.kill.engaged():
        summary["stopped"] = "kill_switch"
        return summary
    if app.x is None:
        summary["stopped"] = "no_x_credentials"
        return summary
    stats = FetchStats()
    test_mode = app.settings.submission.mode is not SubmissionMode.live
    try:
        for pwc in iter_media_posts(
            app.x,
            app.store,
            test_mode=test_mode,
            want=app.settings.writer.max_posts_per_run,
            languages=app.settings.writer.languages,
            feed_size=app.settings.writer.feed_size,
            stats=stats,
        ):
            if app.kill.engaged():
                summary["stopped"] = "kill_switch"
                break
            if not app.budget.can_start_post():
                summary["stopped"] = "daily_budget"
                break
            outcome = app.pipeline.process(pwc)
            try:
                outcome = app.submitter.handle(outcome)
            except (XApiError, OSError, ValueError) as exc:
                # e.g. GET /2/notes/quota failed: keep the draft and its cost on record.
                outcome.reasons.append(f"submit_skipped:{type(exc).__name__}")
            app.store.record_decision(
                pwc.post.post_id,
                outcome.decision.value,
                outcome.reasons,
                outcome.note.text if outcome.note else None,
                outcome.model_dump(mode="json"),
                outcome.cost_usd,
            )
            if is_final(outcome) or app.store.bump_attempts(pwc.post.post_id) >= MAX_ATTEMPTS:
                app.store.mark_processed(pwc.post.post_id)
            if "budget_exceeded" in outcome.reasons:
                summary["stopped"] = "daily_budget"
            summary["processed"] += 1
            summary["decisions"][outcome.decision.value] = summary["decisions"].get(outcome.decision.value, 0) + 1
            log(
                logger,
                logging.INFO,
                "post done",
                post_id=pwc.post.post_id,
                decision=outcome.decision.value,
                reasons=outcome.reasons,
                cost_usd=outcome.cost_usd,
                submitted=outcome.submitted,
                note=outcome.note.text if outcome.note else None,
            )
    except RateLimited as exc:
        summary["stopped"] = f"rate_limited:{exc.wait_s:.0f}s"
    except XApiError as exc:
        summary["stopped"] = f"x_api_error:{exc.status}"
    summary["fetch"] = {
        "pages": stats.pages,
        "posts": stats.posts,
        "in_scope": stats.in_scope,
        "skipped": stats.skipped,
    }
    app.store.put("last_run", {"ts": time.time(), **summary})
    METRICS.set("spent_today_usd", app.store.spent_on())
    METRICS.set("last_run_timestamp", time.time())
    return summary


def health(app: App) -> tuple[int, dict[str, Any]]:
    last = app.store.get("last_run", {}) or {}
    perm = submission_permission(app.settings, app.secrets, app.kill)
    body = {
        "status": "ok",
        "kill_switch": app.kill.engaged(),
        "submission": {"mode": app.settings.submission.mode.value, "allowed": perm.allowed, "reason": perm.reason},
        "budget": {
            "daily_cap_usd": app.budget.daily_cap,
            "spent_today_usd": round(app.store.spent_on(), 4),
            "remaining_usd": round(app.budget.remaining_today(), 4),
        },
        "last_run": last,
        "model_configured": app.pipeline.s.grok is not None,
        "x_configured": app.x is not None,
    }
    stale = bool(last) and time.time() - float(last.get("ts", 0)) > 3 * app.settings.writer.poll_interval_s
    if stale:
        body["status"] = "stale"
    if app.kill.engaged():
        body["status"] = "killed"
    return (200 if body["status"] == "ok" else 503), body


def serve_health(app: App, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/healthz":
                code, body = health(app)
                data = json.dumps(body, default=str).encode()
                ctype = "application/json"
            elif self.path == "/metrics":
                code, data, ctype = 200, METRICS.render().encode(), "text/plain; version=0.0.4"
            else:
                code, data, ctype = 404, b"not found\n", "text/plain"
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run_loop(app: App, stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    while not stop.is_set():
        try:
            summary = run_once(app)
        except Exception as exc:  # noqa: BLE001 - a long-running service must survive one bad pass
            log(logger, logging.ERROR, "run failed", error=f"{type(exc).__name__}: {exc}"[:300])
            summary = {"stopped": f"exception:{type(exc).__name__}"}
        log(logger, logging.INFO, "run summary", **summary)
        if summary.get("stopped") == "kill_switch":
            log(logger, logging.WARNING, "kill switch engaged; idling")
        stop.wait(app.settings.writer.poll_interval_s)
