"""Regression tests for the code-review findings fixed in Phase 8."""

from __future__ import annotations

import http.server
import threading
import time
from datetime import UTC, datetime
from typing import Any, ClassVar

import pytest

from mcnw.config import GateConfig, GrokConfig, MediaConfig
from mcnw.evidence.sources import SourceVerifier, Wayback, capture_ts
from mcnw.grok.client import GrokClient, canonical_key
from mcnw.media.process import POSTER_FRAME, _hashes
from mcnw.models import Decision, DraftNote, FrameHash, MatchGrade, PostOutcome, SourceRecord
from mcnw.safety.net import FetchError, FetchResult, SafeFetcher, UrlPolicy
from mcnw.safety.text import fence
from mcnw.verdict import coverage_ok
from tests.conftest import FakeFetcher, FakeGrokTransport, jpeg_bytes, make_image, ok

POST_TIME = datetime(2026, 11, 20, tzinfo=UTC)
GATE = GateConfig()


def post_hashes(seed: int, key: str = "3_1") -> list[FrameHash]:
    return _hashes(key, [make_image(seed)])


def test_capture_ts() -> None:
    assert capture_ts("https://web.archive.org/web/20190302130000im_/https://a.example/i.jpg") == "20190302130000"
    assert capture_ts("https://a.example/i.jpg") is None


def test_wayback_redirect_to_newer_capture_is_not_proof() -> None:
    """Review: /web/2019...im_/img redirects to a 2026 capture of a swapped image."""
    page_url, img = "https://site.example/a", "https://site.example/img.jpg"
    photo = jpeg_bytes(make_image(1))
    newer = "https://web.archive.org/web/20261119000000im_/" + img

    def redirected() -> FetchResult:
        return FetchResult(
            url="", final_url=newer, status=200, content_type="image/jpeg", body=photo, headers={}, redirects=[newer]
        )

    routes: dict[str, Any] = {
        page_url: ok(page_url, f'<html><meta property="og:image" content="{img}"><p>x</p></html>'.encode()),
        img: ok(img, photo, "image/jpeg"),
        f"https://web.archive.org/web/20190302130000im_/{img}": redirected,
    }

    class WB(Wayback):
        def captures_before(self, url: str, cutoff: datetime) -> list[str]:
            return ["20190302130000"] if url == img else []

    f = FakeFetcher(routes)
    rec = SourceVerifier(f, MediaConfig(), GATE, WB(f)).verify(page_url, post_hashes(1), POST_TIME)  # type: ignore[arg-type]
    assert rec.match is not MatchGrade.none
    assert rec.date_proof.value != "archived" and rec.earliest_evidence_at is None and rec.matched_frames == []


def test_only_frames_matched_by_archived_bytes_count() -> None:
    """Review: page carries photos A and B; only A was archived before the cutoff."""
    page_url = "https://site.example/two"
    img_a, img_b = "https://site.example/a.jpg", "https://site.example/b.jpg"
    a, b = jpeg_bytes(make_image(1)), jpeg_bytes(make_image(2))
    html = f'<html><img src="{img_a}"><img src="{img_b}"><p>text</p></html>'.encode()
    routes: dict[str, Any] = {
        page_url: ok(page_url, html),
        img_a: ok(img_a, a, "image/jpeg"),
        img_b: ok(img_b, b, "image/jpeg"),
        f"https://web.archive.org/web/20190101000000im_/{img_a}": ok("", a, "image/jpeg"),
    }

    class WB(Wayback):
        def captures_before(self, url: str, cutoff: datetime) -> list[str]:
            return ["20190101000000"] if url == img_a else []

    f = FakeFetcher(routes)
    hashes = post_hashes(1, "3_1") + post_hashes(2, "3_2")
    rec = SourceVerifier(f, MediaConfig(), GATE, WB(f)).verify(page_url, hashes, POST_TIME)  # type: ignore[arg-type]
    assert rec.date_proof.value == "archived"
    assert all(m.startswith("3_1:") for m in rec.matched_frames)
    ok_cov, why = coverage_ok({"3_1": ("photo", 1), "3_2": ("photo", 1)}, [rec])
    assert not ok_cov and why == "media_not_matched:3_2"


def test_one_still_matching_two_keyframes_is_one_piece_of_evidence() -> None:
    video = {"7_1": ("video", 6)}
    still = SourceRecord(
        url="https://a.example", matched_frames=["7_1:0|https://a.example/t.jpg", "7_1:3|https://a.example/t.jpg"]
    )
    copy = SourceRecord(
        url="https://b.example", matched_frames=["7_1:0|https://b.example/t.jpg", "7_1:3|https://b.example/t.jpg"]
    )
    assert not coverage_ok(video, [still, copy])[0]
    poster = SourceRecord(
        url="https://c.example", matched_frames=["7_1:-1|https://c.example/p.jpg", "7_1:2|https://c.example/q.jpg"]
    )
    assert not coverage_ok(video, [poster])[0]
    two = SourceRecord(
        url="https://d.example", matched_frames=["7_1:1|https://d.example/1.jpg", "7_1:4|https://d.example/2.jpg"]
    )
    assert coverage_ok(video, [two])[0]


def test_poster_frame_gets_its_own_id() -> None:
    hashes = _hashes("7_1", [make_image(1), make_image(2), make_image(3)], poster=True)
    assert {h.frame for h in hashes} == {0, 1, POSTER_FRAME}


class _Drip(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        for _ in range(40):
            try:
                self.wfile.write(b"x")
                self.wfile.flush()
            except OSError:
                return
            time.sleep(0.25)

    def log_message(self, *a: Any) -> None:
        return


def test_slow_drip_body_hits_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcnw.safety import net

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Drip)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # Allow loopback for this test only.
    monkeypatch.setattr(net, "_check_peer", lambda sock: None)
    monkeypatch.setattr(net, "validate_url", lambda url, policy: url)
    try:
        f = SafeFetcher(UrlPolicy(ports=(port,), resolve=False, blocked_hosts=()), read_timeout=5, deadline_s=1.0)
        started = time.monotonic()
        with pytest.raises(FetchError) as exc:
            f.fetch(f"http://127.0.0.1:{port}/", max_bytes=10_000)
        assert exc.value.reason == "deadline"
        assert time.monotonic() - started < 4
    finally:
        server.shutdown()


def test_transient_outcomes_are_retried() -> None:
    from mcnw.app import is_final

    def out(reasons: list[str], decision: Decision = Decision.abstain) -> PostOutcome:
        return PostOutcome(post_id="1", decision=decision, reasons=reasons)

    assert not is_final(out(["budget_exceeded"]))
    assert not is_final(out(["fixture_missing"]))
    assert not is_final(out(["no_model_configured"]))
    assert not is_final(out(["media_unavailable:network_error"]))
    assert not is_final(out(["error:GrokError"], Decision.error))
    assert is_final(out(["media_unavailable:decompression_bomb"]))
    assert is_final(out(["no_pixel_match"]))
    w = PostOutcome(
        post_id="1", decision=Decision.write, note=DraftNote(post_id="1", text="t", urls=[], misleading_tags=[])
    )
    assert is_final(w)


def test_non_json_200_is_an_api_error() -> None:
    from mcnw.xapi.client import XApiError, XClient

    class R:
        status_code = 200
        headers: ClassVar[dict[str, str]] = {}
        text = "<html>gateway</html>"

        def json(self) -> Any:
            raise ValueError("not json")

    class S:
        def request(self, method: str, url: str, **kw: Any) -> R:
            return R()

    with pytest.raises(XApiError):
        XClient(S(), sleep=lambda s: None).quota()


def test_run_loop_survives_an_unexpected_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcnw import app as app_mod

    calls = {"n": 0}
    stop = threading.Event()

    def boom(app: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] >= 2:
            stop.set()
        raise RuntimeError("unexpected")

    class FakeApp:
        class settings:  # noqa: N801
            class writer:  # noqa: N801
                poll_interval_s = 0

    monkeypatch.setattr(app_mod, "run_once", boom)
    app_mod.run_loop(FakeApp(), stop)  # type: ignore[arg-type]
    assert calls["n"] == 2


def test_search_calls_send_max_turns() -> None:
    t = FakeGrokTransport({"x": {}})
    GrokClient(t, GrokConfig(max_turns=3)).call(
        purpose="x", system="s", user=[], schema={}, tools=[{"type": "web_search"}]
    )
    GrokClient(t, GrokConfig()).call(purpose="x", system="s", user=[], schema={})
    assert t.payloads[0]["max_turns"] == 3 and "max_turns" not in t.payloads[1]


def test_replay_keys_ignore_fence_nonces() -> None:
    a = {"input": [{"role": "user", "content": [{"type": "input_text", "text": fence("post", "same text")}]}]}
    b = {"input": [{"role": "user", "content": [{"type": "input_text", "text": fence("post", "same text")}]}]}
    c = {"input": [{"role": "user", "content": [{"type": "input_text", "text": fence("post", "other text")}]}]}
    assert canonical_key(a) == canonical_key(b) != canonical_key(c)


def test_failed_download_raises_instead_of_shrinking_the_eval_set() -> None:
    from mcnw.eval.dataset import stream_tsv

    with pytest.raises(RuntimeError):
        list(stream_tsv("http://127.0.0.1:9/notes-00000.zip"))
