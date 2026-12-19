"""Regression tests for what the live xAI API actually returns (smoke test, 2026-12-19).

`tests/fixtures/xai_search_probe_response.json` is a real `/v1/responses` answer (grok-4.3,
web_search + x_search with `to_date`, strict JSON schema output), with the encrypted
reasoning blobs removed. Earlier tests used hand-written responses that assumed the
citations and the model's URLs are spelled the same way; live, they are not.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcnw.config import GrokConfig, Settings
from mcnw.grok.client import extract_citations, extract_text, response_cost
from mcnw.models import Decision, PostClaim
from mcnw.pipeline import citation_key
from mcnw.verdict import verify_claim_quotes
from tests.test_pipeline import ALL, SEARCH, SRC_A, SRC_B, build, post

LIVE = json.loads((Path(__file__).parent / "fixtures" / "xai_search_probe_response.json").read_text())


def test_live_response_shape_parses() -> None:
    data = json.loads(extract_text(LIVE))
    assert set(data) == {"answer", "urls"}
    cites = extract_citations(LIVE)
    # The API cites X posts by id only, while the model writes the handle form.
    assert "https://x.com/i/status/1210759093666766854" in cites
    assert "https://x.com/HistorySlide/status/1210759093666766854" in data["urls"]
    assert "https://x.com/HistorySlide/status/1210759093666766854" not in cites
    # The request's x_search date bound is echoed back by the API.
    assert {"type": "x_search", "to_date": "2020-01-01"}.items() <= LIVE["tools"][1].items()


def test_every_model_url_in_the_live_response_matches_a_citation() -> None:
    cited = {citation_key(c) for c in extract_citations(LIVE)}
    for url in json.loads(extract_text(LIVE))["urls"]:
        assert citation_key(url) in cited, url


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://x.com/HistorySlide/status/1210759093666766854", "https://x.com/i/status/1210759093666766854"),
        ("https://twitter.com/someone/status/42424242424", "https://x.com/i/status/42424242424"),
        ("https://www.example.org/a/b/", "https://example.org/a/b"),
        ("http://example.org/a?b=1", "https://example.org/a?b=1"),
        ("https://example.org/a#frag", "https://example.org/a"),
    ],
)
def test_citation_key_equal(a: str, b: str) -> None:
    assert citation_key(a) == citation_key(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://x.com/a/status/111111", "https://x.com/i/status/111112"),
        ("https://example.org/a?b=1", "https://example.org/a?b=2"),
        ("https://example.org/a", "https://example.org.evil.test/a"),
        ("https://example.org/a", "https://example.org/a/b"),
    ],
)
def test_citation_key_different(a: str, b: str) -> None:
    assert citation_key(a) != citation_key(b)


def test_x_candidate_cited_by_id_is_kept_as_the_cited_url(settings: Settings) -> None:
    """Live bug: the model wrote x.com/<handle>/status/<id>, the citation said
    x.com/i/status/<id>; the exact string comparison dropped every X candidate."""
    handle_url = "https://x.com/someone/status/600000000000000000"
    cited_url = "https://x.com/i/status/600000000000000000"
    search: dict[str, Any] = {
        "candidates": [
            {"url": handle_url, "why": "same", "apparent_date": "2015", "apparent_place": "", "same_media_seen": True},
            *SEARCH["candidates"],
        ],
        "searched_for": [],
    }
    pipe, transport = build(settings, {**ALL, "search": search})
    transport.citations.append(cited_url)
    out = pipe.process(post())
    assert out.verdict is not None
    x_sources = [s for s in out.verdict.sources if s.kind == "x_post"]
    assert [s.url for s in x_sources] == [cited_url]
    # Without the optional X read token it is recorded but can never support a note.
    assert x_sources[0].fetch_error == "x_lookup_unavailable"


def test_web_candidate_spelled_differently_from_its_citation_is_kept(settings: Settings) -> None:
    pipe, transport = build(settings, ALL)
    transport.citations = [SRC_A + "/", SRC_B.replace("https://", "https://www.")]
    out = pipe.process(post())
    assert out.verdict is not None
    assert [s.url for s in out.verdict.sources] == [SRC_A + "/", SRC_B.replace("https://", "https://www.")]


def test_uncited_candidate_still_dropped(settings: Settings) -> None:
    pipe, transport = build(settings, ALL)
    transport.citations = ["https://news-a.example/other-story"]
    out = pipe.process(post())
    assert out.decision is Decision.abstain and out.reasons == ["no_candidates"]


def test_fallback_cost_uses_itemised_tool_usage() -> None:
    """Without cost ticks, X search must be priced per post fetched
    (server_side_tool_usage_details), not from num_sources_used, which is 0 live."""
    usage = {k: v for k, v in LIVE["usage"].items() if k != "cost_in_usd_ticks"}
    estimate = response_cost({"usage": usage}, GrokConfig())
    reported = LIVE["usage"]["cost_in_usd_ticks"] / 1e10
    assert LIVE["usage"]["num_sources_used"] == 0
    assert estimate == pytest.approx(reported, rel=0.02)


MSH_POST = "BREAKING: massive eruption in Iceland right now near Grindavik. Unreal scenes this morning."


def _claim(place: str) -> PostClaim:
    return PostClaim(
        asserts_recent=True,
        claimed_date_text="this morning",
        claimed_place=place,
        supporting_quotes=["BREAKING: massive eruption in Iceland right now near Grindavik."],
        checkable=True,
    )


def test_claimed_place_assembled_from_the_posts_own_words_is_kept() -> None:
    """Live describe answer: claimed_place "near Grindavik, Iceland" for the post above.
    The exact-substring check blanked it, so the place contradiction could never fire."""
    assert verify_claim_quotes(_claim("near Grindavik, Iceland"), MSH_POST).claimed_place == "near Grindavik, Iceland"
    assert verify_claim_quotes(_claim("Iceland"), MSH_POST).claimed_place == "Iceland"


@pytest.mark.parametrize("place", ["Reykjavik, Iceland", "Grindavik, Reykjanes", "Hawaii", ", ,"])
def test_claimed_place_with_words_not_in_the_post_is_dropped(place: str) -> None:
    assert verify_claim_quotes(_claim(place), MSH_POST).claimed_place == ""
