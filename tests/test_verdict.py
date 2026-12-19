from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from mcnw.config import GateConfig
from mcnw.models import DateProof, MatchGrade, PostClaim, SourceRecord, Verdict
from mcnw.verdict import (
    claimed_years,
    decide,
    independent_groups,
    places_distinct,
    quote_in,
    time_contradicts,
    verify_claim_quotes,
)
from tests.conftest import POST_TIME

POST_TEXT = "BREAKING: massive flood in Valencia right now"
OLD = datetime(2019, 3, 2, tzinfo=UTC)
PHOTO = {"3_1": ("photo", 1)}


def claim(**kw: Any) -> PostClaim:
    base: dict[str, Any] = {
        "media_kind": "photo",
        "asserts_recent": True,
        "claimed_place": "Valencia",
        "supporting_quotes": ["massive flood in Valencia right now"],
        "checkable": True,
    }
    base.update(kw)
    return PostClaim(**base)


def src(url: str, **kw: Any) -> SourceRecord:
    base: dict[str, Any] = {
        "url": url,
        "final_url": url,
        "fetched": True,
        "match": MatchGrade.exact,
        "matched_frames": ["3_1:0"],
        "found_by": ["search"],
        "published_at": OLD,
        "earliest_evidence_at": OLD,
        "date_proof": DateProof.archived,
        "best_phash_distance": 2,
        "best_dhash_distance": 3,
        "original_place": "Santiago, Chile",
        "place_conflicts_with_post": True,
        "text_excerpt": "Flooding in Santiago, Chile",
    }
    base.update(kw)
    return SourceRecord(**base)


def run(
    sources: list[SourceRecord],
    c: PostClaim | None = None,
    places_conflict: bool = False,
    gate: GateConfig | None = None,
    media: dict[str, tuple[str, int]] | None = None,
) -> Verdict:
    return decide(
        post_id="1",
        post_time=POST_TIME,
        claim=c or claim(),
        sources=sources,
        places_conflict=places_conflict,
        gate=gate or GateConfig(),
        post_media=media or PHOTO,
    )


TWO = ["https://news-a.example/story", "https://news-b.example/item"]


def test_writes_when_everything_holds() -> None:
    v = run([src(TWO[0]), src(TWO[1])])
    assert v.write, v.abstain_reasons
    assert v.contradiction.value == "time"
    assert v.independent_sources == 2
    assert v.confidence >= 0.85
    assert v.supporting_urls == TWO


def test_place_contradiction_needs_flags_distinct_names_and_agreement() -> None:
    c = claim(asserts_recent=False)
    assert not run([src(TWO[0]), src(TWO[1])], c, places_conflict=False).write
    v = run([src(TWO[0]), src(TWO[1])], c, places_conflict=True)
    assert v.write and v.contradiction.value == "place"
    nested = [src(u, original_place="Valencia, Spain") for u in TWO]
    assert not run(nested, c, places_conflict=True).write
    one_flag = [src(TWO[0]), src(TWO[1], place_conflicts_with_post=False)]
    assert not run(one_flag, c, places_conflict=True).write


def test_place_aliases_are_the_same_place() -> None:
    assert not places_distinct("Kyiv", "Kiev, Ukraine")
    assert not places_distinct("Bombay", "Mumbai, India")
    c = claim(asserts_recent=False, claimed_place="Kyiv", supporting_quotes=["shelling in Kyiv right now"])
    v = run([src(u, original_place="Kiev, Ukraine") for u in TWO], c, places_conflict=True)
    assert not v.write


def test_backing_sources_must_agree_on_place() -> None:
    c = claim(asserts_recent=False, claimed_place="Lviv")
    v = run([src(TWO[0], original_place="Kharkiv"), src(TWO[1], original_place="Odesa")], c, places_conflict=True)
    assert not v.write


def test_abstains_without_pixel_match() -> None:
    v = run([src(u, match=MatchGrade.none, matched_frames=[]) for u in TWO])
    assert not v.write and "no_pixel_match" in v.abstain_reasons


def test_visual_only_matches_never_count_for_anything() -> None:
    xs = [f"https://x.com/u{i}/status/60000000000000000{i}" for i in range(2)]
    v = run([src(u, match=MatchGrade.visual, matched_frames=[], date_proof=DateProof.snowflake) for u in xs])
    assert not v.write and "no_pixel_match" in v.abstain_reasons
    assert v.original_date is None and v.supporting_urls == []
    v = run([src(TWO[0]), src(xs[0], match=MatchGrade.visual, date_proof=DateProof.snowflake)])
    assert not v.write and v.independent_sources == 1


def test_metadata_dates_never_prove_anything() -> None:
    v = run([src(u, date_proof=DateProof.metadata) for u in TWO])
    assert not v.write and "earlier_date_unproven" in v.abstain_reasons


def test_requester_only_sources_do_not_count() -> None:
    v = run([src(u, found_by=["requester"]) for u in TWO])
    assert not v.write and "only_requester_suggested_sources" in v.abstain_reasons
    v = run([src(u, found_by=["requester", "search"]) for u in TWO])
    assert v.write, v.abstain_reasons


def test_abstains_when_original_not_clearly_earlier() -> None:
    recent = POST_TIME - timedelta(days=40)
    v = run([src(u, earliest_evidence_at=recent) for u in TWO])
    assert not v.write and "earlier_date_unproven" in v.abstain_reasons


def test_abstains_when_a_source_supports_the_post() -> None:
    v = run([src(TWO[0]), src(TWO[1], supports_post_claim=True)])
    assert not v.write and "source_supports_post" in v.abstain_reasons


def test_one_source_is_not_enough_unless_authoritative() -> None:
    v = run([src(TWO[0])])
    assert not v.write and "too_few_independent_sources" in v.abstain_reasons
    v = run([src("https://agency.example/x", author_is_original_publisher=True)])
    assert v.write, v.abstain_reasons
    assert v.authoritative_source == "https://agency.example/x"
    v = run([src("https://agency.example/x", author_is_original_publisher=True, match=MatchGrade.near)])
    assert not v.write


def test_independence_counting() -> None:
    assert run([src("https://www.a.example/x"), src("https://m.a.example/y")]).independent_sources == 1
    same_post = [src(f"https://x.com/{h}/status/600000000000000001") for h in ("a", "b", "i")]
    assert len(independent_groups(same_post)) == 1
    wrapped = [src("https://news.example/a"), src("https://web.archive.org/web/2019/https://news.example/a")]
    assert len(independent_groups(wrapped)) == 1
    body = "Heavy rain flooded the streets of Santiago on Saturday as rivers burst their banks. " * 10
    syndicated = [src("https://one.example/a", text_excerpt=body), src("https://two.example/b", text_excerpt=body)]
    assert len(independent_groups(syndicated)) == 1


def test_video_needs_two_matched_frames_and_all_media_covered() -> None:
    video = {"7_1": ("video", 6)}
    one = [src(u, matched_frames=["7_1:3"]) for u in TWO]
    v = run(one, media=video)
    assert not v.write and any(r.startswith("too_few_video_frames_matched") for r in v.abstain_reasons)
    two = [src(TWO[0], matched_frames=["7_1:3"]), src(TWO[1], matched_frames=["7_1:4"])]
    assert run(two, media=video).write
    multi = {"3_1": ("photo", 1), "3_2": ("photo", 1)}
    v = run([src(u) for u in TWO], media=multi)
    assert not v.write and "media_not_matched:3_2" in v.abstain_reasons


def test_claim_must_be_quoted_from_post() -> None:
    checked = verify_claim_quotes(claim(supporting_quotes=["the government staged this flood"]), POST_TEXT)
    assert not checked.checkable
    assert not verify_claim_quotes(claim(supporting_quotes=["in"]), POST_TEXT).checkable
    v = run([src(u) for u in TWO], checked)
    assert not v.write and "claim_not_checkable" in v.abstain_reasons


def test_recency_needs_a_cue_inside_a_quote_and_no_archival_wording() -> None:
    c = verify_claim_quotes(claim(supporting_quotes=["flood in Valencia"]), "Flood in Valencia, live coverage now")
    assert c.asserts_recent is False
    c = verify_claim_quotes(claim(), "BREAKING: massive flood in Valencia right now (file photo)")
    assert c.asserts_recent is False
    assert verify_claim_quotes(claim(), POST_TEXT).asserts_recent is True


def test_year_logic() -> None:
    assert claimed_years("since 2015") == []
    assert claimed_years("between 2014-2016") == []
    assert claimed_years("floods in 2024") == [2024]
    c = claim(asserts_recent=False, claimed_place="", claimed_date_text="2019")
    assert not time_contradicts(c, OLD, 180)
    assert not run([src(u) for u in TWO], c).write
    c2024 = claim(asserts_recent=False, claimed_date_text="in 2024")
    assert not time_contradicts(c2024, datetime(2023, 12, 31, 23, 30, tzinfo=UTC), 180)
    assert time_contradicts(c2024, datetime(2023, 3, 1, tzinfo=UTC), 180)


def test_fiction_and_ai_contradictions_need_source_statements() -> None:
    c = claim(asserts_recent=False, claimed_place="", claims_real_footage=True)
    assert not run([src(u) for u in TWO], c).write
    v = run([src(u, states_game_or_film=True) for u in TWO], c)
    assert v.write and v.contradiction.value == "fiction"
    c2 = claim(asserts_recent=False, claimed_place="", claims_authentic_photo=True)
    v = run([src(u, states_ai_generated=True) for u in TWO], c2)
    assert v.write and v.contradiction.value == "ai_generated"


def test_disallowed_contradiction_types_abstain() -> None:
    assert not run([src(u) for u in TWO], gate=GateConfig(allow_contradictions=["place"])).write


def test_confidence_threshold() -> None:
    v = run([src(u, match=MatchGrade.near) for u in TWO], gate=GateConfig(min_confidence=0.99))
    assert not v.write and any(r.startswith("low_confidence") for r in v.abstain_reasons)


def test_helpers() -> None:
    assert quote_in("Flood  in VALENCIA", "massive flood in Valencia right now")
    assert not quote_in("ab", "abc")
    assert not quote_in("the", "the flood", min_words=4)
    assert places_distinct("Gaza", "Aleppo, Syria")
    assert not places_distinct("Brooklyn", "Brooklyn, New York")
