from __future__ import annotations

from typing import Any

from mcnw.eval.dataset import NoteRow, build_labels, subtype
from mcnw.eval.replay import score


def n(nid: str, tid: str, cls: str, summary: str, ms: int = 1_720_000_000_000) -> NoteRow:
    return NoteRow(
        note_id=nid,
        tweet_id=tid,
        created_ms=ms,
        classification=cls,
        is_media_note=False,
        manipulated_media=False,
        outdated=False,
        subtype=subtype(summary),
        summary=summary,
    )


MIS = "MISINFORMED_OR_POTENTIALLY_MISLEADING"


def test_subtype_classification() -> None:
    assert subtype("This video is from 2019 in Chile, not Valencia. https://a.example") == "time"
    assert subtype("This video is game footage from Arma 3. https://a.example") == "fiction"
    assert subtype("This image is AI-generated, created with Midjourney https://a.example") == "ai_generated"
    assert subtype("The photo was taken in Aleppo, Syria. https://a.example") == "place"
    assert subtype("The senator voted against the bill in 2019. https://a.example") is None


def test_build_labels_positive_and_negative_rules() -> None:
    notes = [
        n("1", "t1", MIS, "This video is from 2019 in Chile https://a.example"),
        n("2", "t2", "NOT_MISLEADING", "This photo is authentic and current, taken today https://b.example"),
        n("3", "t3", MIS, "This video is old, from 2015 https://c.example"),
        n("4", "t3", MIS, "Video was filmed in 2016 https://d.example"),
        n("5", "t4", MIS, "This photo is from 2012 https://e.example"),  # helpful note on other topic below
        n("6", "t4", MIS, "Different claim about a budget figure in 2024 photo op https://f.example"),
    ]
    status = {
        "1": {"current": "CURRENTLY_RATED_HELPFUL"},
        "2": {"current": "CURRENTLY_RATED_HELPFUL"},
        "3": {"current": "CURRENTLY_RATED_NOT_HELPFUL"},
        "4": {"current": "CURRENTLY_RATED_NOT_HELPFUL"},
        "5": {"current": "NEEDS_MORE_RATINGS"},
        "6": {"current": "CURRENTLY_RATED_HELPFUL"},
    }
    labels = {r["tweet_id"]: r for r in build_labels(notes, status, per_label=10)}
    assert labels["t1"]["label"] == "misleading_media" and labels["t1"]["years_in_note"] == ["2019"]
    assert labels["t2"]["label"] == "not_misleading" and labels["t2"]["basis"] == "helpful_not_misleading_note"
    assert labels["t3"]["label"] == "not_misleading" and labels["t3"]["basis"] == "origin_claims_rated_not_helpful"
    # t4: a helpful note about something other than media origin: neither a clean positive nor negative.
    assert "t4" not in labels


def _r(label: str, decision: str, years: list[str], note: str | None, od: str = "") -> dict[str, Any]:
    return {
        "label": {"label": label, "tweet_id": "x", "years_in_note": years, "urls_in_note": ["https://a.example/1"]},
        "decision": decision,
        "note": note,
        "verdict": {"original_date": od, "sources": []},
        "cost_usd": 0.01,
    }


def test_score_precision_recall() -> None:
    results = [
        _r("misleading_media", "write", ["2019"], "From 2019 https://a.example/2", "2019-03-02"),  # TP
        _r("misleading_media", "write", ["2015"], "From 2019 https://z.example/2", "2019-03-02"),  # FP (wrong year)
        _r("misleading_media", "abstain", ["2018"], None),
        _r("not_misleading", "write", [], "From 2019 https://a.example/2", "2019-01-01"),  # FP
        _r("not_misleading", "abstain", [], None),
        {"label": {"label": "not_misleading"}, "decision": "unavailable"},
    ]
    s = score(results)["summary"]
    assert s["true_positives"] == 1 and s["false_positives"] == 2
    assert s["precision"] == round(1 / 3, 4) and s["recall"] == round(1 / 3, 4)
    assert s["abstain_rate"] == 0.4 and s["posts_scored"] == 5
    assert s["source_quality"]["notes_citing_a_domain_the_helpful_note_cited"] == 2
