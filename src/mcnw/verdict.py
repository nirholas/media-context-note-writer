"""The deterministic write-or-abstain gate.

A model never decides to write. Models only supply facts (what the post claims, what a
page says), each tied to an exact quote that code has checked. This module turns those
facts plus our own measurements (hash distances, archived copies, post ids) into a
:class:`~mcnw.models.Verdict`.

A **supporting source** is one that

* matches the post's media by perceptual hash (exact or near; a model's "looks the
  same" never counts),
* has a *proven* date at least ``min_gap_days`` before the post: an X post id (for an X
  post whose media we fetched and matched) or a Wayback Machine copy of the image,
  captured before the cutoff, whose bytes we re-hashed and matched. Page metadata alone
  never proves a date,
* was found by search or reverse image search (a requester-suggested link alone is a
  lead, not evidence).

Write only when ALL hold:

1. the post makes a checkable claim, backed by an exact quote from the post text;
2. every one of the post's media items is matched by a supporting source, and for a
   video at least two different keyframes are matched;
3. the claim clearly contradicts the original (time, place, game/film or AI-generated),
   with the contradicting fact quoted from a supporting source;
4. no matched source supports the post's own framing, and supporting sources agree;
5. at least ``min_independent_sources`` independent supporting sources, or one
   authoritative source (the original publisher, an exact match, the earliest found);
6. the computed confidence is at least ``min_confidence``.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime, timedelta

from mcnw.config import GateConfig
from mcnw.evidence.pages import source_identity
from mcnw.models import (
    ContradictionType,
    DateProof,
    MatchGrade,
    PostClaim,
    SourceRecord,
    Verdict,
)

MATCH_SCORE = {MatchGrade.exact: 1.0, MatchGrade.near: 0.9, MatchGrade.visual: 0.0, MatchGrade.none: 0.0}
PROOF_SCORE = {DateProof.snowflake: 1.0, DateProof.archived: 0.95, DateProof.metadata: 0.0, DateProof.none: 0.0}

RECENCY_CUES = re.compile(
    r"(?i)\b(today|tonight|now|right now|just now|this (morning|afternoon|evening|week|weekend)|"
    r"breaking|happening|currently|live|yesterday|moments? ago|minutes ago|hours ago|just in|"
    r"developing|as we speak)\b|\bjust\s+\w+ed\b"
)
# The post itself says the media is old: no time contradiction is possible.
ARCHIVAL_CUES = re.compile(
    r"(?i)\b(file (photo|image|footage)|archive(d|al)? (photo|image|footage|video)|throwback|#tbt|"
    r"years? ago|anniversary|remember (when|this)|flashback|back in (19|20)\d\d|"
    r"(photo|picture|image|video|footage|clip) from (19|20)\d\d|on this day)\b"
)
# Common alternative names for the same place; both sides are normalised to the first.
PLACE_ALIASES = {
    "kiev": "kyiv",
    "bombay": "mumbai",
    "calcutta": "kolkata",
    "madras": "chennai",
    "peking": "beijing",
    "burma": "myanmar",
    "rangoon": "yangon",
    "czech republic": "czechia",
    "turkiye": "turkey",
    "türkiye": "turkey",
    "ivory coast": "cote d'ivoire",
    "côte d'ivoire": "cote d'ivoire",
    "holland": "netherlands",
    "the netherlands": "netherlands",
    "kharkov": "kharkiv",
    "odessa": "odesa",
    "lvov": "lviv",
    "nyc": "new york",
    "new york city": "new york",
    "la": "los angeles",
    "usa": "united states",
    "us": "united states",
    "u.s.": "united states",
    "uk": "united kingdom",
    "britain": "united kingdom",
    "great britain": "united kingdom",
    "england": "united kingdom",
    "gaza strip": "gaza",
    "uae": "united arab emirates",
    "drc": "congo",
    "dr congo": "congo",
    "democratic republic of the congo": "congo",
    "swaziland": "eswatini",
    "east timor": "timor-leste",
    "cape verde": "cabo verde",
    "macedonia": "north macedonia",
    "saigon": "ho chi minh city",
    "persia": "iran",
    "ceylon": "sri lanka",
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip()


def quote_in(quote: str, text: str, min_words: int = 1, min_chars: int = 3) -> bool:
    """Exact-quote check, tolerant only of case, whitespace and curly quotes."""
    q = _norm(quote)
    if len(q) < min_chars or len(q.split()) < min_words:
        return False
    return q in _norm(text)


def place_in_post(place: str, post_text: str) -> bool:
    """The claimed place is the post's own words: the whole string, or every
    comma-separated part of it, occurs in the post. Live, the model writes "near
    Grindavik, Iceland" for a post saying "in Iceland right now near Grindavik"; each part
    is the post's, nothing is added."""
    if quote_in(place, post_text):
        return True
    parts = [p.strip() for p in place.split(",") if p.strip()]
    return len(parts) > 1 and all(quote_in(p, post_text) and re.search(r"\w", p) for p in parts)


def verify_claim_quotes(claim: PostClaim, post_text: str) -> PostClaim:
    """Keep only quotes that really occur in the post (two words or more); a claim with
    none is not checkable."""
    good = [q for q in claim.supporting_quotes if quote_in(q, post_text, min_words=2, min_chars=6)]
    claim = claim.model_copy(update={"supporting_quotes": good})
    if not good:
        claim = claim.model_copy(update={"checkable": False})
    if claim.claimed_place and not place_in_post(claim.claimed_place, post_text):
        claim = claim.model_copy(update={"claimed_place": ""})
    if claim.claimed_date_text and not quote_in(claim.claimed_date_text, post_text):
        claim = claim.model_copy(update={"claimed_date_text": ""})
    # A recency claim must be in the post's own words, inside a quote the model tied to
    # the media, and the post must not itself say the media is old.
    recent_quote = any(RECENCY_CUES.search(q) for q in good)
    if claim.asserts_recent and (not recent_quote or ARCHIVAL_CUES.search(post_text or "")):
        claim = claim.model_copy(update={"asserts_recent": False})
    if ARCHIVAL_CUES.search(post_text or ""):
        claim = claim.model_copy(update={"claimed_date_text": ""})
    return claim


def _canon_place(p: str) -> str:
    n = _norm(p).strip(" .,")
    parts = [x.strip() for x in n.split(",") if x.strip()]
    parts = [PLACE_ALIASES.get(x, x) for x in parts]
    return ", ".join(parts)


def places_distinct(a: str, b: str) -> bool:
    """True when neither place name (after alias normalisation) contains the other.
    Only a necessary condition: the model's per-source conflict flag must agree."""
    na, nb = _canon_place(a), _canon_place(b)
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return False
    sa, sb = set(na.split(", ")), set(nb.split(", "))
    return not (sa & sb)


def places_agree(a: str, b: str) -> bool:
    return bool(a and b) and not places_distinct(a, b)


def claimed_years(text: str) -> list[int]:
    """Years the post places the media in. Years after "since/from/after/before/until"
    and in ranges are ignored: they do not date the media."""
    out = []
    for m in re.finditer(r"\b((?:19|20)\d\d)\b", text or ""):
        before = (text or "")[max(0, m.start() - 12) : m.start()].lower()
        after = (text or "")[m.end() : m.end() + 3]
        if re.search(r"(since|from|after|before|until|till|between|by|-|–)\s*$", before):
            continue
        if re.match(r"\s*[-–]\s*\d", after):
            continue
        out.append(int(m.group(1)))
    return out


def time_contradicts(claim: PostClaim, original: datetime, min_gap_days: int) -> bool:
    """The post places the media later than it demonstrably existed.

    A stated year wins: "flooding in 2019" on a photo proven to exist in 2019 is no
    contradiction. The original must predate 1 January of the claimed year by the full
    gap, so time zones and year boundaries cannot create a contradiction. Without a year,
    only an explicit, quoted claim of recency counts.
    """
    years = claimed_years(claim.claimed_date_text)
    if years:
        start = datetime(min(years), 1, 1, tzinfo=UTC)
        return original <= start - timedelta(days=min_gap_days)
    return claim.asserts_recent


def _pixel(src: SourceRecord) -> bool:
    return src.match in (MatchGrade.exact, MatchGrade.near)


def _shingles(text: str) -> set[str]:
    words = re.findall(r"\w+", _norm(text))[:1500]
    return {" ".join(words[i : i + 5]) for i in range(max(0, len(words) - 4))}


def independent_groups(sources: list[SourceRecord]) -> list[list[SourceRecord]]:
    """Group sources that are not independent: same identity (domain, X author), or
    syndicated copies of the same text (5-word shingle Jaccard >= 0.5)."""
    groups: list[tuple[set[str], set[str], list[SourceRecord]]] = []
    for s in sources:
        ident = source_identity(s.final_url or s.url, s.x_author)
        sh = _shingles(s.text_excerpt) if len(s.text_excerpt) > 400 else set()
        for ids, shs, members in groups:
            same_text = bool(sh and shs) and len(sh & shs) / max(1, len(sh | shs)) >= 0.5
            if ident in ids or same_text:
                ids.add(ident)
                shs |= sh
                members.append(s)
                break
        else:
            groups.append(({ident}, set(sh), [s]))
    return [m for _, _, m in groups]


def coverage_ok(post_media: dict[str, tuple[str, int]], support: list[SourceRecord]) -> tuple[bool, str]:
    """Every post media item matched by proven bytes. A video with 2+ hashed keyframes
    needs two different keyframes each matched by an image that does not also match the
    other (a single still resembling two frames, or copies of it, is one piece of
    evidence). The poster frame (id -1) never counts as a keyframe. ``matched_frames``
    entries are "media:frame" or "media:frame|image_url"."""
    by_frame: dict[str, dict[str, set[str]]] = {}
    for s in support:
        for n, entry in enumerate(s.matched_frames):
            fid, _, img = entry.partition("|")
            key, _, frame = fid.rpartition(":")
            by_frame.setdefault(key, {}).setdefault(frame, set()).add(img or f"{s.url}#{n}")
    for key, (mtype, n_frames) in post_media.items():
        frames = by_frame.get(key, {})
        if not frames:
            return False, f"media_not_matched:{key}"
        if mtype in ("video", "animated_gif") and n_frames >= 2:
            keyframes = {f: imgs for f, imgs in frames.items() if f != "-1"}
            distinct = any(
                (keyframes[a] - keyframes[b]) and (keyframes[b] - keyframes[a])
                for a in keyframes
                for b in keyframes
                if a < b
            )
            if not distinct:
                return False, f"too_few_video_frames_matched:{key}"
    return True, ""


def decide(
    *,
    post_id: str,
    post_time: datetime,
    claim: PostClaim,
    sources: list[SourceRecord],
    places_conflict: bool,
    gate: GateConfig,
    post_media: dict[str, tuple[str, int]] | None = None,
) -> Verdict:
    """``places_conflict`` is the model's overall flag; each source also carries its own
    ``place_conflicts_with_post``. ``post_media`` maps media_key -> (type, hashed frames)."""
    reasons: list[str] = []
    matched = [s for s in sources if _pixel(s)]
    best_match = (
        MatchGrade.exact
        if any(s.match is MatchGrade.exact for s in matched)
        else (MatchGrade.near if matched else MatchGrade.none)
    )
    verdict = Verdict(post_id=post_id, claim=claim, match=best_match, sources=sources)

    if not claim.checkable or not claim.supporting_quotes:
        reasons.append("claim_not_checkable")
    if not matched:
        reasons.append("no_pixel_match")
    if any(s.supports_post_claim for s in sources if s.match is not MatchGrade.none):
        reasons.append("source_supports_post")

    cutoff = post_time - timedelta(days=gate.min_gap_days)
    proven = [
        s
        for s in matched
        if s.date_proof in (DateProof.snowflake, DateProof.archived)
        and s.earliest_evidence_at is not None
        and s.earliest_evidence_at <= cutoff
    ]
    evidence = [s for s in proven if set(s.found_by) - {"requester"}]
    if matched and not proven:
        reasons.append("earlier_date_unproven")
    elif proven and not evidence:
        reasons.append("only_requester_suggested_sources")
    earliest_src = min(evidence, key=lambda s: s.earliest_evidence_at or post_time, default=None)
    if earliest_src is not None:
        verdict.original_date = earliest_src.earliest_evidence_at

    # Contradiction, with the contradicting fact quoted by each backing source.
    allowed = set(gate.allow_contradictions)
    contradiction = ContradictionType.none
    backing: list[SourceRecord] = []
    if claim.claims_real_footage and "fiction" in allowed:
        backing = [s for s in evidence if s.states_game_or_film]
        if backing:
            contradiction = ContradictionType.fiction
    if contradiction is ContradictionType.none and claim.claims_authentic_photo and "ai_generated" in allowed:
        backing = [s for s in evidence if s.states_ai_generated]
        if backing:
            contradiction = ContradictionType.ai_generated
    if contradiction is ContradictionType.none and claim.claimed_place and "place" in allowed and places_conflict:
        backing = [
            s
            for s in evidence
            if s.original_place
            and s.place_conflicts_with_post
            and places_distinct(claim.claimed_place, s.original_place)
        ]
        # Any matched source that names the post's own place, or backing sources that
        # disagree with each other, make the place contradiction unclear.
        names_post_place = any(
            s.original_place and places_agree(s.original_place, claim.claimed_place) for s in matched
        )
        disagree = any(not places_agree(a.original_place, b.original_place) for a in backing for b in backing)
        if backing and not names_post_place and not disagree:
            contradiction = ContradictionType.place
        else:
            backing = []
    if (
        contradiction is ContradictionType.none
        and "time" in allowed
        and earliest_src is not None
        and time_contradicts(claim, earliest_src.earliest_evidence_at or post_time, gate.min_gap_days)
    ):
        backing = list(evidence)
        contradiction = ContradictionType.time
    verdict.contradiction = contradiction
    verdict.contradicts = contradiction is not ContradictionType.none
    if not verdict.contradicts:
        reasons.append("no_clear_contradiction")

    # Coverage of every post media item by the backing sources.
    if backing and post_media:
        ok, why = coverage_ok(post_media, backing)
        if not ok:
            reasons.append(why)

    # Independence.
    groups = independent_groups(backing)
    verdict.independent_sources = len(groups)
    authoritative = None
    if (
        earliest_src is not None
        and earliest_src in backing
        and earliest_src.match is MatchGrade.exact
        and earliest_src.author_is_original_publisher
    ):
        authoritative = earliest_src
    verdict.authoritative_source = (authoritative.final_url or authoritative.url) if authoritative else None
    if len(groups) >= gate.min_independent_sources:
        source_score = 1.0
    elif authoritative is not None:
        source_score = 0.9
    else:
        source_score = 0.0
        if backing:
            reasons.append("too_few_independent_sources")

    # Cite one source per independent group: earliest proven first.
    reps = sorted(
        (min(g, key=lambda s: s.earliest_evidence_at or post_time) for g in groups),
        key=lambda s: s.earliest_evidence_at or post_time,
    )
    if authoritative is not None and authoritative not in reps:
        reps.insert(0, authoritative)
    verdict.supporting_urls = [s.final_url or s.url for s in reps][:2]
    if backing:
        verdict.original_place = next((s.original_place for s in reps if s.original_place), "")
        verdict.original_context = next((s.original_context for s in reps if s.original_context), "")

    gap_days = (post_time - verdict.original_date).days if verdict.original_date else 0
    gap_score = 1.0 if gap_days >= 365 else (0.9 if gap_days >= gate.min_gap_days else 0.0)
    match_score = max((MATCH_SCORE[s.match] for s in backing), default=0.0)
    date_score = max((PROOF_SCORE[s.date_proof] for s in backing), default=0.0)
    claim_score = 1.0 if claim.checkable and claim.supporting_quotes else 0.0
    verdict.confidence = round(min(match_score, date_score, gap_score, source_score, claim_score), 3)
    if verdict.confidence < gate.min_confidence:
        reasons.append(f"low_confidence:{verdict.confidence}")

    verdict.abstain_reasons = sorted(set(reasons))
    verdict.write = not verdict.abstain_reasons
    return verdict
