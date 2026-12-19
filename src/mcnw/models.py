"""Data models shared across the pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Media(BaseModel):
    model_config = ConfigDict(extra="ignore")

    media_key: str
    media_type: str  # photo | video | animated_gif
    url: str | None = None
    preview_image_url: str | None = None
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    alt_text: str | None = None
    variants: list[dict[str, object]] = Field(default_factory=list)


class Post(BaseModel):
    post_id: str
    author_id: str | None = None
    created_at: datetime
    text: str
    lang: str | None = None
    possibly_sensitive: bool = False
    media: list[Media] = Field(default_factory=list)


class SuggestedSource(BaseModel):
    url: str
    count: int = 1


class PostWithContext(BaseModel):
    post: Post
    quoted_post: Post | None = None
    in_reply_to_post: Post | None = None
    suggested_sources: list[SuggestedSource] = Field(default_factory=list)
    request_explanations: list[str] = Field(default_factory=list)
    has_shown_media_note: bool = False


class MatchGrade(StrEnum):
    exact = "exact"
    near = "near"
    visual = "visual"  # model looked at both and said same; never sufficient alone
    none = "none"


class DateProof(StrEnum):
    snowflake = "snowflake"  # X post (verified to carry the media) whose id encodes its time
    archived = "archived"  # Wayback Machine copy of the image, re-hashed and matched by us
    metadata = "metadata"  # page metadata only: never enough to write
    none = "none"


class FrameHash(BaseModel):
    media_key: str
    frame: int  # 0 for photos, keyframe index for video
    variant: str  # full | center80 | trimmed
    phash: str
    dhash: str


class MediaEvidence(BaseModel):
    media_key: str
    media_type: str
    ok: bool
    error: str | None = None
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    frames: int = 0
    hashes: list[FrameHash] = Field(default_factory=list)
    ocr_text: str = ""
    frame_sha256: list[str] = Field(default_factory=list)


class VisualCues(BaseModel):
    """What Grok vision reports. Every field is a cue, never a verdict."""

    summary: str = ""
    landmarks: list[str] = Field(default_factory=list)
    visible_text: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    weather_season: list[str] = Field(default_factory=list)
    uniforms_insignia: list[str] = Field(default_factory=list)
    game_or_render_ui: list[str] = Field(default_factory=list)
    ai_generation_signs: list[str] = Field(default_factory=list)
    distinctive_details: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)


class PostClaim(BaseModel):
    """What the post asserts about its media."""

    media_kind: str = "photo"  # photo | video
    asserts_recent: bool = False
    claimed_date_text: str = ""
    claimed_place: str = ""
    claimed_event: str = ""
    claims_real_footage: bool = False
    claims_authentic_photo: bool = False
    supporting_quotes: list[str] = Field(default_factory=list)
    checkable: bool = False


class SourceImage(BaseModel):
    url: str
    phash: str
    dhash: str
    first_archived: datetime | None = None


class SourceRecord(BaseModel):
    """One candidate original, fetched and parsed by our own code."""

    url: str
    final_url: str = ""
    domain: str = ""
    kind: str = "web"  # web | x_post | youtube
    fetched: bool = False
    fetch_error: str | None = None
    title: str = ""
    published_at: datetime | None = None
    date_candidates: list[str] = Field(default_factory=list)
    date_proof: DateProof = DateProof.none
    page_first_archived: datetime | None = None
    images: list[SourceImage] = Field(default_factory=list)
    text_excerpt: str = ""
    match: MatchGrade = MatchGrade.none
    # "media_key:frame" for every post frame this source's images matched by pixels.
    matched_frames: list[str] = Field(default_factory=list)
    found_by: list[str] = Field(default_factory=list)  # search | reverse | requester
    x_author: str | None = None  # verified through the X API, when available
    proof_detail: str = ""  # how earliest_evidence_at was proven (archive snapshot URL, post id)
    best_phash_distance: int | None = None
    best_dhash_distance: int | None = None
    matched_image_url: str | None = None
    earliest_evidence_at: datetime | None = None
    # Filled by the context extraction step, each checked against text_excerpt.
    original_place: str = ""
    original_context: str = ""
    original_date_text: str = ""
    states_ai_generated: bool = False
    states_game_or_film: bool = False
    supports_post_claim: bool = False
    author_is_original_publisher: bool = False
    place_conflicts_with_post: bool = False


class ContradictionType(StrEnum):
    time = "time"
    place = "place"
    fiction = "fiction"  # game footage or film scene shown as real
    ai_generated = "ai_generated"
    none = "none"


class Verdict(BaseModel):
    post_id: str
    claim: PostClaim
    match: MatchGrade
    original_date: datetime | None = None
    original_place: str = ""
    original_context: str = ""
    sources: list[SourceRecord] = Field(default_factory=list)
    supporting_urls: list[str] = Field(default_factory=list)
    contradiction: ContradictionType = ContradictionType.none
    contradicts: bool = False
    independent_sources: int = 0
    authoritative_source: str | None = None
    confidence: float = 0.0
    write: bool = False
    abstain_reasons: list[str] = Field(default_factory=list)


class Decision(StrEnum):
    write = "write"
    abstain = "abstain"
    skip = "skip"  # not in scope (no media, not English, sensitive, ...)
    error = "error"


class DraftNote(BaseModel):
    post_id: str
    text: str
    urls: list[str]
    misleading_tags: list[str]
    checks: dict[str, str] = Field(default_factory=dict)
    claim_opinion_score: float | None = None


class PostOutcome(BaseModel):
    post_id: str
    decision: Decision
    reasons: list[str] = Field(default_factory=list)
    verdict: Verdict | None = None
    note: DraftNote | None = None
    cost_usd: float = 0.0
    submitted: bool = False
    submission_mode: str = "dry_run"
    note_id: str | None = None
