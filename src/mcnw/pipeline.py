"""Per-post pipeline: media -> cues and claim -> origin search -> source verification
-> context -> deterministic verdict -> draft -> checks -> strict verifier."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from mcnw.config import Settings
from mcnw.draft.checks import check_note, content_words, note_urls, word_stem
from mcnw.evidence.pages import x_post_ref
from mcnw.evidence.reverse import NoReverseSearch, ReverseImageSearch
from mcnw.evidence.sources import SourceVerifier
from mcnw.grok import prompts
from mcnw.grok.client import (
    FixtureMissing,
    GrokClient,
    GrokError,
    image_part,
    text_part,
    web_search_tool,
    x_search_tool,
)
from mcnw.media.image import to_jpeg
from mcnw.media.process import ProcessedMedia, process_media
from mcnw.models import (
    ContradictionType,
    DateProof,
    Decision,
    DraftNote,
    MatchGrade,
    PostClaim,
    PostOutcome,
    PostWithContext,
    SourceRecord,
    Verdict,
    VisualCues,
)
from mcnw.ops.guards import BudgetExceeded
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS
from mcnw.safety.net import PUBLIC_WEB_POLICY, FetchError, SafeFetcher
from mcnw.safety.text import clean, fence, looks_like_injection
from mcnw.verdict import decide, quote_in, verify_claim_quotes

logger = logging.getLogger("mcnw.pipeline")

TAGS = {
    ContradictionType.time: ["outdated_information", "missing_important_context"],
    ContradictionType.place: ["missing_important_context", "factual_error"],
    ContradictionType.fiction: ["missing_important_context", "factual_error"],
    ContradictionType.ai_generated: ["manipulated_media"],
}
MAX_SOURCE_BLOCK = 8000
MIN_QUOTE_WORDS = 4

AI_STATEMENT = re.compile(
    r"(?i)\b(ai[- ]generated|generated (by|with|using) (ai|artificial intelligence)|created (by|with|using) "
    r"(ai|artificial intelligence)|made (by|with|using) (ai|artificial intelligence)|midjourney|dall.?e|"
    r"stable diffusion|sora|synthetic image|text-to-image|image generator)\b"
)
FICTION_STATEMENT = re.compile(
    r"(?i)\b(video ?game|game ?play|in-game|game footage|arma ?(3|iii)|war thunder|dcs world|simulator|"
    r"flight sim|movie|film|scene from|cgi|trailer|tv (show|series)|animation|animated|music video)\b"
)
PUBLISHER_STATEMENT = re.compile(
    r"(?i)((photo|photograph|picture|image|video|footage)\s*(by|:|credit)|©|copyright|courtesy of|"
    r"(filmed|taken|shot|captured|recorded) by|our (photographer|reporter|correspondent|camera)|"
    r"(i|we) (took|filmed|shot|captured|recorded))"
)
NEGATION = re.compile(
    r"(?i)\b(not|no|never|isn't|wasn't|aren't|weren't|n't|neither|nor|false(ly)?|debunk\w*|"
    r"denied|denies|rather than|instead of|without)\b"
)


def source_body(src: SourceRecord) -> str:
    """Page text a quote may come from: title and visible body only. Never our own
    header lines, never hidden text (the parser drops it)."""
    return f"{src.title}\n{src.text_excerpt[:MAX_SOURCE_BLOCK]}"


def verified_header(src: SourceRecord) -> str:
    """Facts our code proved about a source, phrased for the model and the checks."""
    lines = [f"URL: {src.final_url or src.url}"]
    if src.date_proof is DateProof.archived and src.earliest_evidence_at:
        d = src.earliest_evidence_at
        lines.append(
            f"PROVEN ONLINE BY: {d:%Y-%m-%d} ({d:%d %B %Y}) (the Wayback Machine holds a copy of the matching image "
            "from that date, checked by software)"
        )
    if src.date_proof is DateProof.snowflake and src.earliest_evidence_at:
        d = src.earliest_evidence_at
        lines.append(f"POSTED ON X: {d:%Y-%m-%d} ({d:%d %B %Y}) (post id; media matched by software)")
    return "\n".join(lines)


def source_block(src: SourceRecord) -> str:
    """What a model sees for one source. Page metadata dates are labelled unverified."""
    lines = [verified_header(src)]
    if src.published_at and src.date_proof is not DateProof.snowflake:
        lines.append(f"PAGE METADATA DATE (unverified, set by the page itself): {src.published_at:%Y-%m-%d}")
    lines.append(f"TITLE: {src.title}")
    lines.append("TEXT:")
    lines.append(src.text_excerpt[:MAX_SOURCE_BLOCK])
    return "\n".join(lines)


def fact_corpus(src: SourceRecord) -> str:
    """Where every fact in a note must be found: proven header facts plus visible text.
    The unverified metadata line and the URL are excluded."""
    header = "\n".join(line for line in verified_header(src).splitlines() if not line.startswith("URL:"))
    return f"{header}\n{source_body(src)}"


def citation_key(url: str) -> str:
    """Identity of a URL for matching a model's candidate against the search tools'
    citations. X posts are identified by post id (the API cites them as
    ``x.com/i/status/<id>`` while the model usually writes ``x.com/<handle>/status/<id>``);
    other URLs by host without ``www.``, path without a trailing slash, and query.
    Scheme and fragment are ignored."""
    ref = x_post_ref(url.strip())
    if ref:
        return f"x:{ref[1]}"
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    return f"{host}{path}?{parts.query}" if parts.query else f"{host}{path}"


def _ok_quote(quote: str, src: SourceRecord) -> bool:
    return quote_in(quote, source_body(src), min_words=MIN_QUOTE_WORDS, min_chars=15)


def _value_in_quote(value: str, quote: str) -> bool:
    return bool(value) and quote_in(value, quote)


def _statement_holds(quote: str, pattern: re.Pattern[str]) -> bool:
    """The quote states the fact (pattern) and is not negated near it."""
    m = pattern.search(quote or "")
    if not m:
        return False
    window = quote[max(0, m.start() - 40) : m.end() + 20]
    return not NEGATION.search(window)


@dataclass
class Services:
    settings: Settings
    fetcher: SafeFetcher
    verifier: SourceVerifier
    grok: GrokClient | None
    reverse: ReverseImageSearch
    evaluate_note: Callable[[str, str], float] | None = None


class Pipeline:
    def __init__(self, services: Services) -> None:
        self.s = services
        self.cfg = services.settings

    # ------------------------------------------------------------------ helpers
    def _abstain(
        self,
        pwc: PostWithContext,
        reasons: list[str],
        verdict: Verdict | None = None,
        decision: Decision = Decision.abstain,
    ) -> PostOutcome:
        METRICS.inc("posts_total", decision=decision.value)
        for r in reasons:
            METRICS.inc("abstain_reasons_total", reason=r.split(":")[0])
        return PostOutcome(
            post_id=pwc.post.post_id, decision=decision, reasons=reasons, verdict=verdict, cost_usd=self._cost(pwc)
        )

    def _cost(self, pwc: PostWithContext) -> float:
        if self.s.grok is None:
            return 0.0
        return round(self.s.grok.post_spend.get(pwc.post.post_id, 0.0), 6)

    # ------------------------------------------------------------------ stages
    def media_stage(self, pwc: PostWithContext) -> list[ProcessedMedia]:
        items = pwc.post.media[: self.cfg.media.max_media_per_post]
        return [process_media(m, self.s.fetcher, self.cfg.media) for m in items]

    def describe_stage(self, pwc: PostWithContext, media: list[ProcessedMedia]) -> tuple[VisualCues, PostClaim]:
        assert self.s.grok is not None
        frames = [f for pm in media for f in pm.frames][:4]
        ocr = "\n".join(pm.evidence.ocr_text for pm in media if pm.evidence.ocr_text)
        alt = "\n".join(m.alt_text or "" for m in pwc.post.media if m.alt_text)
        post_text = pwc.post.text
        if pwc.quoted_post:
            post_text += "\n[quoted post] " + pwc.quoted_post.text
        prompt = prompts.describe_prompt(
            fence("post", post_text, 3000),
            fence("ocr", ocr, 2000),
            fence("alt_text", alt, 1000),
            pwc.post.created_at.strftime("%Y-%m-%d %H:%M"),
            len(frames),
        )
        user = [text_part(prompt)] + [image_part(to_jpeg(f)) for f in frames]
        res = self.s.grok.call(
            purpose="describe",
            system=prompts.DESCRIBE_SYSTEM,
            user=user,
            schema=prompts.DESCRIBE_SCHEMA,
            post_id=pwc.post.post_id,
        )
        cues = VisualCues.model_validate(res.data["cues"])
        claim = PostClaim.model_validate(res.data["claim"])
        return cues, verify_claim_quotes(claim, pwc.post.text)

    def search_stage(self, pwc: PostWithContext, media: list[ProcessedMedia], cues: VisualCues) -> list[str]:
        """Candidate URLs from Grok search. Only URLs the search tools actually returned
        (the response's citations) are kept: an invented URL is never fetched."""
        assert self.s.grok is not None
        frames = [f for pm in media for f in pm.frames][:2]
        ocr = "\n".join(pm.evidence.ocr_text for pm in media if pm.evidence.ocr_text)
        before = pwc.post.created_at.strftime("%Y-%m-%d")
        prompt = prompts.search_prompt(
            clean(cues.summary, 1500),
            [clean(q, 200) for q in cues.search_queries],
            fence("ocr", ocr, 1500),
            fence("post", pwc.post.text, 2000),
            before,
        )
        user = [text_part(prompt)] + [image_part(to_jpeg(f, max_side=1024)) for f in frames]
        res = self.s.grok.call(
            purpose="search",
            system=prompts.SEARCH_SYSTEM,
            user=user,
            schema=prompts.SEARCH_SCHEMA,
            tools=[web_search_tool(image_search=True), x_search_tool(to_date=before)],
            post_id=pwc.post.post_id,
        )
        # The URL we keep is the tool's own (from the citations), never the model's copy.
        cited: dict[str, str] = {}
        for c in res.citations:
            cited.setdefault(citation_key(c), c)
        out: list[str] = []
        for cand in res.data.get("candidates", []):
            if not isinstance(cand, dict) or not cand.get("url"):
                continue
            hit = cited.get(citation_key(str(cand["url"])))
            if hit is not None and hit not in out:
                out.append(hit)
        return out

    def gather_candidates(
        self, pwc: PostWithContext, media: list[ProcessedMedia], searched: list[str]
    ) -> list[tuple[str, set[str]]]:
        """(url, found_by) in priority order, deduplicated."""
        order: list[str] = []
        found: dict[str, set[str]] = {}

        def add(url: str, how: str) -> None:
            u = url.strip()
            if not u.startswith(("http://", "https://")):
                return
            if u not in found:
                found[u] = set()
                order.append(u)
            found[u].add(how)

        for u in searched:
            add(u, "search")
        if not isinstance(self.s.reverse, NoReverseSearch):
            for f in [f for pm in media for f in pm.frames][:1]:
                for hit in self.s.reverse.search(to_jpeg(f, max_side=1024)):
                    add(hit["url"], "reverse")
        # Requester suggestions are leads only: checked like any candidate, but they can
        # support a note only if search or reverse search found them too.
        for sug in sorted(pwc.suggested_sources, key=lambda s: -s.count)[:3]:
            add(sug.url, "requester")
        return [(u, found[u]) for u in order[: self.cfg.gate.max_sources_checked]]

    def context_stage(self, pwc: PostWithContext, claim: PostClaim, sources: list[SourceRecord]) -> bool:
        """Fill origin fields on every pixel-matched source; returns the overall
        places_conflict flag. A field survives only if its quote (4+ words) is in the
        page's visible text and contains the value; statements are checked against
        their quote by pattern and for negation."""
        assert self.s.grok is not None
        targets = [s for s in sources if s.match in (MatchGrade.exact, MatchGrade.near)]
        if not targets:
            return False
        by_url = {s.final_url or s.url: s for s in targets}
        rendered = "\n\n".join(
            fence(f"source_{i}", source_block(s), MAX_SOURCE_BLOCK + 800) for i, s in enumerate(targets)
        )
        res = self.s.grok.call(
            purpose="context",
            system=prompts.CONTEXT_SYSTEM,
            user=[text_part(prompts.context_prompt(claim.model_dump_json(), rendered))],
            schema=prompts.CONTEXT_SCHEMA,
            post_id=pwc.post.post_id,
        )
        for item in res.data.get("sources", []):
            src = by_url.get(str(item.get("url", "")))
            if src is None:
                continue
            place, pq = str(item.get("original_place", "")), str(item.get("original_place_quote", ""))
            if place and _ok_quote(pq, src) and _value_in_quote(place, pq):
                src.original_place = clean(place, 120)
                src.place_conflicts_with_post = bool(item.get("place_conflicts_with_post"))
            ctx, cq = str(item.get("original_context", "")), str(item.get("original_context_quote", ""))
            if ctx and _ok_quote(cq, src):
                # Context words must come from the quote, not from the model.
                words = content_words(ctx)
                quote_stems = {word_stem(w) for w in content_words(cq)}
                if words and all(word_stem(w) in quote_stems for w in words):
                    src.original_context = clean(ctx, 160)
            dt, dq = str(item.get("original_date_text", "")), str(item.get("original_date_quote", ""))
            if dt and _ok_quote(dq, src) and _value_in_quote(dt, dq):
                src.original_date_text = clean(dt, 60)
            aq = str(item.get("ai_quote", ""))
            src.states_ai_generated = (
                bool(item.get("states_ai_generated")) and _ok_quote(aq, src) and _statement_holds(aq, AI_STATEMENT)
            )
            fq = str(item.get("game_or_film_quote", ""))
            src.states_game_or_film = (
                bool(item.get("states_game_or_film")) and _ok_quote(fq, src) and _statement_holds(fq, FICTION_STATEMENT)
            )
            pubq = str(item.get("publisher_quote", ""))
            src.author_is_original_publisher = (
                bool(item.get("author_is_original_publisher"))
                and _ok_quote(pubq, src)
                and _statement_holds(pubq, PUBLISHER_STATEMENT)
            )
            # Conflicting evidence is kept even without a quote: it can only cause an abstain.
            src.supports_post_claim = bool(item.get("supports_post_claim"))
        return bool(res.data.get("places_conflict"))

    def draft_stage(self, pwc: PostWithContext, verdict: Verdict) -> tuple[DraftNote | None, list[str]]:
        assert self.s.grok is not None
        support = [s for s in verdict.sources if (s.final_url or s.url) in verdict.supporting_urls]
        facts = {
            "media_kind": verdict.claim.media_kind,
            "proven_online_by": verdict.original_date.strftime("%d %B %Y") if verdict.original_date else "",
            "original_place": verdict.original_place,
            "original_context": verdict.original_context,
            "difference": verdict.contradiction.value,
            "sources": [
                {
                    "url": s.final_url or s.url,
                    "title": s.title,
                    "proven_online_by": s.earliest_evidence_at.strftime("%d %B %Y") if s.earliest_evidence_at else "",
                    "place": s.original_place,
                    "context": s.original_context,
                    "says_ai_generated": s.states_ai_generated,
                    "says_game_or_film": s.states_game_or_film,
                }
                for s in support
            ],
        }
        facts_json = json.dumps(facts, ensure_ascii=False, indent=1)
        res = self.s.grok.call(
            purpose="draft",
            system=prompts.DRAFT_SYSTEM,
            user=[text_part(prompts.draft_prompt(facts_json, verdict.supporting_urls))],
            schema=prompts.DRAFT_SCHEMA,
            post_id=pwc.post.post_id,
        )
        text = " ".join(str(res.data.get("note_text", "")).split())
        corpora = [fact_corpus(s) for s in support]
        report = check_note(text, allowed_urls=set(verdict.supporting_urls), source_texts=corpora)
        note = DraftNote(
            post_id=pwc.post.post_id,
            text=text,
            urls=note_urls(text),
            misleading_tags=TAGS.get(verdict.contradiction, ["missing_important_context"]),
            checks={
                "deterministic": "pass" if report.passed else ";".join(report.failures),
                "length": report.details.get("length", ""),
            },
        )
        if not report.passed:
            return note, [f"check:{f}" for f in report.failures]
        link_failures = self.check_links(note.urls)
        note.checks["links"] = "pass" if not link_failures else ";".join(link_failures)
        if link_failures:
            return note, [f"link:{f}" for f in link_failures]
        vfail = self.verify_stage(pwc, text, support)
        note.checks["verifier"] = "pass" if not vfail else ";".join(vfail)
        if vfail:
            return note, vfail
        return note, []

    def check_links(self, urls: list[str]) -> list[str]:
        """Every link must answer 200 directly, as the program's UrlValidity check expects."""
        failures = []
        for url in urls:
            try:
                res = self.s.fetcher.fetch(url, max_bytes=3 * 1024 * 1024, content_types=None, policy=PUBLIC_WEB_POLICY)
                if res.status != 200 or res.redirects:
                    failures.append(f"{res.status}{'_redirect' if res.redirects else ''}:{url[:80]}")
            except FetchError as exc:
                failures.append(f"{exc.reason}:{url[:80]}")
        return failures

    def verify_stage(self, pwc: PostWithContext, text: str, support: list[SourceRecord]) -> list[str]:
        """Strict verifier (a different model from the drafter by default). Its own output
        is checked: every quote must be in the named source, and the supported claims
        together must cover every content word of the note, so leaving a claim out of
        the list does not let it through."""
        assert self.s.grok is not None
        corpora = {s.final_url or s.url: fact_corpus(s) for s in support}
        rendered = "\n\n".join(
            fence(f"source_{i}", source_block(s), MAX_SOURCE_BLOCK + 800) for i, s in enumerate(support)
        )
        res = self.s.grok.call(
            purpose="verify",
            system=prompts.VERIFY_SYSTEM,
            user=[text_part(prompts.verify_prompt(text, rendered))],
            schema=prompts.VERIFY_SCHEMA,
            post_id=pwc.post.post_id,
            model=self.cfg.grok.verifier_model,
        )
        claims = res.data.get("claims", [])
        failures: list[str] = []
        if not claims:
            failures.append("verifier:no_claims_listed")
        if res.data.get("contains_opinion"):
            failures.append("verifier:opinion")
        if not res.data.get("all_supported"):
            failures.append("verifier:not_all_supported")
        covered: set[str] = set()
        for c in claims:
            claim_text = clean(str(c.get("claim", "")), 200)
            if not c.get("supported"):
                failures.append("verifier:unsupported:" + claim_text[:80])
                continue
            corpus = corpora.get(str(c.get("source_url", "")))
            if corpus is None or not quote_in(str(c.get("quote", "")), corpus, min_words=3, min_chars=12):
                failures.append("verifier:quote_not_in_source:" + claim_text[:80])
                continue
            covered |= {word_stem(w) for w in content_words(claim_text)}
        missing = [w for w in content_words(text) if word_stem(w) not in covered]
        if missing:
            failures.append("verifier:claims_do_not_cover:" + ",".join(missing[:6]))
        return failures

    # ------------------------------------------------------------------ run
    def process(self, pwc: PostWithContext) -> PostOutcome:
        pid = pwc.post.post_id
        try:
            return self._process(pwc)
        except BudgetExceeded as exc:
            log(logger, logging.WARNING, "budget stop", post_id=pid, detail=str(exc))
            return self._abstain(pwc, ["budget_exceeded"])
        except FixtureMissing:
            return self._abstain(pwc, ["fixture_missing"])
        except (GrokError, KeyError, ValueError, TypeError) as exc:
            log(logger, logging.ERROR, "pipeline error", post_id=pid, error=f"{type(exc).__name__}: {exc}"[:300])
            return self._abstain(pwc, [f"error:{type(exc).__name__}"], decision=Decision.error)

    def _process(self, pwc: PostWithContext) -> PostOutcome:
        post = pwc.post
        texts = [post.text, pwc.quoted_post.text if pwc.quoted_post else ""] + [m.alt_text or "" for m in post.media]
        if any(looks_like_injection(t) for t in texts):
            return self._abstain(pwc, ["suspected_prompt_injection_in_post"])
        media = self.media_stage(pwc)
        good = [pm for pm in media if pm.evidence.ok]
        if not good or len(good) < len(media):
            # Every media item must be checkable, or a note could speak for media we never saw.
            return self._abstain(pwc, ["media_unavailable:" + ",".join(pm.evidence.error or "ok" for pm in media)])
        if any(not pm.evidence.hashes for pm in good):
            return self._abstain(pwc, ["media_uninformative"])
        if any(looks_like_injection(pm.evidence.ocr_text) for pm in good):
            return self._abstain(pwc, ["suspected_prompt_injection_in_media_text"])
        if self.s.grok is None:
            return self._abstain(pwc, ["no_model_configured"])
        cues, claim = self.describe_stage(pwc, good)
        if not claim.checkable:
            return self._abstain(pwc, ["claim_not_checkable"])
        searched = self.search_stage(pwc, good, cues)
        candidates = self.gather_candidates(pwc, good, searched)
        if not candidates:
            return self._abstain(pwc, ["no_candidates"])
        post_hashes = [h for pm in good for h in pm.evidence.hashes]
        post_media = {
            pm.evidence.media_key: (pm.evidence.media_type, len({h.frame for h in pm.evidence.hashes if h.frame >= 0}))
            for pm in good
        }
        sources: list[SourceRecord] = []
        for url, found_by in candidates:
            rec = self.s.verifier.verify(url, post_hashes, post.created_at)
            rec.found_by = sorted(found_by)
            sources.append(rec)
        places_conflict = False
        if any(s.match in (MatchGrade.exact, MatchGrade.near) for s in sources):
            places_conflict = self.context_stage(pwc, claim, sources)
        verdict = decide(
            post_id=post.post_id,
            post_time=post.created_at,
            claim=claim,
            sources=sources,
            places_conflict=places_conflict,
            gate=self.cfg.gate,
            post_media=post_media,
        )
        if not verdict.write:
            return self._abstain(pwc, verdict.abstain_reasons, verdict)
        note, failures = self.draft_stage(pwc, verdict)
        if failures or note is None:
            out = self._abstain(pwc, failures or ["draft_failed"], verdict)
            out.note = note
            return out
        if self.s.evaluate_note is not None:
            try:
                score = float(self.s.evaluate_note(post.post_id, note.text))
                note.claim_opinion_score = score
                if score < self.cfg.submission.min_claim_opinion_score:
                    out = self._abstain(pwc, [f"claim_opinion_low:{score:.2f}"], verdict)
                    out.note = note
                    return out
            except Exception as exc:  # noqa: BLE001 - evaluator is advisory; absence means no submit
                note.checks["evaluate_note"] = f"error:{type(exc).__name__}"
        METRICS.inc("posts_total", decision="write")
        return PostOutcome(
            post_id=post.post_id, decision=Decision.write, verdict=verdict, note=note, cost_usd=self._cost(pwc)
        )
