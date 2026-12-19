"""Deterministic checks on a drafted note. No model involved.

Mirrors the program's automated evaluator where it can (URL validity) and adds our own
precision checks: format, length, opinion words, and "every number, year and name in
the note appears in a cited source".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Same rule as the API (and xai-org/community-writer note_length.py): 280 characters,
# each URL counts as one.
NOTE_CHAR_LIMIT = 280
URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
URL_TRAILING = ".,;:!?)]}>\"'"

# Judgement and opinion words. Calibrated against helpful-rated human media notes
# (component eval C2, eval/results/components.json): words that helpful notes use routinely, such as
# "old" or "actually", are deliberately not on this list.
OPINION_WORDS = {
    "clearly",
    "obviously",
    "blatant",
    "blatantly",
    "shameful",
    "shamefully",
    "disgusting",
    "outrageous",
    "ridiculous",
    "absurd",
    "pathetic",
    "sadly",
    "unfortunately",
    "of course",
    "laughable",
    "dishonest",
    "deceitful",
    "deceptive",
    "malicious",
    "nonsense",
    "idiot",
    "stupid",
    "evil",
    "bizarre",
    "shocking",
    "insane",
    "crazy",
    "brainwashed",
    "agenda",
    "shill",
    "bot",
    "grifter",
    "clown",
    "lol",
    "lmao",
    "smh",
}
# Words our design never uses: a note states the origin and lets readers compare; it
# never labels the post. Human notes sometimes use these; ours may not.
VERDICT_WORDS = {
    "fake",
    "false",
    "falsely",
    "lie",
    "lies",
    "lying",
    "liar",
    "hoax",
    "misleading",
    "misinformation",
    "disinformation",
    "propaganda",
    "debunked",
    "fabricated",
    "staged",
    "scam",
    "fraud",
}
STOP_PROPER = {
    "This",
    "The",
    "A",
    "An",
    "In",
    "On",
    "At",
    "It",
    "Its",
    "Photo",
    "Video",
    "Image",
    "Clip",
    "Footage",
    "Picture",
    "From",
    "Not",
    "According",
    "Published",
    "Taken",
    "Filmed",
    "Source",
    "Sources",
    "And",
    "But",
    "During",
    "After",
    "Before",
    "Originally",
    "First",
    "Was",
    "Is",
    "Shows",
    "These",
    "That",
    "There",
    "They",
    "He",
    "She",
    "Here",
    "When",
    "While",
    "With",
    "By",
    "Of",
    "For",
    "As",
    "Since",
    "Same",
    "Both",
    "Earlier",
}
MONTHS = {
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Sept",
    "Oct",
    "Nov",
    "Dec",
}


def note_urls(text: str) -> list[str]:
    return [m.group(0).rstrip(URL_TRAILING) for m in URL_RE.finditer(text or "")]


def collapsed_length(text: str) -> int:
    stripped = (text or "").strip()
    length = len(stripped)
    for url in note_urls(stripped):
        length -= len(url) - 1
    return length


def strip_urls(text: str) -> str:
    return URL_RE.sub(" ", text or "")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", s).strip()


def has_emoji(text: str) -> bool:
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "So" or 0x1F000 <= ord(ch) <= 0x1FAFF or 0x2600 <= ord(ch) <= 0x27BF:
            return True
    return False


def facts_in_note(text: str) -> dict[str, list[str]]:
    """Numbers, years and proper names a reader would take as facts."""
    body = strip_urls(text)
    numbers = re.findall(r"\b\d[\d,.:/-]*\d\b|\b\d\b", body)
    names: list[str] = []
    sentences = re.split(r"(?<=[.;:])\s+", body)
    for sent in sentences:
        tokens = re.findall(r"[A-Z][\w'’.-]*(?:\s+(?:of|de|del|la|al|el|the)?\s*[A-Z][\w'’.-]*)*", sent)
        first_word = sent.strip().split(" ", 1)[0] if sent.strip() else ""
        for tok in tokens:
            tok = tok.strip(".’'-")
            words = tok.split()
            if not words:
                continue
            if len(words) == 1 and (tok in STOP_PROPER or tok in MONTHS or (tok == first_word and tok in STOP_PROPER)):
                continue
            # Drop a leading sentence-initial stopword ("This Reuters" -> "Reuters").
            while words and words[0] in STOP_PROPER:
                words = words[1:]
            if words:
                names.append(" ".join(words))
    months = [m for m in MONTHS if re.search(rf"\b{m}\b", body)]
    return {"numbers": numbers, "names": names, "months": months}


# Words that describe the note's own structure and need no source support. "taken",
# "filmed" and "recorded" are deliberately absent: a note may only say when media was
# taken if a source says so ("online by" is what an archive proves).
STRUCTURAL = {
    "photo",
    "photograph",
    "image",
    "picture",
    "video",
    "clip",
    "footage",
    "online",
    "published",
    "posted",
    "shows",
    "showing",
    "shown",
    "show",
    "earlier",
    "first",
    "appeared",
    "appears",
    "copy",
    "archived",
    "archive",
    "wayback",
    "machine",
    "original",
    "originally",
    "same",
    "least",
    "circulating",
    "circulated",
    "since",
    "years",
    "year",
    "months",
    "month",
    "ago",
    "describes",
    "described",
    "description",
    "media",
    "uploaded",
    "shared",
    "source",
    "sources",
    "page",
    "website",
    "post",
    "depicts",
    "depicting",
    "from",
    "were",
    "was",
    "been",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "with",
    "and",
    "but",
    "the",
    "for",
    "not",
    "its",
    "had",
    "has",
    "have",
    "which",
    "who",
    "where",
    "when",
    "while",
    "during",
    "after",
    "before",
    "about",
    "into",
    "onto",
    "than",
    "then",
    "also",
    "only",
    "both",
    "each",
    "other",
    "per",
    "via",
    "according",
    "states",
    "stated",
    "says",
    "said",
    "reported",
    "report",
    "reports",
    "existed",
    "available",
    "already",
    "later",
    "older",
    "old",
    "date",
    "dated",
    "dates",
    "day",
    "days",
    "week",
    "weeks",
    "by",
    "in",
    "on",
    "at",
    "of",
    "to",
    "a",
    "an",
    "is",
    "it",
    "as",
    "or",
    "be",
}
# Partisan labels: a note never characterises groups, parties or people politically.
POLITICAL_WORDS = {
    "democrat",
    "democrats",
    "democratic party",
    "republican",
    "republicans",
    "gop",
    "liberal",
    "liberals",
    "conservative",
    "conservatives",
    "leftist",
    "leftists",
    "left-wing",
    "right-wing",
    "far-left",
    "far-right",
    "maga",
    "woke",
    "progressive",
    "progressives",
    "opposition party",
    "ruling party",
    "regime",
    "propagandist",
    "extremist",
    "extremists",
    "radical",
    "radicals",
    "fascist",
    "communist",
    "socialist",
    "nationalist",
}
_BARE_DOMAIN = re.compile(r"(?i)\b(?:[a-z0-9-]+\.)+(?:[a-z]{2,24})(?:/[^\s]*)?\b")


def word_stem(word: str) -> str:
    """Tiny suffix stripper so 'floods'/'flooded'/'flooding' meet 'flood'."""
    w = word.lower()
    for suf in ("ings", "ing", "ied", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ied", "ies") else "")
    return w


def content_words(text: str) -> list[str]:
    """Lower-case content words of a note (URLs, numbers, stopwords and structure removed)."""
    body = strip_urls(text)
    words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]+", body)
    out = []
    for w in words:
        lw = w.lower().strip("'’-")
        if len(lw) < 3 or lw in STRUCTURAL or lw.title() in MONTHS or lw in {m.lower() for m in MONTHS}:
            continue
        out.append(lw)
    return out


def _corpus_words(texts: list[str]) -> set[str]:
    words = re.findall(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]+", " ".join(strip_urls(t) for t in texts))
    return {word_stem(w.strip("'’-")) for w in words}


def unsupported_facts(text: str, source_texts: list[str]) -> list[str]:
    """Facts in the note that appear in no cited source text: numbers, years, months and
    every content word, matched on word boundaries (so "345" does not match "12345" in a
    URL and "Rome" does not match "Romeo"). URLs in the sources are ignored."""
    corpus_text = _norm(" \n ".join(strip_urls(t) for t in source_texts))
    corpus_stems = _corpus_words(source_texts)
    missing: list[str] = []
    facts = facts_in_note(text)
    for n in facts["numbers"]:
        if not re.search(rf"(?<![\w.,/-]){re.escape(_norm(n))}(?![\w/-]|[.,]\d)", corpus_text):
            missing.append(n)
    for name in facts["names"]:
        if not re.search(rf"\b{re.escape(_norm(name))}\b", corpus_text):
            missing.append(name)
    for m in facts["months"]:
        if not re.search(rf"\b{re.escape(_norm(m))}\b", corpus_text):
            missing.append(m)
    for w in content_words(text):
        if word_stem(w) not in corpus_stems and w not in missing:
            missing.append(w)
    return missing


@dataclass
class CheckReport:
    passed: bool
    failures: list[str] = field(default_factory=list)
    details: dict[str, str] = field(default_factory=dict)


def check_note(
    text: str,
    *,
    allowed_urls: set[str],
    source_texts: list[str],
) -> CheckReport:
    failures: list[str] = []
    details: dict[str, str] = {}
    length = collapsed_length(text)
    details["length"] = str(length)
    if length > NOTE_CHAR_LIMIT:
        failures.append(f"too_long:{length}")
    if length < 40:
        failures.append(f"too_short:{length}")
    urls = note_urls(text)
    if not urls:
        failures.append("no_url")
    stray = [u for u in urls if u not in allowed_urls]
    if stray:
        failures.append("url_not_verified:" + stray[0][:80])
    body = strip_urls(text)
    bare = [m.group(0) for m in _BARE_DOMAIN.finditer(body)]
    if bare:
        failures.append("unlisted_link:" + bare[0][:60])
    if re.search(r"(^|\s)#\w", body):
        failures.append("hashtag")
    if re.search(r"(^|\s)@\w", body):
        failures.append("mention")
    if has_emoji(text):
        failures.append("emoji")
    if re.search(r"\*\*|__|`|\[[^\]]*\]\(|^#", text):
        failures.append("markup")
    if "!" in body:
        failures.append("exclamation")
    if re.search(r"(?i)\b(you|your|you're|yourself)\b", body):
        failures.append("second_person")
    low = _norm(body)
    for w in sorted(OPINION_WORDS):
        if re.search(rf"\b{re.escape(w)}\b", low):
            failures.append(f"opinion_word:{w}")
    for w in sorted(VERDICT_WORDS):
        if re.search(rf"\b{re.escape(w)}\b", low):
            failures.append(f"verdict_word:{w}")
    for w in sorted(POLITICAL_WORDS):
        if re.search(rf"\b{re.escape(w)}\b", low):
            failures.append(f"political_word:{w}")
    if re.search(r"(?i)\b(community note|note:|context:)", body):
        failures.append("preamble")
    missing = unsupported_facts(text, source_texts)
    if missing:
        failures.append("fact_not_in_source:" + "|".join(missing[:5]))
    return CheckReport(passed=not failures, failures=failures, details=details)
