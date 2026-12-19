"""Build the labeled eval set from the public Community Notes data download.

The download (https://communitynotes.x.com/guide/en/under-the-hood/download-data) is a
set of zipped TSVs. We stream each zip through ``funzip`` and filter line by line, so no
full copy ever touches disk.

Labels
------
``misleading_media`` (positive): a post with a note that

* is classified ``MISINFORMED_OR_POTENTIALLY_MISLEADING``,
* reached ``CURRENTLY_RATED_HELPFUL`` (current or locked status), and
* is about the media's origin: it names a photo/video/clip and states where or when it
  really comes from, or that it is game footage, a film scene, or AI-generated.

``not_misleading`` (negative): a post whose media drew notes, none of which was rated
helpful, taken in this order of strength until the set is balanced:

0. a ``NOT_MISLEADING`` note about the media reached ``CURRENTLY_RATED_HELPFUL``;
1. two or more media-origin notes ("this video is old", "this is game footage"), all
   rated ``CURRENTLY_RATED_NOT_HELPFUL`` by raters from different perspectives;
2. one such note rated not helpful, and someone also wrote a ``NOT_MISLEADING`` note;
3. one such note rated not helpful.

Tiers 2 and 3 are weaker labels (a note can be rated not helpful for poor writing as
well as for being wrong); each record carries its ``basis`` and ``negative_tier`` so
results can be reported per tier.

What is committed: ids, labels, subtype, statuses, cited URLs and years stated in the
helpful note. Full note text stays in the private cache (``eval/private/``, gitignored);
anyone can rebuild it with this module.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BASE = "https://ton.twimg.com/birdwatch-public-data"

MEDIA_WORDS = re.compile(
    r"(?i)\b(photo|photograph|picture|pic|image|video|footage|clip|recording|screenshot|"
    r"still|livestream|filmed|filmed)\b"
)
YEAR = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")
ORIGIN_TIME = re.compile(
    r"(?i)\b(is|was) (from|taken|filmed|recorded|shot|posted|published|uploaded)\b|"
    r"\bdates? (back )?(to|from)\b|\b(old|older|years?[- ]old|resurfac\w*|recycled|"
    r"circulat\w+ (online )?since|not (recent|new|current|from (today|this week|this year)))\b|"
    r"\b(first|originally) (posted|published|shared|uploaded|appeared)\b"
)
ORIGIN_PLACE = re.compile(
    r"(?i)\b(taken|filmed|recorded|shot|captured) in\b|\bnot (in|from) [A-Z]|\bshows .{3,40} in [A-Z]"
)
FICTION = re.compile(
    r"(?i)\b(video ?game|game ?play|game footage|in-game|arma ?(3|iii)|war thunder|DCS World|"
    r"\bGTA\b|simulator|flight sim|movie|film scene|scene from|from the (film|movie|series)|"
    r"CGI|trailer|TV (show|series)|animation)\b"
)
AI_GEN = re.compile(
    r"(?i)\b(AI[- ]generated|generated (by|with|using) (AI|artificial intelligence)|"
    r"created (by|with|using) (AI|artificial intelligence)|midjourney|dall.?e|stable diffusion|"
    r"\bsora\b|\bveo ?\d?\b|grok imagine|deepfake|synthetic image)\b"
)
URL = re.compile(r"https?://[^\s<>\"']+")

CRH = "CURRENTLY_RATED_HELPFUL"
CRNH = "CURRENTLY_RATED_NOT_HELPFUL"


def subtype(summary: str) -> str | None:
    """Origin subtype of a note, or None when it is not about media origin."""
    if not MEDIA_WORDS.search(summary):
        return None
    if AI_GEN.search(summary):
        return "ai_generated"
    if FICTION.search(summary):
        return "fiction"
    if YEAR.search(summary) and ORIGIN_TIME.search(summary):
        return "time"
    if ORIGIN_PLACE.search(summary):
        return "place"
    return None


def stream_tsv(url: str) -> Iterator[dict[str, str]]:
    """Yield rows of a zipped TSV over HTTP without writing it to disk."""
    curl = subprocess.Popen(["curl", "-sfL", "--max-time", "3600", url], stdout=subprocess.PIPE)
    funzip = subprocess.Popen(["funzip"], stdin=curl.stdout, stdout=subprocess.PIPE)
    assert curl.stdout is not None and funzip.stdout is not None
    curl.stdout.close()
    text = io.TextIOWrapper(funzip.stdout, encoding="utf-8", errors="replace", newline="")
    csv.field_size_limit(sys.maxsize)
    reader = csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
    finished = False
    try:
        yield from reader
        finished = True
    finally:
        if not finished:  # consumer stopped early or raised: just clean up
            funzip.kill()
            curl.kill()
        funzip.wait()
        curl.wait()
    # A 404, a dropped connection or a corrupt zip must not silently shrink the eval set.
    if curl.returncode != 0 or funzip.returncode != 0:
        raise RuntimeError(f"download failed for {url}: curl={curl.returncode} funzip={funzip.returncode}")


@dataclass
class NoteRow:
    note_id: str
    tweet_id: str
    created_ms: int
    classification: str
    is_media_note: bool
    manipulated_media: bool
    outdated: bool
    subtype: str | None
    summary: str


def collect_notes(date: str, parts: int, since_ms: int) -> list[NoteRow]:
    rows: list[NoteRow] = []
    for i in range(parts):
        url = f"{BASE}/{date}/notes/notes-{i:05d}.zip"
        for r in stream_tsv(url):
            try:
                created = int(r.get("createdAtMillis") or 0)
            except ValueError:
                continue
            if created < since_ms:
                continue
            summary = r.get("summary") or ""
            if not MEDIA_WORDS.search(summary):
                continue
            st = subtype(summary)
            cls = r.get("classification", "")
            if st is None and cls != "NOT_MISLEADING":
                continue
            rows.append(
                NoteRow(
                    note_id=r["noteId"],
                    tweet_id=r["tweetId"],
                    created_ms=created,
                    classification=cls,
                    is_media_note=r.get("isMediaNote") == "1",
                    manipulated_media=r.get("misleadingManipulatedMedia") == "1",
                    outdated=r.get("misleadingOutdatedInformation") == "1",
                    subtype=st,
                    summary=summary[:1200],
                )
            )
    return rows


def collect_status(date: str, note_ids: set[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    url = f"{BASE}/{date}/noteStatusHistory/noteStatusHistory-00000.zip"
    for r in stream_tsv(url):
        nid = r.get("noteId", "")
        if nid in note_ids:
            out[nid] = {
                "current": r.get("currentStatus", ""),
                "locked": r.get("lockedStatus", ""),
                "first_non_nmr": r.get("firstNonNMRStatus", ""),
            }
    return out


def effective_status(st: dict[str, str] | None) -> str:
    if not st:
        return "UNKNOWN"
    return st.get("locked") or st.get("current") or "UNKNOWN"


def build_labels(notes: list[NoteRow], status: dict[str, dict[str, str]], per_label: int) -> list[dict[str, Any]]:
    by_tweet: dict[str, list[NoteRow]] = defaultdict(list)
    for n in notes:
        by_tweet[n.tweet_id].append(n)
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    for tweet_id, ns in by_tweet.items():
        statuses = {n.note_id: effective_status(status.get(n.note_id)) for n in ns}
        mis = [n for n in ns if n.classification == "MISINFORMED_OR_POTENTIALLY_MISLEADING"]
        helpful_mis = [n for n in mis if statuses[n.note_id] == CRH and n.subtype]
        if helpful_mis:
            best = sorted(helpful_mis, key=lambda n: n.created_ms)[0]
            positives.append(_record(tweet_id, "misleading_media", best, statuses, ns))
            continue
        if any(statuses[n.note_id] == CRH for n in mis):
            continue  # helpful note about something else: not a clean negative
        nm_helpful = [n for n in ns if n.classification == "NOT_MISLEADING" and statuses[n.note_id] == CRH]
        not_misleading_notes = [n for n in ns if n.classification == "NOT_MISLEADING"]
        origin_mis = [n for n in mis if n.subtype]
        rejected = [n for n in origin_mis if statuses[n.note_id] == CRNH]
        all_rejected = bool(origin_mis) and len(rejected) == len(origin_mis)
        if nm_helpful:
            tier, basis, ref = 0, "helpful_not_misleading_note", nm_helpful[0]
        elif all_rejected and len(rejected) >= 2:
            tier, basis, ref = 1, "origin_claims_rated_not_helpful", rejected[0]
        elif all_rejected and not_misleading_notes:
            tier, basis, ref = 2, "origin_claim_rated_not_helpful_and_not_misleading_note", rejected[0]
        elif all_rejected:
            tier, basis, ref = 3, "origin_claim_rated_not_helpful", rejected[0]
        else:
            continue
        rec = _record(tweet_id, "not_misleading", ref, statuses, ns, basis=basis)
        rec["negative_tier"] = tier
        negatives.append(rec)
    positives = _balanced(positives, per_label)
    # Strongest evidence of "not misleading" first, newest first within a tier.
    negatives = sorted(negatives, key=lambda r: (int(r["negative_tier"]), -int(r["note_created_ms"])))[:per_label]
    return positives + negatives


def _balanced(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Newest first, round-robin over subtypes so rare kinds are represented."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: -int(r["note_created_ms"])):
        groups[str(r["subtype"])].append(r)
    out: list[dict[str, Any]] = []
    while len(out) < n and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(out) < n:
                out.append(groups[key].pop(0))
    return out


def _record(
    tweet_id: str,
    label: str,
    n: NoteRow,
    statuses: dict[str, str],
    all_notes: list[NoteRow],
    basis: str = "helpful_origin_note",
) -> dict[str, Any]:
    return {
        "tweet_id": tweet_id,
        "label": label,
        "basis": basis,
        "subtype": n.subtype or "none",
        "reference_note_id": n.note_id,
        "note_created_ms": n.created_ms,
        "note_created": datetime.fromtimestamp(n.created_ms / 1000, tz=UTC).strftime("%Y-%m-%d"),
        "reference_status": statuses[n.note_id],
        "is_media_note": n.is_media_note,
        "years_in_note": sorted(set(YEAR.findall(n.summary))),
        "urls_in_note": URL.findall(n.summary)[:6],
        "notes_on_post": len(all_notes),
        "statuses_on_post": sorted(set(statuses.values())),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Build the labeled media eval set.")
    p.add_argument("--date", required=True, help="snapshot date, YYYY/MM/DD")
    p.add_argument("--parts", type=int, default=5, help="number of notes-0000N.zip parts")
    p.add_argument("--since", default="2024-01-01", help="only notes created on/after")
    p.add_argument("--per-label", type=int, default=90)
    p.add_argument("--out", default="eval/dataset/labels.jsonl")
    p.add_argument("--private", default="eval/private/notes.jsonl")
    p.add_argument("--cache", default="eval/private/candidates.jsonl", help="filtered notes + statuses")
    p.add_argument("--refresh", action="store_true", help="re-download even if the cache exists")
    args = p.parse_args(argv)
    since_ms = int(datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() * 1000)
    cache = Path(args.cache)
    if cache.exists() and not args.refresh:
        notes, status = [], {}
        for line in cache.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            st = row.pop("status_detail")
            notes.append(NoteRow(**row))
            status[row["note_id"]] = st
    else:
        notes = collect_notes(args.date, args.parts, since_ms)
        print(f"candidate media notes: {len(notes)}", file=sys.stderr)
        status = collect_status(args.date, {n.note_id for n in notes})
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("w", encoding="utf-8") as fh:
            for n in notes:
                fh.write(json.dumps({**n.__dict__, "status_detail": status.get(n.note_id, {})}) + "\n")
    labels = build_labels(notes, status, args.per_label)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in labels:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    chosen = {r["reference_note_id"] for r in labels}
    priv = Path(args.private)
    priv.parent.mkdir(parents=True, exist_ok=True)
    with priv.open("w", encoding="utf-8") as fh:
        for n in notes:
            if n.note_id in chosen or n.tweet_id in {r["tweet_id"] for r in labels}:
                fh.write(json.dumps({**n.__dict__, "status": effective_status(status.get(n.note_id))}) + "\n")
    counts: dict[str, int] = defaultdict(int)
    for r in labels:
        counts[f"{r['label']}/{r['subtype']}/{r['basis']}"] += 1
    print(json.dumps({"snapshot": args.date, "since": args.since, "counts": counts}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
