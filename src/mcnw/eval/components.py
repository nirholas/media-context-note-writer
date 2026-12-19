"""Component evals that run without any API key, on real public data.

C1. Source dating: for each helpful media note in the eval set, fetch the web pages it
    cites with our own fetcher and parser, and check the publication year we extract
    against the year(s) the helpful note states. Also records the first Wayback capture.
C2. Note checks vs. human notes: run our deterministic note checks (opinion words,
    verdict words, format) over helpful and not-helpful human media notes, to see how
    often each check fires on notes people from different perspectives rated helpful.
C3. Perceptual-hash thresholds: hash real news images fetched in C1 under common repost
    edits (resize, recompression, crop, letterbox, caption bar, screenshot frame) and
    against every other image, giving match rates and false-match rates per threshold.

Results go to ``eval/results/components.json`` and are summarised in README.md by hand.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from mcnw.draft.checks import OPINION_WORDS, VERDICT_WORDS, has_emoji, strip_urls
from mcnw.eval.dataset import effective_status
from mcnw.evidence.pages import choose_published, parse_page, x_post_ref, youtube_id
from mcnw.evidence.sources import Wayback
from mcnw.media.image import MediaError, decode_image
from mcnw.media.phash import best_distance, hash_variants, informative
from mcnw.safety.net import PUBLIC_WEB_POLICY, FetchError, SafeFetcher

YEAR = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")


def c1_source_dating(
    labels: list[dict[str, Any]], fetcher: SafeFetcher, max_pages: int, image_dir: Path
) -> dict[str, Any]:
    wayback = Wayback(fetcher)
    rows = []
    pages = 0
    image_dir.mkdir(parents=True, exist_ok=True)
    for lab in labels:
        if lab["label"] != "misleading_media":
            continue
        for url in lab.get("urls_in_note") or []:
            url = url.rstrip(".,;:)]}'\"")
            if x_post_ref(url) or pages >= max_pages:
                continue
            pages += 1
            row: dict[str, Any] = {
                "tweet_id": lab["tweet_id"],
                "url": url,
                "note_years": lab.get("years_in_note") or [],
                "youtube": youtube_id(url) is not None,
            }
            try:
                res = fetcher.fetch(
                    url,
                    max_bytes=3 * 1024 * 1024,
                    content_types=("text/html", "application/xhtml+xml"),
                    policy=PUBLIC_WEB_POLICY,
                )
                row["status"] = res.status
                if res.status == 200:
                    page = parse_page(res.body.decode("utf-8", "replace"), res.final_url)
                    pub = choose_published(page.published)
                    row["published"] = pub.isoformat() if pub else None
                    row["date_sources"] = sorted(
                        {o.split(":")[0] + ":" + o.split(":")[1] if ":" in o else o for o, _ in page.published}
                    )
                    first = wayback.first_capture(res.final_url)
                    row["first_archived"] = first.isoformat() if first else None
                    # Keep up to two page images for C3 (local only, never committed).
                    saved = 0
                    for img_url in page.images[:6]:
                        if saved >= 2:
                            break
                        try:
                            ir = fetcher.fetch(
                                img_url, max_bytes=8 * 1024 * 1024, content_types=("image/",), policy=PUBLIC_WEB_POLICY
                            )
                            if ir.status != 200:
                                continue
                            img = decode_image(ir.body, max_pixels=40_000_000, max_dimension=12_000)
                        except (FetchError, MediaError):
                            continue
                        if img.size[0] < 300 or img.size[1] < 200:
                            continue
                        img.thumbnail((1024, 1024))
                        img.save(image_dir / f"{lab['tweet_id']}_{pages}_{saved}.jpg", quality=92)
                        saved += 1
            except FetchError as exc:
                row["status"] = exc.reason
            rows.append(row)
            time.sleep(0.5)  # be gentle with publishers and the Wayback Machine
    fetched = [r for r in rows if r.get("status") == 200]
    dated = [r for r in fetched if r.get("published")]
    with_years = [r for r in dated if r["note_years"]]
    agree = [r for r in with_years if r["published"][:4] in r["note_years"]]
    earlier_than_note_year = [r for r in with_years if int(r["published"][:4]) < min(int(y) for y in r["note_years"])]
    archived = [r for r in fetched if r.get("first_archived")]
    consistent = [r for r in dated if r.get("first_archived") and r["published"][:10] <= r["first_archived"][:10]]
    statuses = Counter(str(r.get("status")) for r in rows)
    return {
        "pages_attempted": len(rows),
        "fetch_status": dict(statuses),
        "fetched_200": len(fetched),
        "date_found": len(dated),
        "date_found_rate": round(len(dated) / len(fetched), 3) if fetched else None,
        "dated_pages_where_note_states_a_year": len(with_years),
        "extracted_year_in_note_years": len(agree),
        "year_agreement_rate": round(len(agree) / len(with_years), 3) if with_years else None,
        "extracted_year_earlier_than_note_years": len(earlier_than_note_year),
        "pages_with_wayback_capture": len(archived),
        "metadata_date_not_after_first_capture": len(consistent),
        "rows": rows,
    }


def c2_note_checks(private_notes: Path) -> dict[str, Any]:
    by_status: dict[str, Counter[str]] = defaultdict(Counter)
    totals: Counter[str] = Counter()
    if not private_notes.exists():
        return {"error": f"{private_notes} missing; run `mcnw eval build` first"}
    for line in private_notes.read_text(encoding="utf-8").splitlines():
        n = json.loads(line)
        if n.get("classification") != "MISINFORMED_OR_POTENTIALLY_MISLEADING" or not n.get("subtype"):
            continue
        status = n.get("status") or effective_status(n.get("status_detail"))
        if status not in ("CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"):
            continue
        totals[status] += 1
        body = strip_urls(n["summary"]).lower()
        fired = set()
        if any(re.search(rf"\b{re.escape(w)}\b", body) for w in OPINION_WORDS):
            fired.add("opinion_word")
        if any(re.search(rf"\b{re.escape(w)}\b", body) for w in VERDICT_WORDS):
            fired.add("verdict_word")
        if "!" in body:
            fired.add("exclamation")
        if re.search(r"\b(you|your)\b", body):
            fired.add("second_person")
        if has_emoji(n["summary"]):
            fired.add("emoji")
        if not re.search(r"https?://", n["summary"]):
            fired.add("no_url")
        for f in fired:
            by_status[status][f] += 1
        if not fired - {"verdict_word"}:
            by_status[status]["passes_all_but_verdict_words"] += 1
    return {
        "notes": dict(totals),
        "fired": {
            s: {k: {"count": v, "rate": round(v / totals[s], 3)} for k, v in c.items()} for s, c in by_status.items()
        },
        "opinion_word_hits": _top_words(private_notes, OPINION_WORDS),
    }


def _top_words(private_notes: Path, words: set[str]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = defaultdict(Counter)
    for line in private_notes.read_text(encoding="utf-8").splitlines():
        n = json.loads(line)
        body = strip_urls(n["summary"]).lower()
        st = n.get("status") or effective_status(n.get("status_detail"))
        for w in words:
            if re.search(rf"\b{re.escape(w)}\b", body):
                out[st][w] += 1
    return {k: dict(v.most_common(10)) for k, v in out.items()}


def _edits(img: Image.Image, rng: random.Random) -> dict[str, Image.Image]:
    w, h = img.size

    def jpeg(im: Image.Image, q: int) -> Image.Image:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    caption = img.copy()
    ImageDraw.Draw(caption).rectangle([0, int(h * 0.85), w, h], fill=(20, 20, 20))
    frame = ImageOps.expand(
        img.resize((int(w * 0.8), int(h * 0.8))), border=(int(w * 0.1), int(h * 0.25)), fill="white"
    )
    cx, cy = int(w * 0.06), int(h * 0.06)
    return {
        "resize_50": img.resize((max(1, w // 2), max(1, h // 2))),
        "jpeg_q35": jpeg(img, 35),
        "resize_jpeg": jpeg(img.resize((max(1, int(w * 0.6)), max(1, int(h * 0.6)))), 50),
        "crop_88": img.crop((cx, cy, w - cx, h - cy)),
        "letterbox": ImageOps.pad(img, (w, int(h * 1.5)), color="black"),
        "caption_bar": caption,
        "screenshot_frame": frame,
        "mirror": ImageOps.mirror(img),
    }


def c3_hash_thresholds(image_dir: Path, page_urls: dict[int, str] | None = None, seed: int = 7) -> dict[str, Any]:
    """``page_urls`` maps the page index in an image's file name to the page it came
    from (C1 rows), so the same article cited for two different posts is not counted as
    two different images."""
    page_urls = page_urls or {}
    paths = sorted(image_dir.glob("*.jpg"))
    rng = random.Random(seed)  # noqa: S311 - reproducible image edits, not security
    originals = []
    skipped_uninformative = 0
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
        except OSError:
            continue
        if not informative(img):  # the live pipeline never hashes these either
            skipped_uninformative += 1
            continue
        originals.append((p.name, img))
    hashes = {name: [(ph, dh) for _, ph, dh in hash_variants(img)] for name, img in originals}
    genuine: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for name, img in originals:
        for edit, edited in _edits(img, rng).items():
            ev = [(ph, dh) for _, ph, dh in hash_variants(edited)]
            genuine[edit].append(best_distance(hashes[name], ev))
    impostor: list[tuple[int, int]] = []
    names = [n for n, _ in originals]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            # Images from the same tweet's sources, or from the same page cited for two
            # posts, may legitimately be the same photo: not impostor pairs.
            if a.split("_")[0] == b.split("_")[0]:
                continue
            ua, ub = page_urls.get(int(a.split("_")[1])), page_urls.get(int(b.split("_")[1]))
            if ua and ua == ub:
                continue
            impostor.append(best_distance(hashes[a], hashes[b]))
    table = []
    for ph_t in (2, 4, 6, 8, 10, 12, 14, 16):
        for dh_t in (10, 12, 14, 16, 64):
            row: dict[str, Any] = {"phash_max": ph_t, "dhash_max": dh_t}
            for edit, ds in genuine.items():
                row[edit] = round(sum(1 for p, d in ds if p <= ph_t and d <= dh_t) / len(ds), 3) if ds else None
            fm = sum(1 for p, d in impostor if p <= ph_t and d <= dh_t)
            row["false_matches"] = fm
            row["false_match_rate"] = round(fm / len(impostor), 5) if impostor else None
            table.append(row)
    closest = sorted(impostor)[:10]
    return {
        "images": len(originals),
        "skipped_uninformative": skipped_uninformative,
        "impostor_pairs": len(impostor),
        "closest_impostor_distances": closest,
        "table": table,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mcnw eval components")
    p.add_argument("--labels", default="eval/dataset/labels.jsonl")
    p.add_argument("--private", default="eval/private/candidates.jsonl")
    p.add_argument("--images", default="eval/private/c3-images")
    p.add_argument("--max-pages", type=int, default=150)
    p.add_argument("--only", choices=["c1", "c2", "c3"], default=None)
    p.add_argument("--out", default="eval/results/components.json")
    args = p.parse_args(argv)
    labels = [json.loads(x) for x in Path(args.labels).read_text(encoding="utf-8").splitlines() if x.strip()]
    out_path = Path(args.out)
    result: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    fetcher = SafeFetcher(deadline_s=25)
    if args.only in (None, "c1"):
        result["c1_source_dating"] = c1_source_dating(labels, fetcher, args.max_pages, Path(args.images))
    if args.only in (None, "c2"):
        result["c2_note_checks"] = c2_note_checks(Path(args.private))
    if args.only in (None, "c3"):
        rows = (result.get("c1_source_dating") or {}).get("rows") or []
        page_urls = {i + 1: str(r.get("url", "")) for i, r in enumerate(rows)}
        result["c3_hash_thresholds"] = c3_hash_thresholds(Path(args.images), page_urls)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    summary = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("rows", "table")}
        for k, v in result.items()
        if isinstance(v, dict)
    }
    print(json.dumps(summary, indent=1, default=str), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
