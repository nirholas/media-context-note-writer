"""Parse candidate source pages: publication dates, images, title, visible text.

Pure functions over HTML; no network. Uses only the standard library parser so a
hostile page cannot reach a third-party parser's attack surface.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlsplit

SNOWFLAKE_EPOCH_MS = 1288834974657
X_HOSTS = ("x.com", "twitter.com", "mobile.twitter.com", "www.x.com", "www.twitter.com", "mobile.x.com")
YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be")

_PUBLISHED_META = {
    "article:published_time",
    "og:published_time",
    "og:article:published_time",
    "datepublished",
    "uploaddate",
    "pubdate",
    "publishdate",
    "publish-date",
    "publish_date",
    "date",
    "dc.date",
    "dc.date.issued",
    "dc.date.created",
    "dcterms.created",
    "dcterms.issued",
    "sailthru.date",
    "parsely-pub-date",
    "article.published",
    "og:video:release_date",
    "citation_publication_date",
    "citation_date",
}
_IMAGE_META = {
    "og:image",
    "og:image:url",
    "og:image:secure_url",
    "twitter:image",
    "twitter:image:src",
    "thumbnailurl",
    "image",
}
_URL_DATE = re.compile(r"/(19[5-9]\d|20[0-3]\d)[/-](0[1-9]|1[0-2])[/-](0[1-9]|[12]\d|3[01])(?:/|-|$)")


def snowflake_time(post_id: str | int) -> datetime | None:
    try:
        n = int(post_id)
    except (TypeError, ValueError):
        return None
    if n < 30_000_000_000_000_000:  # ids before Nov 2010 are not snowflakes
        return None
    return datetime.fromtimestamp(((n >> 22) + SNOWFLAKE_EPOCH_MS) / 1000, tz=UTC)


def x_post_ref(url: str) -> tuple[str, str] | None:
    """(handle, post_id) for an X/Twitter status URL."""
    parts = urlsplit(url)
    if (parts.hostname or "").lower() not in X_HOSTS:
        return None
    m = re.match(r"^/([A-Za-z0-9_]{1,15}|i(?:/web)?)/status(?:es)?/(\d{5,25})", parts.path)
    if not m:
        return None
    return m.group(1).lower(), m.group(2)


def youtube_id(url: str) -> str | None:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None
    if host == "youtu.be":
        vid = parts.path.strip("/").split("/")[0]
    elif parts.path.startswith(("/shorts/", "/embed/", "/live/")):
        vid = parts.path.split("/")[2] if len(parts.path.split("/")) > 2 else ""
    else:
        vid = (parse_qs(parts.query).get("v") or [""])[0]
    return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid or "") else None


def youtube_thumbnails(video_id: str) -> list[str]:
    base = f"https://i.ytimg.com/vi/{video_id}"
    return [f"{base}/hqdefault.jpg", f"{base}/hq1.jpg", f"{base}/hq2.jpg", f"{base}/hq3.jpg"]


def parse_date(value: str) -> datetime | None:
    v = (value or "").strip()
    if not v:
        return None
    if re.fullmatch(r"\d{10}(\d{3})?", v):
        ts = int(v[:10])
        return datetime.fromtimestamp(ts, tz=UTC)
    v = v.replace("Z", "+00:00")
    for candidate in (v, v[:25], v[:19], v[:10]):
        try:
            dt = datetime.fromisoformat(candidate)
        except ValueError:
            continue
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    for fmt in ("%Y/%m/%d", "%Y%m%d", "%d %B %Y", "%B %d, %Y", "%b %d, %Y", "%a, %d %b %Y %H:%M:%S %z"):
        try:
            dt = datetime.strptime(v, fmt)
        except ValueError:
            continue
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return None


@dataclass
class ParsedPage:
    title: str = ""
    canonical: str = ""
    published: list[tuple[str, datetime]] = field(default_factory=list)  # (origin, date)
    images: list[str] = field(default_factory=list)
    text: str = ""
    credits: list[str] = field(default_factory=list)
    modified: list[datetime] = field(default_factory=list)


_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_ARTICLE_TYPES = {
    "newsarticle",
    "article",
    "reportagenewsarticle",
    "blogposting",
    "webpage",
    "videoobject",
    "imageobject",
    "socialmediaposting",
    "analysisnewsarticle",
    "backgroundnewsarticle",
    "photograph",
    "mediaobject",
    "liveblogposting",
}


class _Parser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.page = ParsedPage()
        self._skip_depth = 0
        self._in_title = False
        self._in_jsonld = False
        self._jsonld_buf: list[str] = []
        self._text: list[str] = []
        self._first_time: str | None = None
        # Open non-void elements: (tag, hidden). Text inside a hidden element is not page
        # text: raters cannot see it, so it must not be able to support a note.
        self._open: list[tuple[str, bool]] = []

    def _abs(self, url: str | None) -> str | None:
        if not url:
            return None
        url = url.strip()
        if url.startswith("data:"):
            return None
        absolute = urljoin(self.base, url)
        return absolute if absolute.startswith(("http://", "https://")) else None

    def _add_image(self, url: str | None) -> None:
        a = self._abs(url)
        if a and a not in self.page.images and len(self.page.images) < 40:
            self.page.images.append(a)

    def _hidden(self) -> bool:
        return bool(self._open) and self._open[-1][1]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag not in _VOID and tag not in ("script", "style", "noscript", "template", "svg"):
            style = re.sub(r"\s+", "", a.get("style", "").lower())
            hidden = (
                self._hidden()
                or "hidden" in a
                or a.get("aria-hidden", "").lower() == "true"
                or "display:none" in style
                or "visibility:hidden" in style
                or "font-size:0" in style
                or "opacity:0;" in style + ";"
            )
            self._open.append((tag, hidden))
        if tag in ("script", "style", "noscript", "template", "svg"):
            if tag == "script" and "ld+json" in a.get("type", "").lower():
                self._in_jsonld = True
                self._jsonld_buf = []
            else:
                self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower().strip()
            content = a.get("content", "")
            if key in _PUBLISHED_META:
                dt = parse_date(content)
                if dt:
                    self.page.published.append((f"meta:{key}", dt))
            if key in _IMAGE_META:
                self._add_image(content)
        elif tag == "link":
            rel = a.get("rel", "").lower()
            if "canonical" in rel and a.get("href"):
                self.page.canonical = self._abs(a.get("href")) or ""
            if "image_src" in rel:
                self._add_image(a.get("href"))
        elif tag == "time" and a.get("datetime") and self._first_time is None:
            self._first_time = a["datetime"]
        elif tag in ("img", "source"):
            src = a.get("src") or a.get("data-src") or a.get("data-original") or ""
            if not src and a.get("srcset"):
                src = a["srcset"].split(",")[0].strip().split(" ")[0]
            if tag == "img" or a.get("type", "").startswith("image"):
                self._add_image(src)
        elif tag == "video" and a.get("poster"):
            self._add_image(a.get("poster"))
        if tag in ("p", "br", "div", "li", "h1", "h2", "h3", "figcaption", "tr"):
            self._text.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag not in _VOID and any(t == tag for t, _ in self._open):
            while self._open:
                t, _ = self._open.pop()
                if t == tag:
                    break
        if tag == "script" and self._in_jsonld:
            self._in_jsonld = False
            self._consume_jsonld("".join(self._jsonld_buf))
            return
        if tag in ("script", "style", "noscript", "template", "svg") and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_jsonld:
            if sum(len(x) for x in self._jsonld_buf) < 500_000:
                self._jsonld_buf.append(data)
            return
        if self._skip_depth:
            return
        if self._in_title:
            self.page.title = (self.page.title + data).strip()[:300]
            return
        if self._hidden():
            return
        if sum(len(x) for x in self._text) < 400_000:
            self._text.append(data)

    def _consume_jsonld(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return
        # Dates only from top-level nodes (the document itself, or items of a top-level
        # @graph): nested nodes are related articles, live-blog entries, comments...
        top: list[object] = data if isinstance(data, list) else [data]
        expanded: list[object] = []
        for node in top:
            if isinstance(node, dict) and isinstance(node.get("@graph"), list):
                expanded.extend(node["@graph"])
            else:
                expanded.append(node)
        for node in expanded[:50]:
            if not isinstance(node, dict):
                continue
            types = node.get("@type")
            tset = {str(t).lower() for t in (types if isinstance(types, list) else [types])}
            if tset & _ARTICLE_TYPES:
                for key in ("datePublished", "uploadDate", "dateCreated"):
                    val = node.get(key)
                    if isinstance(val, str):
                        dt = parse_date(val)
                        if dt:
                            self.page.published.append((f"jsonld:{key}", dt))
                val = node.get("dateModified")
                if isinstance(val, str):
                    dt = parse_date(val)
                    if dt:
                        self.page.modified.append(dt)
            for key in ("image", "thumbnailUrl", "contentUrl"):
                val = node.get(key)
                vals = val if isinstance(val, list) else [val]
                for v in vals[:5]:
                    if isinstance(v, str):
                        self._add_image(v)
                    elif isinstance(v, dict) and isinstance(v.get("url"), str):
                        self._add_image(v["url"])
            for key in ("creditText", "copyrightHolder", "author", "creator"):
                val = node.get(key)
                if isinstance(val, str):
                    self.page.credits.append(val[:200])
                elif isinstance(val, dict) and isinstance(val.get("name"), str):
                    self.page.credits.append(str(val["name"])[:200])

    def finish(self, url: str) -> ParsedPage:
        text = "".join(self._text)
        text = re.sub(r"[ \t\u00a0]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text).strip()
        self.page.text = text[:60_000]
        m = _URL_DATE.search(urlsplit(url).path)
        if m:
            dt = parse_date(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
            if dt:
                self.page.published.append(("url_path", dt))
        if self._first_time and not self.page.published:
            dt = parse_date(self._first_time)
            if dt:
                self.page.published.append(("time_tag", dt))
        return self.page


def parse_page(html: str, url: str) -> ParsedPage:
    parser = _Parser(url)
    try:
        parser.feed(html[:3_000_000])
        parser.close()
    except (AssertionError, ValueError):  # malformed markup: keep what was parsed
        pass
    return parser.finish(url)


_PRIORITY = ("jsonld:datePublished", "jsonld:uploadDate", "meta:", "jsonld:dateCreated", "url_path", "time_tag")


def choose_published(candidates: list[tuple[str, datetime]]) -> datetime | None:
    """Earliest date from the most trustworthy class of candidates present."""
    for prefix in _PRIORITY:
        group = [dt for origin, dt in candidates if origin.startswith(prefix)]
        if group:
            return min(group)
    return None


_SLDS = {"co", "com", "org", "net", "gov", "ac", "edu", "ne", "or", "go", "gob", "nic", "mil"}


def registrable_domain(url_or_host: str) -> str:
    host = (urlsplit(url_or_host).hostname or url_or_host).lower().rstrip(".")
    labels = [x for x in host.split(".") if x]
    if len(labels) >= 3 and labels[-2] in _SLDS and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def unwrap_url(url: str) -> str:
    """The original URL behind archive and AMP-cache wrappers."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host in ("web.archive.org", "archive.org"):
        m = re.match(r"^/web/[0-9a-z_*]+/(https?://.+)$", parts.path + (("?" + parts.query) if parts.query else ""))
        if m:
            return m.group(1)
    if host.endswith(".cdn.ampproject.org"):
        m = re.match(r"^/[a-z]/(?:s/)?(.+)$", parts.path)
        if m:
            return "https://" + m.group(1)
    if host in ("archive.ph", "archive.today", "archive.is"):
        m = re.match(r"^/[^/]+/(https?://.+)$", parts.path)
        if m:
            return m.group(1)
    return url


def source_identity(url: str, x_author: str | None = None) -> str:
    """Independence key. X posts: the verified author when known, else the post id (so
    the same post under different handles in the URL is one source). Web pages: the
    registrable domain of the unwrapped URL (archive and AMP copies are the original)."""
    ref = x_post_ref(url)
    if ref:
        return f"x:@{x_author.lower()}" if x_author else f"x:post:{ref[1]}"
    return registrable_domain(unwrap_url(url))
