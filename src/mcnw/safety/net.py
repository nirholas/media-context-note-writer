"""SSRF-safe HTTP fetching.

Every outbound fetch of a URL that came from untrusted input (post media URLs, search
results, suggested sources, links in drafted notes) goes through :class:`SafeFetcher`.

Defences, in order:

1. The URL is parsed and checked: scheme allowlist, no userinfo, port allowlist,
   optional host allowlist, hostname present.
2. The hostname is resolved and every address must be globally routable.
3. The connection itself is guarded: our urllib3 connection classes check the peer
   address of the socket *after* connect and before any byte of the request is sent.
   This closes the DNS-rebinding gap between step 2 and the real connect.
4. Redirects are followed by hand, re-running steps 1 to 3 for every hop.
5. Bodies are streamed with a byte cap, a content-type allowlist and a wall-clock
   deadline. Environment proxies are ignored.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

DEFAULT_USER_AGENT = "media-context-note-writer/0.1 (+https://github.com/nirholas/media-context-note-writer)"


class FetchError(Exception):
    """Any refusal or failure while fetching. ``reason`` is a short machine code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


def is_public_ip(address: str) -> bool:
    """True only for globally routable unicast addresses."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv6Address) and ip.sixtofour is not None:
        ip = ip.sixtofour
    if isinstance(ip, ipaddress.IPv6Address) and ip.teredo is not None:
        return False
    return bool(
        ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_private
        and not ip.is_unspecified
    )


_LEGACY_NUMERIC = re.compile(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}")


def _host_matches(host: str, allowed: Iterable[str]) -> bool:
    host = host.lower().rstrip(".")
    for entry in allowed:
        entry = entry.lower().rstrip(".")
        if host == entry or host.endswith("." + entry):
            return True
    return False


@dataclass(frozen=True)
class UrlPolicy:
    """What a fetch is allowed to reach."""

    schemes: tuple[str, ...] = ("https", "http")
    ports: tuple[int, ...] = (80, 443)
    allowed_hosts: tuple[str, ...] | None = None
    blocked_hosts: tuple[str, ...] = ("localhost", "metadata.google.internal", "metadata")
    resolve: bool = True


def validate_url(url: str, policy: UrlPolicy) -> str:
    """Return the normalised URL or raise :class:`FetchError`."""
    if not isinstance(url, str) or len(url) > 2048:
        raise FetchError("bad_url", "not a string or longer than 2048 characters")
    if any(ch in url for ch in "\r\n\t\x00 "):
        raise FetchError("bad_url", "whitespace or control character in URL")
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise FetchError("bad_url", str(exc)) from exc
    scheme = parts.scheme.lower()
    if scheme not in policy.schemes:
        raise FetchError("scheme_blocked", scheme or "<none>")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise FetchError("userinfo_blocked", "credentials in URL")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise FetchError("bad_url", "no host")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise FetchError("bad_url", "invalid port") from exc
    if port not in policy.ports:
        raise FetchError("port_blocked", str(port))
    if _host_matches(host, policy.blocked_hosts) or host.endswith(".internal") or host.endswith(".local"):
        raise FetchError("host_blocked", host)
    if policy.allowed_hosts is not None and not _host_matches(host, policy.allowed_hosts):
        raise FetchError("host_not_allowed", host)
    literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    try:
        literal = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        literal = None
    if literal is None and _LEGACY_NUMERIC.fullmatch(host):
        # inet_aton forms such as 0x7f000001, 2130706433 or 127.1 that resolvers accept.
        try:
            literal = ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError as exc:
            raise FetchError("bad_url", "malformed numeric host") from exc
    if literal is not None:
        if not is_public_ip(str(literal)):
            raise FetchError("address_blocked", host)
    elif policy.resolve:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except (socket.gaierror, UnicodeError) as exc:
            raise FetchError("dns_failed", host) from exc
        addresses = {info[4][0] for info in infos}
        if not addresses:
            raise FetchError("dns_failed", host)
        bad = [a for a in addresses if not is_public_ip(str(a))]
        if bad:
            raise FetchError("address_blocked", f"{host} -> {sorted(bad)[0]}")
    return parts.geturl()


def _find_fetch_error(exc: BaseException) -> FetchError | None:
    """Find a FetchError raised inside urllib3 and wrapped by requests, if any."""
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, FetchError):
            return cur
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
        stack.extend(a for a in getattr(cur, "args", ()) if isinstance(a, BaseException))
        stack.extend([cur.__cause__, cur.__context__])
    return None


def _check_peer(sock: socket.socket) -> None:
    peer = sock.getpeername()[0]
    if not is_public_ip(str(peer)):
        sock.close()
        raise FetchError("address_blocked", f"connected peer {peer}")


class _GuardedHTTPConnection(HTTPConnection):
    def _new_conn(self) -> socket.socket:
        sock = super()._new_conn()
        _check_peer(sock)
        return sock


class _GuardedHTTPSConnection(HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        sock = super()._new_conn()
        _check_peer(sock)
        return sock


class _GuardedHTTPPool(HTTPConnectionPool):
    ConnectionCls = _GuardedHTTPConnection


class _GuardedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _GuardedHTTPSConnection


class GuardedAdapter(HTTPAdapter):
    """requests adapter whose sockets must connect to public addresses."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _GuardedHTTPPool,
            "https": _GuardedHTTPSPool,
        }

    def proxy_manager_for(self, *args: Any, **kwargs: Any) -> Any:
        raise FetchError("proxy_blocked", "proxies are not used for untrusted fetches")


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int
    content_type: str
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    redirects: list[str] = field(default_factory=list)


def new_guarded_session(user_agent: str = DEFAULT_USER_AGENT) -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # ignore HTTP(S)_PROXY, .netrc
    adapter = GuardedAdapter(max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    return session


class _Decoder:
    """Content-Encoding decoder with bounded output per step. ``read1`` hands us the
    bytes as they came off the wire (urllib3 does not decode them on this path), so a
    gzip page would otherwise be parsed as compressed garbage. Each call to
    :meth:`feed` yields pieces of at most ``_PIECE`` bytes, so the caller's byte cap
    stops a decompression bomb after at most one piece past the cap."""

    _PIECE = 65536

    def __init__(self, encoding: str) -> None:
        enc = encoding.strip().lower()
        self._raw_deflate_fallback = False
        self._z: Any = None
        if enc in ("", "identity"):
            return
        if enc in ("gzip", "x-gzip"):
            self._z = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif enc == "deflate":
            # RFC 9110 deflate is zlib-wrapped; some servers send raw deflate.
            self._z = zlib.decompressobj(zlib.MAX_WBITS)
            self._raw_deflate_fallback = True
        else:
            raise FetchError("unsupported_encoding", enc[:40])
        self._started = False

    def feed(self, data: bytes) -> Any:
        if self._z is None:
            yield data
            return
        while data:
            try:
                piece = self._z.decompress(data, self._PIECE)
            except zlib.error as exc:
                if self._raw_deflate_fallback and not self._started:
                    self._z = zlib.decompressobj(-zlib.MAX_WBITS)
                    self._raw_deflate_fallback = False
                    continue
                raise FetchError("bad_encoding", str(exc)[:80]) from exc
            self._started = True
            data = self._z.unconsumed_tail
            if piece:
                yield piece

    def finish(self) -> bytes:
        if self._z is None:
            return b""
        try:
            return bytes(self._z.flush())
        except zlib.error as exc:
            raise FetchError("bad_encoding", str(exc)[:80]) from exc


def _bounded_chunks(resp: requests.Response) -> Any:
    """Yield decoded body bytes one socket read at a time, so the caller's deadline check
    runs after every read. ``iter_content`` would block until a full chunk arrived,
    letting a server that drips one byte every few seconds hold the writer for days;
    each ``read1`` returns after at most one recv, which itself is bounded by the read
    timeout. ``read1`` returns undecoded bytes, so Content-Encoding is undone here."""
    raw = getattr(resp, "raw", None)
    read1 = getattr(raw, "read1", None)
    if read1 is None:  # test doubles and exotic transports (iter_content decodes itself)
        yield from resp.iter_content(chunk_size=8192)
        return
    decoder = _Decoder(resp.headers.get("Content-Encoding", ""))
    while True:
        chunk = read1(65536)
        if not chunk:
            tail = decoder.finish()
            if tail:
                yield tail
            return
        yield from decoder.feed(chunk)


class SafeFetcher:
    """Fetch untrusted URLs with every guard on."""

    def __init__(
        self,
        policy: UrlPolicy | None = None,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
        deadline_s: float = 30.0,
        max_redirects: int = 5,
        user_agent: str = DEFAULT_USER_AGENT,
        session: requests.Session | None = None,
    ) -> None:
        self.policy = policy or UrlPolicy()
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.deadline_s = deadline_s
        self.max_redirects = max_redirects
        self.session = session or new_guarded_session(user_agent)

    def fetch(
        self,
        url: str,
        *,
        max_bytes: int,
        content_types: tuple[str, ...] | None = None,
        method: str = "GET",
        policy: UrlPolicy | None = None,
        headers: dict[str, str] | None = None,
    ) -> FetchResult:
        policy = policy or self.policy
        started = time.monotonic()
        current = validate_url(url, policy)
        redirects: list[str] = []
        for _hop in range(self.max_redirects + 1):
            try:
                resp = self.session.request(
                    method,
                    current,
                    stream=True,
                    allow_redirects=False,
                    timeout=(self.connect_timeout, self.read_timeout),
                    headers=headers,
                )
            except FetchError:
                raise
            except requests.RequestException as exc:
                cause = _find_fetch_error(exc)
                if cause is not None:
                    raise cause from exc
                raise FetchError("network_error", type(exc).__name__) from exc
            try:
                if resp.is_redirect:
                    location = resp.headers.get("Location", "")
                    if not location:
                        raise FetchError("bad_redirect", "missing Location")
                    nxt = urljoin(current, location)
                    current = validate_url(nxt, policy)
                    redirects.append(current)
                    continue
                return self._read_body(url, current, resp, max_bytes, content_types, started, redirects)
            finally:
                resp.close()
        raise FetchError("too_many_redirects", str(self.max_redirects))

    def _read_body(
        self,
        url: str,
        final_url: str,
        resp: requests.Response,
        max_bytes: int,
        content_types: tuple[str, ...] | None,
        started: float,
        redirects: list[str],
    ) -> FetchResult:
        ctype = resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if (
            content_types is not None
            and resp.status_code == 200
            and not any(ctype == ct or (ct.endswith("/") and ctype.startswith(ct)) for ct in content_types)
        ):
            raise FetchError("content_type_blocked", ctype or "<none>")
        declared = resp.headers.get("Content-Length")
        if declared is not None and declared.isdigit() and int(declared) > max_bytes:
            raise FetchError("too_large", f"declared {declared} > {max_bytes}")
        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in _bounded_chunks(resp):
                total += len(chunk)
                if total > max_bytes:
                    raise FetchError("too_large", f"> {max_bytes} bytes")
                if time.monotonic() - started > self.deadline_s:
                    raise FetchError("deadline", f"> {self.deadline_s}s")
                chunks.append(chunk)
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as exc:
            raise FetchError("network_error", type(exc).__name__) from exc
        return FetchResult(
            url=url,
            final_url=final_url,
            status=resp.status_code,
            content_type=ctype,
            body=b"".join(chunks),
            headers=dict(resp.headers.items()),
            redirects=redirects,
        )


X_MEDIA_POLICY = UrlPolicy(schemes=("https",), ports=(443,), allowed_hosts=("pbs.twimg.com", "video.twimg.com"))
PUBLIC_WEB_POLICY = UrlPolicy(schemes=("https", "http"), ports=(80, 443))
