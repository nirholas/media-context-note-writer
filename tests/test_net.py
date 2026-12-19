from __future__ import annotations

import http.server
import threading
from typing import Any

import pytest

from mcnw.safety.net import (
    X_MEDIA_POLICY,
    FetchError,
    SafeFetcher,
    UrlPolicy,
    is_public_ip,
    validate_url,
)


@pytest.mark.parametrize(
    "url,reason",
    [
        ("http://127.0.0.1/", "address_blocked"),
        ("http://10.0.0.5/", "address_blocked"),
        ("http://169.254.169.254/latest/meta-data", "address_blocked"),
        ("http://[::1]/", "address_blocked"),
        ("http://[::ffff:127.0.0.1]/", "address_blocked"),
        ("http://0x7f000001/", "address_blocked"),
        ("http://2130706433/", "address_blocked"),
        ("http://localhost/", "host_blocked"),
        ("http://metadata.google.internal/", "host_blocked"),
        ("file:///etc/passwd", "scheme_blocked"),
        ("gopher://example.com/", "scheme_blocked"),
        ("ftp://example.com/", "scheme_blocked"),
        ("http://user:pw@example.com/", "userinfo_blocked"),
        ("http://example.com:22/", "port_blocked"),
        ("http://exa mple.com/", "bad_url"),
        ("https://", "bad_url"),
    ],
)
def test_validate_url_blocks(url: str, reason: str) -> None:
    with pytest.raises(FetchError) as exc:
        validate_url(url, UrlPolicy(resolve=False))
    assert exc.value.reason == reason


def test_public_ip_rules() -> None:
    assert is_public_ip("8.8.8.8")
    for bad in (
        "127.0.0.1",
        "10.1.2.3",
        "192.168.1.1",
        "172.16.0.1",
        "100.64.0.1",
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fc00::1",
        "::ffff:10.0.0.1",
        "224.0.0.1",
        "not-an-ip",
    ):
        assert not is_public_ip(bad), bad


def test_x_media_policy_host_allowlist() -> None:
    with pytest.raises(FetchError) as exc:
        validate_url("https://evil.example/pic.jpg", X_MEDIA_POLICY)
    assert exc.value.reason == "host_not_allowed"
    with pytest.raises(FetchError):
        validate_url("http://pbs.twimg.com/media/x.jpg", X_MEDIA_POLICY)  # https only
    with pytest.raises(FetchError):
        validate_url("https://pbs.twimg.com.evil.example/x.jpg", X_MEDIA_POLICY)


def test_dns_resolution_to_private_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def fake_getaddrinfo(host: str, port: int, *a: Any, **k: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(FetchError) as exc:
        validate_url("https://rebind.example/", UrlPolicy())
    assert exc.value.reason == "address_blocked"


class _Handler(http.server.BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self) -> None:
        type(self).hits += 1
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"secret internal data")

    def log_message(self, *a: Any) -> None:
        return


def test_connection_guard_blocks_private_peer_even_when_validation_is_bypassed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS rebinding: the name passed validation but the socket lands on 127.0.0.1.
    The guarded connection must refuse before any request byte is sent."""
    from mcnw.safety import net

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        _Handler.hits = 0
        monkeypatch.setattr(net, "validate_url", lambda url, policy: url)
        with pytest.raises(FetchError) as exc:
            SafeFetcher().fetch(f"http://127.0.0.1:{port}/", max_bytes=100)
        assert exc.value.reason == "address_blocked"
        assert _Handler.hits == 0
    finally:
        server.shutdown()


class _Resp:
    def __init__(self, status: int, headers: dict[str, str], chunks: list[bytes]) -> None:
        self.status_code = status
        self.headers = headers
        self._chunks = chunks
        self.is_redirect = status in (301, 302, 303, 307, 308) and "Location" in headers

    def iter_content(self, chunk_size: int = 1) -> Any:
        yield from self._chunks

    def close(self) -> None:
        return


class _Session:
    def __init__(self, responses: list[_Resp]) -> None:
        self.responses = responses
        self.urls: list[str] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _Resp:
        self.urls.append(url)
        return self.responses.pop(0)


def test_redirect_to_metadata_service_is_blocked() -> None:
    sess = _Session([_Resp(302, {"Location": "http://169.254.169.254/latest/meta-data"}, [])])
    f = SafeFetcher(UrlPolicy(resolve=False), session=sess)  # type: ignore[arg-type]
    with pytest.raises(FetchError) as exc:
        f.fetch("https://example.com/a", max_bytes=1000)
    assert exc.value.reason == "address_blocked"
    assert sess.urls == ["https://example.com/a"]


def test_redirect_limit() -> None:
    sess = _Session([_Resp(302, {"Location": f"https://example.com/{i}"}, []) for i in range(10)])
    f = SafeFetcher(UrlPolicy(resolve=False), session=sess, max_redirects=3)  # type: ignore[arg-type]
    with pytest.raises(FetchError) as exc:
        f.fetch("https://example.com/", max_bytes=1000)
    assert exc.value.reason == "too_many_redirects"


def test_body_cap_and_declared_length() -> None:
    sess = _Session([_Resp(200, {"Content-Type": "text/html"}, [b"x" * 600, b"x" * 600])])
    f = SafeFetcher(UrlPolicy(resolve=False), session=sess)  # type: ignore[arg-type]
    with pytest.raises(FetchError) as exc:
        f.fetch("https://example.com/", max_bytes=1000)
    assert exc.value.reason == "too_large"
    sess = _Session([_Resp(200, {"Content-Type": "text/html", "Content-Length": "999999"}, [b"x"])])
    f = SafeFetcher(UrlPolicy(resolve=False), session=sess)  # type: ignore[arg-type]
    with pytest.raises(FetchError) as exc:
        f.fetch("https://example.com/", max_bytes=1000)
    assert exc.value.reason == "too_large"


def test_content_type_allowlist() -> None:
    sess = _Session([_Resp(200, {"Content-Type": "image/svg+xml"}, [b"<svg/>"])])
    f = SafeFetcher(UrlPolicy(resolve=False), session=sess)  # type: ignore[arg-type]
    with pytest.raises(FetchError) as exc:
        f.fetch("https://example.com/x", max_bytes=1000, content_types=("image/jpeg", "image/png"))
    assert exc.value.reason == "content_type_blocked"


def test_proxies_from_environment_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcnw.safety.net import new_guarded_session

    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.1:3128")
    assert new_guarded_session().trust_env is False


# --------------------------------------------------------------------------- content encoding
# Live smoke test (2026-12-19): read1() returns bytes as they came off the wire, so every
# gzip page (Wikimedia Commons, most news sites) was parsed as compressed garbage.


class _Raw:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    def read1(self, amt: int = -1) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


class _RawResp(_Resp):
    def __init__(self, headers: dict[str, str], wire: bytes, step: int = 7000) -> None:
        super().__init__(200, headers, [])
        self.raw = _Raw([wire[i : i + step] for i in range(0, len(wire), step)])


def _gzip(data: bytes) -> bytes:
    import gzip

    return gzip.compress(data)


def _zlib(data: bytes, raw: bool = False) -> bytes:
    import zlib

    c = zlib.compressobj(wbits=-zlib.MAX_WBITS if raw else zlib.MAX_WBITS)
    return c.compress(data) + c.flush()


PAGE = b"<html><head><title>Floods</title></head><body>" + b"<p>Santiago, Chile, 2019.</p>" * 2000 + b"</body></html>"


@pytest.mark.parametrize(
    ("encoding", "wire"),
    [
        ("gzip", _gzip(PAGE)),
        ("x-gzip", _gzip(PAGE)),
        ("deflate", _zlib(PAGE)),
        ("deflate", _zlib(PAGE, raw=True)),
        ("identity", PAGE),
        ("", PAGE),
    ],
)
def test_compressed_bodies_are_decoded(encoding: str, wire: bytes) -> None:
    headers = {"Content-Type": "text/html", "Content-Encoding": encoding}
    sess = _Session([_RawResp(headers, wire)])
    res = SafeFetcher(UrlPolicy(resolve=False), session=sess).fetch(  # type: ignore[arg-type]
        "https://example.com/", max_bytes=len(PAGE) + 10
    )
    assert res.body == PAGE


def test_gzip_bomb_stops_at_the_byte_cap() -> None:
    bomb = _gzip(b"\0" * (64 * 1024 * 1024))  # 64 MB of zeros, about 64 kB on the wire
    sess = _Session([_RawResp({"Content-Type": "text/html", "Content-Encoding": "gzip"}, bomb)])
    with pytest.raises(FetchError) as exc:
        SafeFetcher(UrlPolicy(resolve=False), session=sess).fetch(  # type: ignore[arg-type]
            "https://example.com/", max_bytes=1024 * 1024
        )
    assert exc.value.reason == "too_large"


@pytest.mark.parametrize(("encoding", "reason"), [("br", "unsupported_encoding"), ("gzip", "bad_encoding")])
def test_unknown_or_corrupt_encoding_is_refused(encoding: str, reason: str) -> None:
    sess = _Session([_RawResp({"Content-Type": "text/html", "Content-Encoding": encoding}, b"not compressed at all")])
    with pytest.raises(FetchError) as exc:
        SafeFetcher(UrlPolicy(resolve=False), session=sess).fetch(  # type: ignore[arg-type]
            "https://example.com/", max_bytes=1000
        )
    assert exc.value.reason == reason
