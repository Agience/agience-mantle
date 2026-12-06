"""Check an artifact held by reference against its source.

An artifact may hold its content by reference: `context.source_uri` names where the content lives,
`context.source_sha256` the writer's SHA-256 of the bytes there, and `context.content_locator` an
address to fetch them by. `check` fetches the bytes once and says whether the reference still holds:

- `ok`: the source answered and its bytes hash to `source_sha256`.
- `changed`: the source answered with other bytes.
- `unreachable`: the source did not answer with bytes (refused, an error status, a redirect, too
  large, too slow, or an address this node may not fetch).
- `unverified`: the source answered, but the artifact states no `source_sha256` to compare with.

The check only reads. It never writes the artifact, its context or its vector, so a source that
changed or went away leaves what the artifact holds as it was, and the reader decides what to do.

The fetch is plain http or https, one request, no redirects followed, at most `MAX_BYTES` within
`TIMEOUT_S`. The address is resolved first, and every address the name resolves to must be a
public one (`ipaddress.is_global`); the connection then goes to that resolved address, so the name
cannot resolve to another one between the check and the connection. A node whose sources are on
its own network sets `MANTLE_REFERENCE_FETCH_PRIVATE=1` to allow private addresses, and a node
that fetches nothing sets `MANTLE_REFERENCE_FETCH=off`, which reports every source `unreachable`.
"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import os
import socket
import ssl
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlsplit

OK, CHANGED, UNREACHABLE, UNVERIFIED = "ok", "changed", "unreachable", "unverified"

MAX_BYTES = 64 * 1024 * 1024
TIMEOUT_S = 10.0


class SourceUnreachable(Exception):
    """The source gave no bytes; the message says why, without the address's credentials."""


def _allow_private() -> bool:
    return os.environ.get("MANTLE_REFERENCE_FETCH_PRIVATE", "").strip().lower() in ("1", "true", "yes")


def _resolve(host: str, port: int) -> str:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise SourceUnreachable("the source's host does not resolve") from e
    addresses = [info[4][0] for info in infos]
    if not addresses:
        raise SourceUnreachable("the source's host does not resolve")
    if not _allow_private():
        for a in addresses:
            if not ipaddress.ip_address(a.split("%")[0]).is_global:
                raise SourceUnreachable(
                    "the source's host is a private address this node does not fetch")
    return addresses[0]


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float):
        super().__init__(host, port, timeout=timeout)
        self._address = address

    def connect(self):
        self.sock = socket.create_connection((self._address, self.port), self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, address: str, timeout: float):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._address = address

    def connect(self):
        sock = socket.create_connection((self._address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def fetch(uri: str) -> bytes:
    """The bytes at `uri`, or `SourceUnreachable`."""
    if os.environ.get("MANTLE_REFERENCE_FETCH", "").strip().lower() in ("off", "0", "false", "no"):
        raise SourceUnreachable("this node does not fetch sources (MANTLE_REFERENCE_FETCH=off)")
    parts = urlsplit(uri)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SourceUnreachable("this node fetches only http and https sources")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    address = _resolve(parts.hostname, port)
    conn_type = _PinnedHTTPS if parts.scheme == "https" else _PinnedHTTP
    conn = conn_type(parts.hostname, port, address, TIMEOUT_S)
    path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
    try:
        conn.request("GET", path, headers={"Accept": "*/*"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise SourceUnreachable("the source answered %d" % resp.status)
        length = resp.getheader("Content-Length")
        if length and length.isdigit() and int(length) > MAX_BYTES:
            raise SourceUnreachable("the source is larger than this node fetches")
        body = resp.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise SourceUnreachable("the source is larger than this node fetches")
        return body
    except (OSError, http.client.HTTPException) as e:
        raise SourceUnreachable("the source did not answer") from e
    finally:
        conn.close()


def check(ctx: Dict[str, Any], fetcher: Optional[Callable[[str], bytes]] = None) -> Dict[str, Any]:
    """The reference in `ctx` with `reference_state` (and `reference_detail` when the source gave
    no bytes). It fetches `content_locator` when there is one, else `source_uri`."""
    out: Dict[str, Any] = {k: ctx[k] for k in ("source_uri", "source_sha256", "content_locator")
                           if ctx.get(k)}
    state, detail = _state(ctx, fetcher or fetch)
    out["reference_state"] = state
    if detail:
        out["reference_detail"] = detail
    return out


def _state(ctx: Dict[str, Any], fetcher: Callable[[str], bytes]) -> Tuple[str, Optional[str]]:
    try:
        body = fetcher(ctx.get("content_locator") or ctx["source_uri"])
    except SourceUnreachable as e:
        return UNREACHABLE, str(e)
    want = ctx.get("source_sha256")
    if not want:
        return UNVERIFIED, None
    return (OK if hashlib.sha256(body).hexdigest() == want else CHANGED), None
