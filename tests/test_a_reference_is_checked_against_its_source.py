"""A content read of an artifact held by reference can check its source: with `check_source`, Mantle
fetches the source once and reports `reference_state`, `ok` while the bytes there hash to
`source_sha256`, `changed` once they do not, and `unreachable` once the source is gone. The check
only reads: the artifact's stored row, its vector included, is the same after a changed or missing
source as before. A source on a private address is not fetched unless the node allows it."""
from __future__ import annotations

import hashlib
import http.server
import json
import threading

import pytest

from mantle.routers import artifacts_router as artifacts
from mantle.services import content_reference
from mantle.services.acting_principal import acting_as
from mantle.services import workspace_service as ws

from .test_a_hyphenated_word_is_found_by_its_parts import _auth
from .test_an_artifact_may_hold_its_content_by_reference import WORKSPACE_CT, _make, _req
from .test_there_is_no_promotion_state import USER, real_node

BODY = b"the call as the system of record holds it"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


class _Source:
    """A source on loopback whose body the test sets, or takes away (`None` is a 404)."""

    def __init__(self):
        source = self
        self.body = BODY

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if source.body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(source.body)))
                self.end_headers()
                self.wfile.write(source.body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.uri = "http://127.0.0.1:%d/calls/42" % self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def source():
    s = _Source()
    yield s
    s.close()


async def _read(db, ref, **kw):
    with acting_as(USER, principal_type="user"):
        out = await artifacts.get_artifact_content(artifact_id=ref, request=_req(), auth=_auth(),
                                                   store_db=db, **kw)
    assert out.media_type == artifacts.CONTENT_REFERENCE_TYPE and "location" not in out.headers
    return json.loads(out.body)


def _row(db, ref):
    return dict(artifacts._find_artifact(db, ref))


async def _reference(db, uri, **extra):
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Calls").id
    return await _make(db, home, dict({"title": "Quarterly planning call", "source_uri": uri},
                                      **extra))


async def test_the_source_is_reported_ok_then_changed_then_unreachable(db, source, monkeypatch):
    monkeypatch.setenv("MANTLE_REFERENCE_FETCH_PRIVATE", "1")
    ref = await _reference(db, source.uri, source_sha256=hashlib.sha256(BODY).hexdigest())
    stored = _row(db, ref)

    first = await _read(db, ref, check_source=True)
    assert first["reference_state"] == "ok", first
    assert first["source_uri"] == source.uri

    source.body = b"the call after someone edited it"
    changed = await _read(db, ref, check_source=True)
    assert changed["reference_state"] == "changed", changed
    assert _row(db, ref) == stored, "a changed source changed what the artifact holds"

    source.body = None
    gone = await _read(db, ref, check_source=True)
    assert gone["reference_state"] == "unreachable", gone
    assert "404" in gone["reference_detail"]
    source.close()
    closed = await _read(db, ref, check_source=True)
    assert closed["reference_state"] == "unreachable", closed
    assert _row(db, ref) == stored, "a missing source changed what the artifact holds"


async def test_the_locator_is_fetched_when_there_is_one(db, source, monkeypatch):
    monkeypatch.setenv("MANTLE_REFERENCE_FETCH_PRIVATE", "1")
    ref = await _reference(db, "https://records.example.org/calls/42",
                           source_sha256=hashlib.sha256(BODY).hexdigest(),
                           content_locator=source.uri)
    assert (await _read(db, ref, check_source=True))["reference_state"] == "ok"


async def test_a_reference_with_no_hash_is_unverified(db, source, monkeypatch):
    monkeypatch.setenv("MANTLE_REFERENCE_FETCH_PRIVATE", "1")
    ref = await _reference(db, source.uri)
    assert (await _read(db, ref, check_source=True))["reference_state"] == "unverified"


async def test_without_the_check_nothing_is_fetched(db, monkeypatch):
    def refuse(uri):
        raise AssertionError("a plain read fetched the source")
    monkeypatch.setattr(content_reference, "fetch", refuse)
    ref = await _reference(db, "https://records.example.org/calls/42")
    assert await _read(db, ref) == {"source_uri": "https://records.example.org/calls/42"}


async def test_a_private_source_is_not_fetched_by_default(db, source, monkeypatch):
    monkeypatch.delenv("MANTLE_REFERENCE_FETCH_PRIVATE", raising=False)
    ref = await _reference(db, source.uri, source_sha256=hashlib.sha256(BODY).hexdigest())
    out = await _read(db, ref, check_source=True)
    assert out["reference_state"] == "unreachable"
    assert "private address" in out["reference_detail"]


async def test_a_node_that_fetches_nothing_reports_unreachable(db, source, monkeypatch):
    monkeypatch.setenv("MANTLE_REFERENCE_FETCH_PRIVATE", "1")
    monkeypatch.setenv("MANTLE_REFERENCE_FETCH", "off")
    ref = await _reference(db, source.uri, source_sha256=hashlib.sha256(BODY).hexdigest())
    out = await _read(db, ref, check_source=True)
    assert out["reference_state"] == "unreachable" and "does not fetch" in out["reference_detail"]


@pytest.mark.parametrize("uri", ["ftp://records.example.org/calls/42", "file:///etc/passwd"])
def test_only_http_and_https_are_fetched(uri):
    with pytest.raises(content_reference.SourceUnreachable):
        content_reference.fetch(uri)
