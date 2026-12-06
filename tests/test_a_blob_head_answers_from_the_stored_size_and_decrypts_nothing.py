"""A `HEAD` on a blob answers from the stored size and decrypts nothing; an over-cap push is refused.

A pull HEADs every layer before it fetches any. These tests ingest an image into the store a
deployed node has (`TieredContentStore` over a `FileContentCache`), then HEAD its large layer with
every decrypt path made to count and fail, and check the answer still carries the right
`Content-Length` and `Docker-Content-Digest`. GET still returns the body.

The ingest side is held to `MANTLE_MAX_CONTENT_BYTES`: a blob above it is refused with a 413-coded
`BlobTooLarge` naming the cap, both from its verified size and from a running total while it is read.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mantle.db.content_cache import FileContentCache
from mantle.main import app
from mantle.oci.address import digest_to_ref
from mantle.oci.layout import read_layout
from mantle.oci.store import BlobTooLarge, ingest_image
from mantle.routers import oci_router as router_mod
from mantle.shard.content import put_content
from mantle.shard.sqlite_store import FsContentStore

from ._oci_layout import make_layout

client = TestClient(app)

REPO = "agience/agience-mantle"
LARGE = 3 * 1024 * 1024


def _tiered(root: Path):
    """A real `TieredContentStore`, built the way `db.backend.content_handle` builds one."""
    from mantle.shard.sqlite_store import _open_content_tier, _open_lattice_content

    keys = root / "keys"
    keys.mkdir(parents=True, exist_ok=True)
    put_content(FsContentStore(str(root / "cas")), keys, b"seed")
    cache = _open_lattice_content(str(root), str(keys), str(root / "lattice.db"))
    tiered = _open_content_tier(cache, str(keys))
    assert type(tiered).__name__ == "TieredContentStore", type(tiered).__name__
    return tiered, keys


@pytest.fixture
def node_with_a_large_layer(tmp_path: Path, monkeypatch):
    """A tiered node that has ingested an image with a 3 MiB layer. Returns (store, layer blob)."""
    layout, _ = make_layout(tmp_path / "layout", layers=1, layer_bytes=LARGE)
    image = read_layout(layout)[0]
    tiered, keys = _tiered(tmp_path / "store")
    rec = ingest_image(tiered, keys, image, repository=REPO)
    layer = max(rec.blobs, key=lambda b: b.size)
    assert layer.size > LARGE and layer.stored

    monkeypatch.setattr(router_mod, "content_handle", lambda: tiered)
    monkeypatch.setenv("KEYS_DIR", str(keys))
    return tiered, layer


def test_head_on_a_large_blob_decrypts_nothing(node_with_a_large_layer, monkeypatch):
    _tiered_store, layer = node_with_a_large_layer
    calls = []

    def _counted(name):
        def _refuse(*_a, **_k):
            calls.append(name)
            raise AssertionError("HEAD reached %s" % name)
        return _refuse

    monkeypatch.setattr(router_mod, "read_blob", _counted("read_blob"))
    monkeypatch.setattr(FileContentCache, "_decrypt", _counted("FileContentCache._decrypt"))
    monkeypatch.setattr(FileContentCache, "get", _counted("FileContentCache.get"))

    r = client.head("/v2/%s/blobs/%s" % (REPO, layer.digest))

    assert r.status_code == 200, r.text
    assert r.content == b""
    assert r.headers["Content-Length"] == str(layer.size)
    assert r.headers["Docker-Content-Digest"] == layer.digest
    assert calls == [], "HEAD read or decrypted the blob: %s" % calls


def test_get_on_the_same_blob_still_returns_the_body(node_with_a_large_layer):
    _tiered_store, layer = node_with_a_large_layer
    r = client.get("/v2/%s/blobs/%s" % (REPO, layer.digest))
    assert r.status_code == 200, r.text
    assert len(r.content) == layer.size
    assert "sha256:" + hashlib.sha256(r.content).hexdigest() == layer.digest
    assert r.headers["Content-Length"] == str(layer.size)


def test_head_on_a_blob_this_node_does_not_hold_is_a_404(node_with_a_large_layer):
    r = client.head("/v2/%s/blobs/sha256:%s" % (REPO, "0" * 64))
    assert r.status_code == 404


def test_a_push_over_the_cap_is_refused_with_413_naming_the_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MANTLE_MAX_CONTENT_BYTES", "4096")
    layout, _ = make_layout(tmp_path / "layout", layers=1, layer_bytes=8192)
    image = read_layout(layout)[0]
    tiered, keys = _tiered(tmp_path / "store")
    layer = max(image.blobs, key=lambda b: b.size)

    with pytest.raises(BlobTooLarge) as exc:
        ingest_image(tiered, keys, image, repository=REPO)

    assert exc.value.status_code == 413
    assert "4096" in str(exc.value) and "MANTLE_MAX_CONTENT_BYTES" in str(exc.value)
    assert exc.value.digest == layer.digest
    assert not tiered.exists(digest_to_ref(layer.digest))


def test_a_blob_that_grows_after_it_was_verified_is_refused_while_read(tmp_path: Path, monkeypatch):
    """The running total holds the cap even when the verified size is under it."""
    layout, _ = make_layout(tmp_path / "layout", layers=1, layer_bytes=1024)
    image = read_layout(layout)[0]
    layer = max(image.blobs, key=lambda b: b.size)
    with open(layer.path, "ab") as fh:
        fh.write(bytes(8192))
    monkeypatch.setenv("MANTLE_MAX_CONTENT_BYTES", "4096")
    tiered, keys = _tiered(tmp_path / "store")

    with pytest.raises(BlobTooLarge) as exc:
        ingest_image(tiered, keys, image, repository=REPO)
    assert exc.value.size > 4096
    assert not tiered.exists(digest_to_ref(layer.digest))
