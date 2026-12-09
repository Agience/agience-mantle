"""`/v2` serves a blob when `content.key` sits beside the store and `KEYS_DIR` holds none.

That is a normal layout: `KEYS_DIR` holds the node's service keys and the content cipher lives
with the store it encrypts (`db.backend.content_keys_dir`). The router asks the same resolver
`content_handle` opened the tier with, so the bytes come back and `read_blob` is handed the
directory that holds the key. Nothing below the HTTP layer is a double: the real `content_handle`
opens the real tier.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mantle.db import backend
from mantle.main import app
from mantle.routers import oci_router as mod
from mantle.shard.content import put_content
from mantle.shard.sqlite_store import FsContentStore

client = TestClient(app)

BODY = b'{"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json"}'
DIGEST = "sha256:" + hashlib.sha256(BODY).hexdigest()
REPO = "agience/agience-mantle"


@pytest.fixture
def key_beside_the_store(tmp_path: Path, monkeypatch):
    """A store whose `content.key` is in `<store>/keys`, and a `KEYS_DIR` that is another
    directory without one. Returns the directory that holds the key."""
    root = tmp_path / "store"
    content_keys = root / "keys"
    content_keys.mkdir(parents=True)
    put_content(FsContentStore(str(root / "cas")), content_keys, b"seed")   # mints content.key

    service_keys = tmp_path / "service-keys"
    service_keys.mkdir()
    monkeypatch.setenv("KEYS_DIR", str(service_keys))
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(root / "lattice.db"))
    monkeypatch.setattr(backend, "_CONTENT", None)       # open the tier under this test's paths

    tier = backend.content_handle()
    put_content(tier, str(content_keys), BODY, collection=REPO)
    assert not (service_keys / "content.key").exists()
    return content_keys


def test_an_oci_blob_is_served_with_content_key_in_its_own_directory(key_beside_the_store,
                                                                     monkeypatch):
    handed = []
    real_read_blob = mod.read_blob

    def _recording_read_blob(content_store, keys_dir, digest, **kw):
        handed.append(Path(keys_dir))
        return real_read_blob(content_store, keys_dir, digest, **kw)

    monkeypatch.setattr(mod, "read_blob", _recording_read_blob)

    r = client.get("/v2/%s/blobs/%s" % (REPO, DIGEST))
    assert r.status_code == 200, r.text
    assert r.content == BODY
    assert r.headers["Docker-Content-Digest"] == DIGEST
    assert handed == [key_beside_the_store]
    assert backend.content_keys_dir() == key_beside_the_store
