"""A write whose sealing step finds the store's write lock held answers as a busy store (503 with
Retry-After, nothing written, safe to send again), not as content encryption unavailable. On prod
one Board note failed this way: minting a collection key raised StoreBusy, and the seal relabelled
it as an encryption failure. A real sealing failure still refuses to write plaintext."""
from __future__ import annotations

import os
import sqlite3
import threading
import time

import pytest

from mantle.db import doc_boundary
from mantle.db.seq import StoreBusy
from mantle.services import content_crypto, content_service


def _busy(*_a, **_k):
    raise StoreBusy("the store is busy with another write; nothing was written.")


def _broken(*_a, **_k):
    raise RuntimeError("no key")


def test_a_body_whose_key_waits_on_the_store_is_busy_not_unencryptable(monkeypatch):
    monkeypatch.setattr(content_crypto, "encrypt_content", _busy)
    with pytest.raises(StoreBusy):
        content_service.put_bytes_encrypted("artifacts/a.content", b"text", "text/plain", "ann")
    monkeypatch.setattr(content_crypto, "encrypt_content", _broken)
    with pytest.raises(content_service.ContentEncryptionError):
        content_service.put_bytes_encrypted("artifacts/a.content", b"text", "text/plain", "ann")


def test_an_inline_body_whose_key_waits_on_the_store_is_busy_not_unencryptable(monkeypatch):
    monkeypatch.setattr(doc_boundary, "seal_content_fields", lambda doc: None)
    monkeypatch.setattr(content_crypto, "encrypt_content", _busy)
    with pytest.raises(StoreBusy):
        doc_boundary.encrypt_artifact_content({"id": "a", "content": "text", "created_by": "ann"})
    monkeypatch.setattr(content_crypto, "encrypt_content", _broken)
    with pytest.raises(doc_boundary.ContentEncryptionError):
        doc_boundary.encrypt_artifact_content({"id": "a", "content": "text", "created_by": "ann"})


def test_a_core_write_waits_for_a_held_write_lock_rather_than_failing(tmp_path):
    from mantle.core.service import Core
    from mantle.core.store import Store

    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    try:
        ann = core.session("ann")
        doc = ann.create(content_type="text/markdown", context={"title": "Note"}, content="first")
        holder = sqlite3.connect(str(tmp_path / "core.db"), isolation_level=None, check_same_thread=False)
        holder.execute("BEGIN IMMEDIATE")
        threading.Timer(0.5, lambda: holder.execute("COMMIT")).start()
        t0 = time.monotonic()
        got = ann.update(doc["id"], content="second")
        assert got["content"] == "second" and time.monotonic() - t0 >= 0.4
        holder.close()
    finally:
        core.store.close()
