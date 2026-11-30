"""A narrowed delegation's refused body is refused before it is read.

Crystal lists through `/artifacts/visible` on a persona delegation, which opens no person's key.
Each row's body was read from the content tier once for each key candidate, and only then refused,
so a page of 28 collections spent seconds reading bodies nobody could open.
"""
from __future__ import annotations

import pytest

from mantle.db import doc_boundary
from mantle.services import content_service
from mantle.services.acting_principal import KeyCustodyDenied, acting_as


def _row():
    return {"id": "a", "root_id": "a", "content": "", "content_ref": "cas/a",
            "collection_id": "col-1", "created_by": "alice"}


def _reads(monkeypatch):
    seen = []

    def read(*a, **k):
        seen.append(k.get("cas_ref"))
        return b"plain"
    monkeypatch.setattr(content_service, "get_bytes_decrypted", read)
    return seen


def test_a_narrowed_list_drops_the_body_without_reading_it(monkeypatch):
    seen = _reads(monkeypatch)
    row = _row()
    with acting_as("alice", principal_type="user", narrowed="crystal"):
        doc_boundary._decrypt_body(row, strict=False)
    assert seen == [] and not row.get("content")


def test_a_narrowed_single_read_still_refuses(monkeypatch):
    seen = _reads(monkeypatch)
    with acting_as("alice", principal_type="user", narrowed="crystal"),             pytest.raises(doc_boundary.ContentDecryptionError) as refused:
        doc_boundary._decrypt_body(_row(), strict=True)
    assert seen == [] and isinstance(refused.value.__cause__, KeyCustodyDenied)


def test_the_person_s_own_read_still_reads_the_body(monkeypatch):
    seen = _reads(monkeypatch)
    row = _row()
    with acting_as("alice", principal_type="user"):
        doc_boundary._decrypt_body(row, strict=True)
    assert seen == ["cas/a"] and row["content"] == "plain"


@pytest.mark.parametrize("strict", [False, True])
def test_a_refused_body_logs_no_warning(monkeypatch, caplog, strict):
    """A persona checking access to each platform operator reads each without its body. That is
    the rule working, so it logs no warning and no traceback, list or single read."""
    _reads(monkeypatch)
    caplog.set_level("DEBUG")
    with acting_as("alice", principal_type="user", narrowed="crystal"):
        try:
            doc_boundary._decrypt_body(_row(), strict=strict)
        except doc_boundary.ContentDecryptionError:
            assert strict
    loud = [r for r in caplog.records if r.levelno >= 30]
    assert loud == [], [r.getMessage() for r in loud]
    assert not any(r.exc_info for r in caplog.records)
    assert sum("reads no body" in r.getMessage() for r in caplog.records) == 1
