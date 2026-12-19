"""A body no key on this node opens is tried once, said once, and tried again only after a wait,
so a key that arrives opens it then (B-9192).

On prod the Board's reads met 33 bodies whose key the node did not hold, about four times a second:
each read unwrapped keys again, failed, and logged a full traceback, twice per read through
`_find_artifact`. A body that did not open is now held back (`doc_boundary._unopened`): a read
inside its wait is refused at once, with the reason it failed, and nothing more is logged.
"""
from __future__ import annotations

import logging

import pytest

from mantle.db import backoff, doc_boundary
from mantle.search.mantle.custody import MasterKeyUnavailable


@pytest.fixture
def store(monkeypatch):
    """An object store with one sealed body, whose key is not on this node until `key_arrives`."""
    calls = []
    state = {"key": False}

    def get_bytes_decrypted(content_key, principal, **kw):
        calls.append(principal)
        if not state["key"]:
            raise MasterKeyUnavailable("no master key for this collection on this node")
        return b"the body"

    monkeypatch.setattr("mantle.services.content_service.get_bytes_decrypted", get_bytes_decrypted)
    monkeypatch.setattr("mantle.services.content_crypto.refuse_a_narrowed_read", lambda: None)
    clock = {"now": 1000.0}
    monkeypatch.setattr(backoff.time, "monotonic", lambda: clock["now"])
    return calls, state, clock


def _doc():
    return {"id": "a-1", "content_ref": "cas/0123abcd", "created_by": "person-1",
            "context": {"content_key": "k/0123abcd"}}


def test_a_body_that_did_not_open_is_not_tried_again_inside_its_wait(store, caplog):
    calls, state, clock = store
    with caplog.at_level(logging.INFO):
        with pytest.raises(doc_boundary.ContentDecryptionError):
            doc_boundary._decrypt_body(_doc(), strict=True)
        tried = len(calls)                       # each candidate key, once
        assert tried >= 1
        for _ in range(4):
            with pytest.raises(doc_boundary.ContentDecryptionError, match="MasterKeyUnavailable"):
                doc_boundary._decrypt_body(_doc(), strict=True)
    assert len(calls) == tried, "the next four reads are refused at once, untried"
    assert caplog.text.count("content hydration failed") == 1, "and said once"

    listed = _doc()
    doc_boundary._decrypt_body(listed, strict=False)
    assert listed["content"] == "" and len(calls) == tried, "a list read drops the body, untried"

    state["key"] = True
    clock["now"] += doc_boundary._unopened.first
    opened = _doc()
    doc_boundary._decrypt_body(opened, strict=True)
    assert opened["content"] == "the body", "after its wait, the key that arrived opens it"
    assert not doc_boundary._unopened._held, "and nothing is held for it now"


def test_find_artifact_says_an_unopened_body_in_one_line(monkeypatch, caplog):
    from mantle.routers import artifacts_router

    def refused(doc, *a, **kw):
        raise doc_boundary.ContentDecryptionError("artifact content is addressed at cas/x but "
                                                  "could not be read")

    monkeypatch.setattr("mantle.db.backend._decrypt_artifact_content", refused)
    monkeypatch.setattr("mantle.db.backend.get_raw_artifact", lambda db, i: {"id": i})
    monkeypatch.setattr("mantle.db.backend.find_newest_by_root", lambda db, i: {"id": i})
    with caplog.at_level(logging.INFO):
        assert artifacts_router._find_artifact(None, "a-1") is None
    assert "Traceback" not in caplog.text and "content not opened" in caplog.text
