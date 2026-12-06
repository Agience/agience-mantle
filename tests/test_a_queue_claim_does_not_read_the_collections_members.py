"""A claim on a queue costs the same however many members the collection holds.

A Board is a collection of thousands of tickets, and every claim runs under the store's single
writer. The top item is picked in one statement over the collection's edges joined to the work
rows, and a named claim tests its one item with an indexed read of the edges between the two, so
neither reads the collection's member list (`edges_of(collection, out)`), and the statements a claim
sends are the same for a queue of 50 and one of 5,000.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as store
from mantle.entities.grant import Grant
from mantle.services import work_queue as wq
from mantle.services.dependencies import AuthContext

ROLE = "role-reviewer"
SMALL, LARGE = 50, 5000


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = store.LatticeDatabase(str(tmp_path / "queue.db"), origin="queue-test")
    from mantle.db import doc_boundary
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", lambda d, **k: None)
    monkeypatch.setattr(doc_boundary, "emit_artifact_change", lambda entity, name, conn=None: None)
    from mantle.services import on_create
    monkeypatch.setattr(on_create, "guard_edge", lambda *a, **k: None)
    monkeypatch.setattr(wq, "_check", lambda auth, artifact_id, action, _db: None)
    yield database
    database.close()


def _queue(db, name: str, n: int) -> str:
    """A collection of `n` pending items for `ROLE`; the last one has the top priority."""
    db.artifacts.put_artifact({"id": name, "content_type": "application/vnd.agience.collection+json",
                               "state": "live"})
    store.create_grant(db, Grant(name, "user", "alice", "owner", can_update=True, name=ROLE))
    for i in range(n):
        aid = "%s-item-%05d" % (name, i)
        db.artifacts.put_artifact({
            "id": aid, "content_type": "text/plain", "collection_id": name, "state": "live",
            "created_time": "2026-12-01T00:00:00Z", "status": "pending",
            "priority": 2 if i == n - 1 else 0, "operator": ROLE})
        store.add_artifact_to_collection(db, name, aid)
    return name


def _auth() -> AuthContext:
    return AuthContext(principal_id="alice", principal_type="user", user_id="alice")


def _measured(db, monkeypatch, call):
    """What `call` returns, the statements it sent, and its member-list reads of a collection."""
    lists = []
    edges_of = db.graph.edges_of

    def counted(node_id, *a, **k):
        if k.get("direction", "out") == "out" and str(node_id).startswith("queue-"):
            lists.append(node_id)
        return edges_of(node_id, *a, **k)
    monkeypatch.setattr(db.graph, "edges_of", counted)
    con = db.artifacts.db.conn()
    sent = []
    con.set_trace_callback(sent.append)
    try:
        got = call()
    finally:
        con.set_trace_callback(None)
        monkeypatch.setattr(db.graph, "edges_of", edges_of)
    return got, sent, lists


def _queues(db):
    """A small and a large queue, with the caller's grants read once already, so the claims
    measured differ only in the queue's size."""
    small, large = _queue(db, "queue-small", SMALL), _queue(db, "queue-large", LARGE)
    wq.roles_held(db, _auth(), small)
    return small, large


def test_a_claim_picks_the_top_item_in_statements_that_do_not_grow_with_the_queue(db, monkeypatch):
    small, large = _queues(db)
    a, sent_small, lists_small = _measured(db, monkeypatch, lambda: wq.claim(db, _auth(), small))
    b, sent_large, lists_large = _measured(db, monkeypatch, lambda: wq.claim(db, _auth(), large))
    assert a["artifact"]["id"] == "queue-small-item-%05d" % (SMALL - 1)
    assert b["artifact"]["id"] == "queue-large-item-%05d" % (LARGE - 1)
    assert lists_small == lists_large == []
    assert len(sent_large) == len(sent_small), (sent_small, sent_large)


def test_a_named_claim_tests_its_one_item_without_the_member_list(db, monkeypatch):
    small, large = _queues(db)
    one, two = "queue-small-item-00007", "queue-large-item-04321"
    a, sent_small, lists_small = _measured(db, monkeypatch,
                                           lambda: wq.claim_item(db, _auth(), small, one))
    b, sent_large, lists_large = _measured(db, monkeypatch,
                                           lambda: wq.claim_item(db, _auth(), large, two))
    assert (a["artifact"]["id"], b["artifact"]["id"]) == (one, two)
    assert lists_small == lists_large == []
    assert len(sent_large) == len(sent_small), (sent_small, sent_large)


def test_a_named_claim_of_an_item_outside_the_collection_is_not_found(db):
    small, _large = _queue(db, "queue-small", SMALL), _queue(db, "queue-large", 3)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as refused:
        wq.claim_item(db, _auth(), small, "queue-large-item-00001")
    assert refused.value.status_code == 404
