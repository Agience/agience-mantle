"""A type whose workflow declares a queue is queued by its own state field.

The type's `workflow.queue` names the state an item waits in (`open`), is held in (`held`) and is
done in (`done`). An artifact in the open state is pending, in the held state claimed; a claim
writes the held state, a release, a failure and a lapse write the open state back, and done writes
the done state. The artifact never carries a `status` of its own, so it has one state. Each queue
move must be a guard-free transition of the workflow, so a lapse goes back only by a move the
workflow allows. The state field stays unsealed, since the store reads it, and artifacts written
before the type declared its queue are queued once it does.
"""
from __future__ import annotations

import json
import time

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api as store
from mantle.entities.grant import Grant
from mantle.services import type_offers
from mantle.services import work_queue as wq
from mantle.services import workflow
from mantle.services.dependencies import AuthContext

QUEUE = "coll-board"
TICKET = "application/vnd.example.ticket+json"
PLAIN = "application/vnd.example.note+json"

FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "test": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "open"},
        {"from": "working", "to": "test", "guard": {"required": ["ref"]}},
        {"from": ["working", "test"], "to": "done"},
    ],
    "queue": {"open": "open", "held": "working", "done": "done"},
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = store.LatticeDatabase(str(tmp_path / "board.db"), origin="board-test")
    from mantle.db import doc_boundary
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", lambda d, **k: None)
    from mantle.services import on_create
    monkeypatch.setattr(on_create, "guard_edge", lambda *a, **k: None)
    monkeypatch.setattr(doc_boundary, "emit_artifact_change", lambda entity, name, conn=None: None)
    from mantle.events import event_bus
    monkeypatch.setattr(event_bus, "emit_artifact_event_sync", lambda *a, **k: None)
    monkeypatch.setattr(wq, "_check", lambda auth, artifact_id, action, _db: None)
    type_offers.set_definitions({TICKET: {"workflow": FLOW}})
    database.artifacts.put_artifact({"id": QUEUE, "content_type":
                                     "application/vnd.agience.collection+json", "state": "live"})
    store.create_grant(database, Grant(QUEUE, "user", "alice", "owner", can_update=True))
    store.create_grant(database, Grant(QUEUE, "user", "bob", "owner", can_update=True))
    for i in range(3):
        _ticket(database, "t-%d" % i)
    yield database
    type_offers.set_definitions({})
    database.close()


def _ticket(db, aid, state="open", content_type=TICKET):
    db.artifacts.put_artifact({
        "id": aid, "content_type": content_type, "collection_id": QUEUE, "state": "live",
        "created_time": "2026-12-01T00:00:0%sZ" % aid[-1],
        "context": json.dumps({"content_type": content_type, "title": aid, "state": state})})
    store.add_artifact_to_collection(db, QUEUE, aid)


def _auth(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def _state(db, aid):
    return json.loads(db.artifacts.get_artifact(aid)["context"])["state"]


def _row(db, aid):
    r = db.artifacts.db.read().execute("SELECT status FROM task WHERE id = ?", (aid,)).fetchone()
    return r["status"] if r else None


def test_the_open_state_is_pending_and_a_claim_writes_the_held_state(db):
    assert _row(db, "t-0") == "pending"
    got = wq.claim(db, _auth("alice"), QUEUE)
    aid = got["artifact"]["id"]
    assert aid == "t-0"
    doc = db.artifacts.get_artifact(aid)
    assert _state(db, aid) == "working" and "status" not in doc, "one artifact, one state"
    assert doc["claimed_by"] == "alice" and _row(db, aid) == "claimed"
    assert db.artifacts.count_by_status(TICKET)["claimed"] == 1
    with pytest.raises(HTTPException) as e:
        wq.claim_item(db, _auth("bob"), QUEUE, aid)
    assert e.value.detail["reason"] == "claimed" and e.value.detail["claimed_by"] == "alice"


def test_release_and_failure_go_back_to_open_and_done_writes_done(db):
    a = wq.claim_item(db, _auth("alice"), QUEUE, "t-1")["artifact"]["id"]
    wq.release(db, _auth("alice"), a)
    assert _state(db, a) == "open" and _row(db, a) == "pending"

    wq.claim_item(db, _auth("alice"), QUEUE, a)
    wq.settle(db, _auth("alice"), a, "failed", result="flaky")
    assert _state(db, a) == "open" and _row(db, a) == "pending"

    wq.claim_item(db, _auth("alice"), QUEUE, a)
    wq.settle(db, _auth("alice"), a, "done", result={"sha": "abc1234"})
    doc = db.artifacts.get_artifact(a)
    assert _state(db, a) == "done" and _row(db, a) == "done" and "status" not in doc
    assert doc["result"] == {"sha": "abc1234"}


def test_a_lapsed_lease_goes_back_through_the_open_state(db, monkeypatch):
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.05")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    time.sleep(0.25)
    assert [r["id"] for r in wq.sweep(db)] == [aid]
    assert _state(db, aid) == "open" and _row(db, aid) == "pending"
    assert wq.claim(db, _auth("bob"), QUEUE)["artifact"]["id"] == aid


def test_a_state_outside_the_queue_is_not_claimed(db):
    _ticket(db, "t-9", state="test")
    assert _row(db, "t-9") is None
    taken = set()
    while (got := wq.claim(db, _auth("alice"), QUEUE)) is not None:
        taken.add(got["artifact"]["id"])
    assert taken == {"t-0", "t-1", "t-2"}
    with pytest.raises(HTTPException) as e:
        wq.claim_item(db, _auth("alice"), QUEUE, "t-9")
    assert e.value.status_code == 404


def test_a_queue_with_no_done_state_refuses_done(db):
    flow = {**FLOW, "queue": {"open": "open", "held": "working"}}
    type_offers.set_definitions({TICKET: {"workflow": flow}})
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    with pytest.raises(HTTPException) as e:
        wq.settle(db, _auth("alice"), aid, "done")
    assert e.value.status_code == 422
    assert _state(db, aid) == "working" and _row(db, aid) == "claimed"


@pytest.mark.parametrize("queue, transitions, problem", [
    ({"open": "open", "held": "working"}, [{"from": "open", "to": "working"}],
     "moves working to open"),
    ({"open": "open", "held": "working"},
     [{"from": "open", "to": "working", "guard": {"required": ["assignee"]}},
      {"from": "working", "to": "open"}], "moves open to working"),
    ({"open": "open", "held": "working", "done": "done"},
     [{"from": "open", "to": "working"}, {"from": "working", "to": "open"}],
     "moves working to done"),
    ({"open": "open", "held": "nowhere"}, [{"from": "open", "to": "working"}],
     "queue.held is a state"),
    ({"open": "open", "held": "open"}, [{"from": "open", "to": "working"}],
     "a different state"),
    ({"open": "open", "held": "working", "later": "test"},
     [{"from": "open", "to": "working"}, {"from": "working", "to": "open"}], "unknown keys"),
])
def test_a_queue_is_refused_unless_the_workflow_allows_its_moves(queue, transitions, problem):
    flow = {**FLOW, "queue": queue, "transitions": transitions}
    problems = workflow.validate_workflow(flow)
    assert any(problem in p for p in problems), problems
    assert workflow.validate_workflow(FLOW) == []


def test_the_state_field_of_a_queued_type_is_never_sealed():
    from mantle.db import doc_boundary
    ctx = {"content_type": TICKET, "title": "x", "state": "open", "notes": "private"}
    type_offers.set_definitions({TICKET: {"workflow": FLOW}})
    try:
        sealed = doc_boundary.sealable_keys({"content_type": TICKET}, ctx)
        assert "state" not in sealed and "notes" in sealed
        plain = doc_boundary.sealable_keys({"content_type": PLAIN}, {**ctx, "content_type": PLAIN})
        assert "state" in plain
    finally:
        type_offers.set_definitions({})


def test_artifacts_written_before_the_type_declared_its_queue_are_queued_once_it_does(db,
                                                                                    monkeypatch):
    type_offers.set_definitions({})
    for i in range(3):
        _ticket(db, "old-%d" % i, content_type=PLAIN)
    assert _row(db, "old-0") is None
    stored = [(None, {"target_content_type": PLAIN, "definition": {"workflow": FLOW},
                      "source": "persona"}),
              (None, {"target_content_type": TICKET, "definition": {"workflow": FLOW},
                      "source": "persona"})]
    monkeypatch.setattr(type_offers, "_system_principal_id", lambda: "system")
    monkeypatch.setattr(type_offers, "_stored", lambda _db, _sid: stored)
    type_offers.load_definitions(db)
    assert {_row(db, "old-%d" % i) for i in range(3)} == {"pending"}
    assert db.artifacts.count_by_status(PLAIN)["pending"] == 3
    assert wq.claim_item(db, _auth("alice"), QUEUE, "old-1")["artifact"]["id"] == "old-1"
    assert _state(db, "old-1") == "working"

    stored[0] = (None, {"target_content_type": PLAIN, "definition": {}, "source": "persona"})
    type_offers.load_definitions(db)
    assert _row(db, "old-0") is None and db.artifacts.count_by_status(PLAIN)["pending"] == 0
