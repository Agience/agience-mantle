"""A collection is a work queue: each item goes to one claimer, by role, under a lease.

Two claimers on two threads drain one collection against one store and every item is won exactly
once. A claimer may take an item only under a grant on the collection, allowing update, named for
the item's role; one holding no such grant gets nothing. A claim and a release move the item's
version tag and announce `artifact.updated`; a renewal moves neither. A lease that runs out returns
its item to `pending`, moves the tag, and announces `queue.lease_lapsed` to the collection, naming
the item, the former holder and when the lease ended. A claim may name the item it takes: of
concurrent claimers of one item exactly one wins, and the others are told who holds it.
"""
from __future__ import annotations

import threading
import time

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api as store
from mantle.entities.grant import Grant
from mantle.services import work_queue as wq
from mantle.services.dependencies import AuthContext

QUEUE = "coll-queue"
ROLE = "role-reviewer"
OTHER_ROLE = "role-builder"
ITEMS = 40


@pytest.fixture
def db(tmp_path, monkeypatch):
    """A store on a temp file, a queue of `ITEMS` items for `ROLE` in `QUEUE`, each claimer's grant written,
    and every announcement recorded on `database.events`."""
    database = store.LatticeDatabase(str(tmp_path / "queue.db"), origin="queue-test")
    from mantle.db import doc_boundary
    monkeypatch.setattr(doc_boundary, "decrypt_artifact_content", lambda d, **k: None)
    from mantle.services import on_create
    monkeypatch.setattr(on_create, "guard_edge", lambda *a, **k: None)

    events = []
    database.events = events
    monkeypatch.setattr(doc_boundary, "emit_artifact_change",
                        lambda entity, name, conn=None: events.append((name, dict(entity))))
    from mantle.events import event_bus
    monkeypatch.setattr(event_bus, "emit_artifact_event_sync",
                        lambda container, name, data, **k: events.append((name, container, data)))

    grants = {
        "alice": [Grant(QUEUE, "user", "alice", "owner", can_update=True, name=ROLE)],
        "bob": [Grant(QUEUE, "user", "bob", "owner", can_update=True, name=ROLE)],
        "carol": [Grant(QUEUE, "user", "carol", "owner", can_update=True, name=OTHER_ROLE)],
    }
    monkeypatch.setattr(wq, "_check", lambda auth, artifact_id, action, _db: None)

    database.artifacts.put_artifact({"id": QUEUE, "content_type":
                                     "application/vnd.agience.collection+json", "state": "live"})
    for held in grants.values():
        for g in held:
            store.create_grant(database, g)
    for i in range(ITEMS):
        aid = "item-%02d" % i
        database.artifacts.put_artifact({
            "id": aid, "content_type": "text/plain", "collection_id": QUEUE, "state": "live",
            "created_time": "2026-12-01T00:00:%02dZ" % i,
            "status": "pending", "priority": i % 3, "operator": ROLE})
        store.add_artifact_to_collection(database, QUEUE, aid)
    yield database
    database.close()


def _auth(user: str) -> AuthContext:
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


def _named(events, name):
    return [e for e in events if e[0] == name]


def test_two_claimers_win_each_item_exactly_once(db):
    won = {"alice": [], "bob": []}
    errors = []
    start = threading.Barrier(2)

    def drain(user):
        try:
            start.wait()
            while True:
                got = wq.claim(db, _auth(user), QUEUE)
                if got is None:
                    return
                won[user].append(got["artifact"]["id"])
        except Exception as exc:                     # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=drain, args=(u,)) for u in won]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    every = won["alice"] + won["bob"]
    assert sorted(every) == ["item-%02d" % i for i in range(ITEMS)], "an item was won twice or never"
    assert len(set(every)) == ITEMS
    for user, ids in won.items():
        for aid in ids:
            doc = db.artifacts.get_artifact(aid)
            assert doc["status"] == "claimed" and doc["claimed_by"] == user
            assert doc["claimed_in"] == QUEUE
    assert db.artifacts.count_by_status("text/plain")["claimed"] == ITEMS


def test_the_top_item_is_the_highest_priority_then_the_oldest(db):
    first = wq.claim(db, _auth("alice"), QUEUE)["artifact"]
    second = wq.claim(db, _auth("alice"), QUEUE)["artifact"]
    assert (first["id"], second["id"]) == ("item-02", "item-05")
    assert first["priority"] == 2 and first["status"] == "claimed"


def test_a_claimer_without_the_role_grant_gets_nothing(db):
    tag = store.version_tag(db, "item-00")
    assert wq.claim(db, _auth("carol"), QUEUE) is None
    assert wq.claim(db, _auth("nobody"), QUEUE) is None
    assert db.artifacts.count_by_status("text/plain")["pending"] == ITEMS
    assert store.version_tag(db, "item-00") == tag
    assert not _named(db.events, "artifact.updated")


def test_a_claim_and_a_release_move_the_tag_and_announce_a_renewal_does_neither(db):
    before = store.version_tag(db, "item-02")
    got = wq.claim(db, _auth("alice"), QUEUE)
    assert got["artifact"]["id"] == "item-02" and got["lease"]["claimed_by"] == "alice"
    claimed = store.version_tag(db, "item-02")
    assert claimed != before
    assert [e[1]["id"] for e in _named(db.events, "artifact.updated")] == ["item-02"]

    db.events.clear()
    renewed = wq.renew(db, _auth("alice"), "item-02")
    assert renewed["lease"]["claimed_by"] == "alice"
    assert store.version_tag(db, "item-02") == claimed, "a renewal moved the version"
    assert db.events == [], "a renewal was announced"

    with pytest.raises(HTTPException) as other:
        wq.renew(db, _auth("bob"), "item-02")
    assert other.value.status_code == 409
    with pytest.raises(HTTPException):
        wq.release(db, _auth("bob"), "item-02")

    out = wq.release(db, _auth("alice"), "item-02")
    assert out["artifact"]["status"] == "pending" and "claimed_by" not in out["artifact"]
    assert store.version_tag(db, "item-02") not in (before, claimed)
    assert [e[1]["id"] for e in _named(db.events, "artifact.updated")] == ["item-02"]
    assert wq.claim(db, _auth("bob"), QUEUE)["artifact"]["id"] == "item-02"


def test_a_lapsed_lease_returns_the_item_with_an_event(db, monkeypatch):
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.05")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")
    got = wq.claim(db, _auth("alice"), QUEUE)
    aid = got["artifact"]["id"]
    claimed = store.version_tag(db, aid)
    assert wq.sweep(db) == [], "a live lease lapsed"
    db.events.clear()

    time.sleep(0.25)
    lapsed = wq.sweep(db)
    assert [r["id"] for r in lapsed] == [aid]
    doc = db.artifacts.get_artifact(aid)
    assert doc["status"] == "pending" and doc.get("claimed_by") is None
    assert store.version_tag(db, aid) != claimed
    assert [e[1]["id"] for e in _named(db.events, "artifact.updated")] == [aid]
    (name, container, data), = _named(db.events, wq.LEASE_LAPSED)
    assert container == QUEUE
    assert data["artifact"]["id"] == aid and data["claimed_by"] == "alice"
    assert data["lease_ends"] and data["claimed_at"] == got["lease"]["claimed_at"]

    with pytest.raises(HTTPException):
        wq.renew(db, _auth("alice"), aid)
    assert wq.claim(db, _auth("bob"), QUEUE)["artifact"]["id"] == aid


def test_a_collection_of_one_item_is_a_lease_one_holder_until_it_releases_or_lapses(db, monkeypatch):
    """A lease on anything is a collection holding one item: the claim is the lease, a second claimer
    gets nothing until the holder releases it or its lease lapses, and a renewal extends it."""
    lock, lane = "coll-lock", "lock-lane"
    db.artifacts.put_artifact({"id": lock, "content_type": "application/vnd.agience.collection+json",
                               "state": "live"})
    db.artifacts.put_artifact({"id": lane, "content_type": "text/plain", "collection_id": lock,
                               "state": "live", "status": "pending", "operator": ROLE})
    store.add_artifact_to_collection(db, lock, lane)
    for u in ("alice", "bob"):
        store.create_grant(db, Grant(lock, "user", u, "owner", can_update=True, name=ROLE))
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.1")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")

    assert wq.claim(db, _auth("alice"), lock)["artifact"]["id"] == lane
    assert wq.claim(db, _auth("bob"), lock) is None, "a second holder while the first holds it"
    for _ in range(3):
        time.sleep(0.08)
        wq.renew(db, _auth("alice"), lane)
    assert wq.sweep(db) == [], "a renewed lease lapsed"
    assert wq.claim(db, _auth("bob"), lock) is None

    wq.release(db, _auth("alice"), lane)
    assert wq.claim(db, _auth("bob"), lock)["artifact"]["id"] == lane, "released: the next holder takes it"

    time.sleep(0.25)
    assert [r["id"] for r in wq.sweep(db)] == [lane]
    assert wq.claim(db, _auth("alice"), lock)["artifact"]["id"] == lane, "lapsed: reclaimed"


def test_a_renewal_in_time_keeps_the_claim(db, monkeypatch):
    monkeypatch.setenv("AGIENCE_LEASE_RENEW_S", "0.1")
    monkeypatch.setenv("AGIENCE_LEASE_FACTOR", "2")
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    for _ in range(3):
        time.sleep(0.08)
        wq.renew(db, _auth("alice"), aid)
    assert wq.sweep(db) == []
    assert db.artifacts.get_artifact(aid)["claimed_by"] == "alice"


async def test_the_routes_answer_the_item_with_its_version_and_204_when_empty(db):
    from starlette.responses import Response

    from mantle.routers import artifacts_router as routes
    response = Response()
    got = await routes.claim_next(artifact_id=QUEUE, response=response, auth=_auth("alice"),
                                  store_db=db)
    aid = got["artifact"]["id"]
    assert response.headers["ETag"] == store.version_tag(db, aid)
    assert got["lease"]["lease_ends"] and got["lease"]["renew_every_s"] > 0

    renewed = await routes.renew_lease(artifact_id=aid, auth=_auth("alice"), store_db=db)
    assert renewed["lease"]["claimed_by"] == "alice"
    released = Response()
    out = await routes.release_claim(artifact_id=aid, response=released, auth=_auth("alice"),
                                     store_db=db)
    assert out["artifact"]["status"] == "pending"
    assert released.headers["ETag"] == store.version_tag(db, aid) != response.headers["ETag"]

    empty = await routes.claim_next(artifact_id=QUEUE, response=Response(),
                                    auth=_auth("carol"), store_db=db)
    assert empty.status_code == 204


# ── settle: the holder finishes its claim (B-4480) ───────────────────────────────────────────────

def test_done_finishes_the_item_with_its_result_and_announces_it(db):
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    tag = store.version_tag(db, aid)
    before = len(_named(db.events, "artifact.updated"))
    got = wq.settle(db, _auth("alice"), aid, "done", result={"answer": 42})
    doc = db.artifacts.get_artifact(aid)
    assert doc["status"] == "done" and doc["claimed_by"] is None and doc["completed_at"]
    assert doc["result"] == {"answer": 42} and got["artifact"]["id"] == aid
    assert store.version_tag(db, aid) != tag
    assert len(_named(db.events, "artifact.updated")) == before + 1
    assert wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"] != aid, "a done item is not claimed again"


def test_failed_returns_the_item_to_the_queue_after_its_retry(db):
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    wq.settle(db, _auth("alice"), aid, "failed", result="timeout", retry_after_s=3600)
    doc = db.artifacts.get_artifact(aid)
    assert doc["status"] == "pending" and doc["claimed_by"] is None
    assert doc["last_error"] == "timeout" and doc["next_retry_at"]
    taken = set()
    while True:
        got = wq.claim(db, _auth("bob"), QUEUE)
        if got is None:
            break
        taken.add(got["artifact"]["id"])
    assert aid not in taken, "not claimable before its retry time"
    other = sorted(taken)[0]
    wq.settle(db, _auth("bob"), other, "failed")
    assert wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"] == other, "no retry time: at once"


def test_only_the_holder_settles(db):
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    with pytest.raises(HTTPException) as e:
        wq.settle(db, _auth("bob"), aid, "done")
    assert e.value.status_code == 409
    assert db.artifacts.get_artifact(aid)["status"] == "claimed"


def test_a_second_runtime_on_the_same_key_neither_renews_nor_settles_the_firsts_claim(db):
    aid = wq.claim(db, _auth("alice"), QUEUE, runtime="agent-1:a1")["artifact"]["id"]
    assert db.artifacts.get_artifact(aid)["claimed_by"] == "alice #agent-1:a1"
    for call in (lambda: wq.renew(db, _auth("alice"), aid, runtime="agent-1:b2"),
                 lambda: wq.settle(db, _auth("alice"), aid, "done", runtime="agent-1:b2"),
                 lambda: wq.settle(db, _auth("alice"), aid, "done")):
        with pytest.raises(HTTPException) as e:
            call()
        assert e.value.status_code == 409
    wq.renew(db, _auth("alice"), aid, runtime="agent-1:a1")
    wq.settle(db, _auth("alice"), aid, "done", runtime="agent-1:a1")
    assert db.artifacts.get_artifact(aid)["status"] == "done"


def test_a_holder_whose_lease_ran_out_is_refused(db, monkeypatch):
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    from mantle.db import vertex
    monkeypatch.setattr(vertex, "lease_seconds", lambda: 0.0)
    time.sleep(0.05)
    with pytest.raises(HTTPException) as e:
        wq.settle(db, _auth("alice"), aid, "done")
    assert e.value.status_code == 409
    assert db.artifacts.get_artifact(aid)["status"] == "pending"


@pytest.mark.parametrize("outcome, retry", [("finished", None), ("done", 5), ("failed", -1)])
def test_an_unknown_outcome_or_a_bad_retry_is_refused(db, outcome, retry):
    aid = wq.claim(db, _auth("alice"), QUEUE)["artifact"]["id"]
    with pytest.raises(HTTPException) as e:
        wq.settle(db, _auth("alice"), aid, outcome, retry_after_s=retry)
    assert e.value.status_code == 422


@pytest.mark.parametrize("bad", ["has space", "x" * 81, "semi;colon"])
def test_a_runtime_name_is_checked(bad):
    with pytest.raises(HTTPException) as e:
        wq.runtime_of(bad)
    assert e.value.status_code == 400
    assert wq.runtime_of(None) == "" and wq.runtime_of(" agent-7:3f2a ") == "agent-7:3f2a"


# ── a named claim: the item the caller was shown ────────────────────────────────────────────────

def test_two_claimers_of_one_named_item_one_wins_and_the_other_is_told_who(db):
    """Of two threads that claim the same id at once, exactly one wins; the other is refused (409)
    with the holder named."""
    start = threading.Barrier(2)
    won, refused, errors = [], [], []

    def take(user):
        start.wait()
        try:
            won.append((user, wq.claim_item(db, _auth(user), QUEUE, "item-07")))
        except HTTPException as exc:
            refused.append((user, exc))
        except Exception as exc:                     # pragma: no cover - reported below
            errors.append(exc)

    for _ in range(20):
        db.artifacts.put_artifact({**db.artifacts.get_artifact("item-07"), "status": "pending",
                                   "claimed_by": None, "claimed_at": None})
        won.clear(), refused.clear()
        threads = [threading.Thread(target=take, args=(u,)) for u in ("alice", "bob")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert not errors, errors
        assert len(won) == 1 and len(refused) == 1, (won, refused)
        winner, got = won[0]
        loser, exc = refused[0]
        assert got["artifact"]["id"] == "item-07" and got["lease"]["claimed_by"] == winner
        assert exc.status_code == 409
        assert exc.detail["reason"] == "claimed" and exc.detail["claimed_by"] == winner
        assert db.artifacts.get_artifact("item-07")["claimed_by"] == winner


def test_a_named_claim_takes_that_item_not_the_top_one(db):
    got = wq.claim_item(db, _auth("alice"), QUEUE, "item-00")
    assert got["artifact"]["id"] == "item-00" and got["artifact"]["status"] == "claimed"
    assert db.artifacts.get_artifact("item-00")["claimed_in"] == QUEUE
    assert wq.claim(db, _auth("bob"), QUEUE)["artifact"]["id"] == "item-02", "the top is untouched"


def test_a_named_claim_says_why_it_is_refused(db):
    with pytest.raises(HTTPException) as role:
        wq.claim_item(db, _auth("carol"), QUEUE, "item-01")
    assert role.value.status_code == 409 and role.value.detail["reason"] == "role"

    aid = wq.claim_item(db, _auth("alice"), QUEUE, "item-01")["artifact"]["id"]
    wq.settle(db, _auth("alice"), aid, "done")
    with pytest.raises(HTTPException) as done:
        wq.claim_item(db, _auth("bob"), QUEUE, aid)
    assert done.value.detail == {**done.value.detail, "reason": "not_pending", "status": "done"}

    wq.claim_item(db, _auth("alice"), QUEUE, "item-03")
    wq.settle(db, _auth("alice"), "item-03", "failed", retry_after_s=3600)
    with pytest.raises(HTTPException) as later:
        wq.claim_item(db, _auth("bob"), QUEUE, "item-03")
    assert later.value.detail["reason"] == "retry"

    db.artifacts.put_artifact({"id": "loose", "content_type": "text/plain", "state": "live",
                               "status": "pending"})
    for outside in ("loose", "no-such-item"):
        with pytest.raises(HTTPException) as gone:
            wq.claim_item(db, _auth("alice"), QUEUE, outside)
        assert gone.value.status_code == 404, outside
    assert db.artifacts.get_artifact("loose")["status"] == "pending"


async def test_the_named_claim_route_answers_the_item_with_its_version(db):
    from starlette.responses import Response

    from mantle.routers import artifacts_router as routes
    response = Response()
    got = await routes.claim_item(artifact_id=QUEUE, item_id="item-04", response=response,
                                  auth=_auth("alice"), store_db=db)
    assert got["artifact"]["id"] == "item-04"
    assert response.headers["ETag"] == store.version_tag(db, "item-04")
    with pytest.raises(HTTPException) as e:
        await routes.claim_item(artifact_id=QUEUE, item_id="item-04", response=Response(),
                                auth=_auth("bob"), store_db=db)
    assert e.value.status_code == 409 and e.value.detail["claimed_by"] == "alice"


# ── a service key holds a role ──────────────────────────────────────────────────────────────────

async def test_a_key_given_a_role_by_the_api_claims_only_that_roles_items(db):
    """A role is a grant on the queue named by the Role's id. A key's owner gives the key one
    through `POST /grants/keys/{id}/members` with that name, and the key then claims the role's
    items and no other role's."""
    from mantle.routers import grants_router
    from mantle.services import grant_key_service
    for i in range(3):
        aid = "build-%d" % i
        db.artifacts.put_artifact({"id": aid, "content_type": "text/plain",
                                   "collection_id": QUEUE, "state": "live", "status": "pending",
                                   "priority": 9, "operator": OTHER_ROLE})
        store.add_artifact_to_collection(db, QUEUE, aid)
    root, _token = grant_key_service.mint(db, user_id="alice", name="reviewer service")
    await grants_router.add_bundle_member_endpoint(
        key_id=root.id, auth=_auth("alice"), store_db=db,
        body=grants_router.AddBundleMemberRequest(resource_id=QUEUE, can_read=True,
                                                  can_update=True, name=ROLE))
    key = AuthContext(principal_id=root.id, principal_type="grant_key", user_id=None,
                      grants=grant_key_service.resolve(db, root), grant_key_id=root.id,
                      bearer_grant=root)
    assert wq.roles_held(db, key, QUEUE) == {ROLE}

    taken = []
    while (got := wq.claim(db, key, QUEUE)) is not None:
        taken.append(got["artifact"]["id"])
    assert sorted(taken) == ["item-%02d" % i for i in range(ITEMS)]
    with pytest.raises(HTTPException) as e:
        wq.claim_item(db, key, QUEUE, "build-0")
    assert e.value.detail["reason"] == "role"
    assert all(db.artifacts.get_artifact("build-%d" % i)["status"] == "pending" for i in range(3))
