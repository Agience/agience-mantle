"""Authorizing a page of members reads their documents, first edges and grants in batches
(`prefetch_access`), so the store reads per page do not grow with the member count, and the
verdict is still each member's own: a member carrying its own deny stays hidden."""
from __future__ import annotations

import json

from fastapi.responses import Response
from starlette.requests import Request

from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import USER, OTHER, real_node

COLLECTION = "application/vnd.agience.collection+json"


def _auth(who):
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


def _req():
    return Request({"type": "http", "method": "GET", "headers": [], "path": "/", "query_string": b""})


async def _board(db, space, name, n):
    """A collection of `n` members that OTHER may read through a grant on the collection alone."""
    board = (await artifacts.create_artifact(
        request=_req(), response=Response(), auth=_auth(USER), store_db=db,
        body=artifacts.CreateArtifactRequest(container_id=space, content_type=COLLECTION,
                                             name=name)))["id"]
    ids = []
    for i in range(n):
        ids.append((await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(USER), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=board, content="x", context=json.dumps({"title": "t %d" % i}),
                content_type="text/markdown")))["id"])
    la.create_grant(db, Grant(id="g-" + board, resource_id=board, grantee_type="user",
                              grantee_id=OTHER, granted_by=USER, can_read=True))
    return board, ids


def _count(db):
    """Count the per-item store reads `check_access` falls back to; returns the counts and an undo."""
    seen = {"doc": 0, "edges": 0, "grants": 0}
    real = {"doc": (db.artifacts, "get_artifact"), "edges": (db.graph, "edges_of"),
            "grants": (la, "get_active_grants_for_principal_resource")}
    saved = {k: getattr(o, n) for k, (o, n) in real.items()}

    def counted(kind):
        def f(*a, **k):
            seen[kind] += 1
            return saved[kind](*a, **k)
        return f

    for k, (o, n) in real.items():
        setattr(o, n, counted(k))

    def undo():
        for k, (o, n) in real.items():
            setattr(o, n, saved[k])
    return seen, undo


async def test_a_page_authorizes_in_reads_that_do_not_grow_with_its_members(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Agency").id
        _, few = await _board(db, space, "Few", 3)
        _, many = await _board(db, space, "Many", 12)

    counts = []
    for ids in (few, many):
        seen, undo = _count(db)
        try:
            kept = artifacts._readable_members([{"id": i} for i in ids], _auth(OTHER), db)
            docs = [{"id": i} for i in ids]
            artifacts._attach_allowed_actions(db, _auth(OTHER), docs)
        finally:
            undo()
        assert [c["id"] for c in kept] == ids
        assert all("read" in d["allowed_actions"] for d in docs)
        counts.append(dict(seen))
    assert counts[0] == counts[1], counts


async def test_a_member_with_its_own_deny_stays_hidden_on_a_prefetched_page(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Agency").id
        _, ids = await _board(db, space, "Board", 4)
    la.create_grant(db, Grant(id="g-deny", resource_id=ids[1], grantee_type="user",
                              grantee_id=OTHER, granted_by=USER, can_read=True,
                              effect=Grant.EFFECT_DENY))

    kept = artifacts._readable_members([{"id": i} for i in ids], _auth(OTHER), db)
    assert [c["id"] for c in kept] == [ids[0], ids[2], ids[3]]
    docs = [{"id": i} for i in ids]
    artifacts._attach_allowed_actions(db, _auth(OTHER), docs)
    assert "read" not in docs[1]["allowed_actions"]
    assert all("read" in d["allowed_actions"] for d in docs if d["id"] != ids[1])


def test_one_principal_s_grants_on_a_resource_are_its_active_grants_alone(tmp_path, monkeypatch):
    """The grant-management read: active grants of this principal on this resource, never a revoked
    one, an invite under its id, or another principal's."""
    db = real_node(tmp_path, monkeypatch)
    rows = [Grant(id="g1", resource_id="r1", grantee_type="user", grantee_id=OTHER,
                  granted_by=USER, can_read=True),
            Grant(id="g2", resource_id="r1", grantee_type="user", grantee_id=OTHER,
                  granted_by=USER, can_update=True, effect=Grant.EFFECT_DENY),
            Grant(id="g3", resource_id="r2", grantee_type="user", grantee_id=OTHER,
                  granted_by=USER, can_read=True, state="revoked"),
            Grant(id="g4", resource_id="r2", grantee_type="invite", grantee_id=OTHER,
                  granted_by=USER, can_read=True),
            Grant(id="g5", resource_id="r3", grantee_type="user", grantee_id=USER,
                  granted_by=USER, can_read=True)]
    for g in rows:
        la.create_grant(db, g)
    got = {rid: sorted(g.id for g in la.get_active_grants_for_principal_resource(
        db, grantee_id=OTHER, resource_id=rid)) for rid in ("r1", "r2", "r3", "r4")}
    assert got == {"r1": ["g1", "g2"], "r2": [], "r3": [], "r4": []}


async def test_a_page_reads_the_caller_s_grants_once(tmp_path, monkeypatch):
    """Every action of every member is decided from one read of the caller's grants: a page of 12
    members asks 9 actions each, and 108 reads of them made a cold page of 50 take seconds."""
    from mantle.search.mantle.lightcone import LightConeResolver

    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Agency").id
        _, ids = await _board(db, space, "Many", 12)
    reads = []
    real = LightConeResolver.grants_by_resource

    def counted(self, *a, **k):
        reads.append(a)
        return real(self, *a, **k)

    monkeypatch.setattr(LightConeResolver, "grants_by_resource", counted)
    docs = [{"id": i} for i in ids]
    artifacts._attach_allowed_actions(db, _auth(OTHER), docs)
    assert all("read" in d["allowed_actions"] for d in docs)
    assert len(reads) == 1, len(reads)
