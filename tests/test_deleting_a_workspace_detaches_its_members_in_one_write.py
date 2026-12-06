"""Deleting a workspace detaches its members in one write.

Detaching N members used to be N edge deletions, each its own transaction and its own reach step;
past `seq.REACH_LOG_KEEP` steps every held light cone walks again. Now the members are unlinked by
one batched remove (`remove_artifacts_from_collection`, `LatticeGraphStore.delete_members`): one
write, one `remove_all` reach step. A held cone that does not hold the workspace is carried over
that step; one that holds it is read again and loses the members.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as la
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.search.mantle.lightcone import LightConeResolver, reach_generation
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import OTHER, USER, real_node

N = 600


def _artifact(aid: str, collection_id: str) -> Artifact:
    return Artifact(id=aid, root_id=aid, collection_id=collection_id, name=aid, content="x",
                    created_by=USER, modified_by=USER)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A workspace of N members that OTHER reads through a grant on it, and an unrelated
    collection OTHER reads through its own grant."""
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Big").id
        for i in range(N):
            aid = "m-%04d" % i
            la.create_artifact(db, _artifact(aid, space))
            la.add_artifact_to_collection(db, space, aid, origin=True)
        la.create_artifact(db, _artifact("elsewhere", ""))
        la.create_artifact(db, _artifact("e-1", "elsewhere"))
        la.add_artifact_to_collection(db, "elsewhere", "e-1", origin=True)
    la.create_grant(db, Grant(resource_id=space, grantee_type="user", grantee_id=OTHER,
                              granted_by=USER, can_read=True))
    la.create_grant(db, Grant(resource_id="elsewhere", grantee_type="user", grantee_id="u-third",
                              granted_by=USER, can_read=True))
    return db, space


def test_a_detach_of_n_members_is_one_write_and_one_reach_step(world, monkeypatch):
    db, space = world
    batches, singles = [], []
    real_batch, real_single = db.graph.delete_members, db.graph.delete_edge
    monkeypatch.setattr(db.graph, "delete_members",
                        lambda *a, **k: batches.append(a) or real_batch(*a, **k))
    monkeypatch.setattr(db.graph, "delete_edge",
                        lambda *a, **k: singles.append(a) or real_single(*a, **k))
    rows = la.list_collection_artifacts(db, space, include_archived=True)
    assert len(rows) == N

    before = reach_generation(db)
    with acting_as(USER, principal_type="user"):
        counts = ws._delete_or_detach_members(db, space, USER, rows, cascade=False)
    assert counts["detached"] == N
    assert len(batches) == 1 and singles == []
    assert reach_generation(db) - before == 1
    assert la.list_collection_artifacts(db, space, include_archived=True) == []
    assert la.get_artifact(db, "m-0007") is not None           # detached, not destroyed


def test_held_cones_carry_over_the_step_unless_they_hold_the_workspace(world):
    db, space = world
    resolver = LightConeResolver(db)
    reader = resolver.resolve(OTHER, "read")
    third = resolver.resolve("u-third", "read")
    assert "m-0003" in reader and "e-1" in third

    rows = la.list_collection_artifacts(db, space, include_archived=True)
    with acting_as(USER, principal_type="user"):
        ws._delete_or_detach_members(db, space, USER, rows, cascade=False)

    assert "e-1" in resolver.resolve("u-third", "read")
    assert resolver.read_of("u-third")[0] == "carried"
    after = resolver.resolve(OTHER, "read")
    assert "m-0003" not in after
    assert resolver.read_of(OTHER)[0] == "rebuilt"


def test_the_whole_delete_still_detaches_and_announces_each_member(world, monkeypatch):
    db, space = world
    announced = []
    monkeypatch.setattr(ws, "_emit_event",
                        lambda cid, kind, payload, **k: announced.append((cid, payload["artifact_id"])))
    with acting_as(USER, principal_type="user"):
        counts = ws.delete_workspace(db, USER, space)
    assert counts["detached"] == N
    assert len([a for c, a in announced if c == space and a != space]) == N
