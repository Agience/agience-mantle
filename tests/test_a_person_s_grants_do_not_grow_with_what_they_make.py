"""A person's grants do not grow with what they make (Pharos design/ownership-from-containment.md,
Migration step 1).

A create inside a container whose owner's rights the creator holds writes the creation edge and no
grant: the creator reaches the new artifact through it. A create-only sender still gets their one
update-only grant. The commit mirror copies a person's allow to the core only where reach does not
already give its actions from above, as the migration does; denies and shares are copied as ever.
"""
from __future__ import annotations

import json
import os

from mantle.attenuation import ACTIONS, Mask
from mantle.core import grants as core_grants
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Node, Store
from mantle.db import lattice_api as la
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node

T = "application/json"


def _make(db, col, i, who=USER):
    with acting_as(who, principal_type="user"):
        return ws.create_workspace_artifact(
            db, who, col, context=json.dumps({"content_type": T, "title": "t%d" % i}),
            content=json.dumps({"i": i}), content_type=T)


def _grants(db, who):
    return {g.id for g in la.active_reach_grants(db, who, "user")}


def test_a_hundred_creates_in_a_workspace_add_no_grant_and_each_stays_the_person_s(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Desk").id
    before = _grants(db, USER)
    made = [_make(db, col, i) for i in range(100)]
    assert _grants(db, USER) == before, "no create added a grant"
    for art in made:
        reach = ws._reach(db, USER, art.root_id or art.id)
        assert all(reach[a] for a in ACTIONS), (art.id, reach)   # read, update, delete and the rest


def test_a_create_only_sender_still_gets_one_update_only_grant(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Intake").id
        la.upsert_user_collection_grant(db, user_id="sender", collection_id=col, granted_by=USER,
                                        can_create=True)
    art = _make(db, col, 0, who="sender")
    held = [g for g in la.active_reach_grants(db, "sender", "user")
            if g.resource_id == (art.root_id or art.id)]
    assert len(held) == 1 and held[0].mask.carries("update") and not held[0].mask.carries("read")


def _core(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    for nid in ("W", "a"):
        core.store.put_node(Node(nid, nid, "text/plain", 0.0, 0.0, None, None))
    core.store.put_edge("W", "a", origin=True, propagate=Mask.of(ACTIONS).code)
    core.store.put_grant(GrantRow("g-W", "P", "W", Mask.of(ACTIONS).code, "active"))
    return core


def _doc(gid, who, on, actions, effect="allow"):
    return {"id": gid, "grantee_type": "user", "grantee_id": who, "resource_id": on,
            "granted_by": "P", "effect": effect, "state": "active",
            **{f"can_{a}": (a in actions) for a in ACTIONS}}


def _held(core, who, on):
    return {g.id for g in core.store.grants_of_on(who, [on])}


def test_the_mirror_copies_no_allow_reach_already_gives(tmp_path, monkeypatch):
    core = _core(tmp_path, monkeypatch)
    core_grants.mirror(_doc("g-a", "P", "a", ACTIONS))           # P's owner grant inside W
    assert _held(core, "P", "a") == set()
    core.store.put_grant(GrantRow("g-a2", "P", "a", Mask.of(ACTIONS).code, "active"))
    core_grants.mirror(_doc("g-a2", "P", "a", ACTIONS))          # a copy already there goes
    assert _held(core, "P", "a") == set()


def test_the_mirror_still_copies_a_share_a_deny_and_what_reach_lacks(tmp_path, monkeypatch):
    core = _core(tmp_path, monkeypatch)
    core_grants.mirror(_doc("share-a", "R", "a", ("read",)))      # R holds nothing above
    assert _held(core, "R", "a") == {"share-a"}
    core_grants.mirror(_doc("deny-a", "P", "a", ("update",), effect="deny"))
    assert "deny-a" in _held(core, "P", "a")
    core_grants.mirror(_doc("g-elsewhere", "P", "X", ("read",)))  # a node above none of P's grants
    assert _held(core, "P", "X") == {"g-elsewhere"}
