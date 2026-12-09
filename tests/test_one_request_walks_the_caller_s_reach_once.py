"""One request walks the caller's reach once per action, whatever access paths its handler takes.

A walk of the caller's reach is a `diamond.Visible` built from the caller's seeds. A caller holding
tens of thousands of grants pays for each one: on prod, one MCP call spent minutes in `check_access`,
`allowed_actions` and the oracle's `visible_of`, each building its own walk for the same caller and
the same artifacts. Inside one request (`request_scope.one_read`, opened for each MCP message):

- `check_access` keeps the walk from the caller's whole seed set for the request, so every check
  of one action reuses it, with its own `read_memo` or none;
- `visible_of` keeps each target's answer, so a target is walked once a request;
- a grant or edge the request writes drops what the scope holds (`seq.reach_moved`), so the next
  check reads the store as the write left it.
"""
from __future__ import annotations

import uuid

import pytest
from fastapi import HTTPException

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.routers import mcp_router
from mantle.search.mantle import diamond
from mantle.search.mantle.lightcone import LightConeResolver
from mantle.search.mantle.request_scope import _ONE_READ, one_read
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import allowed_actions, check_access

from .test_an_access_check_reads_the_callers_grants_once import _auth, _board
from .test_there_is_no_promotion_state import OTHER, USER, real_node

#: The grants the caller holds elsewhere: a long-lived account's, the size prod's runs to.
GRANTS = 20_000


def _hold_many(db) -> None:
    """GRANTS read grants for the caller on things outside the board, written in one batch."""
    db.artifacts.put_many([la._to_grant_doc(Grant(
        id=str(uuid.uuid4()), resource_id="made-" + uuid.uuid4().hex, grantee_type="user",
        grantee_id=OTHER, granted_by=USER, state=Grant.STATE_ACTIVE,
        **{f"can_{a}": a == "read" for a in ACTIONS})) for _ in range(GRANTS)])


@pytest.fixture
def walks(monkeypatch):
    """Each walk of the caller's whole reach: (action, seeds) for a `Visible` built from at least
    GRANTS allow seeds; `near` counts the walks from a few seeds (`visible_of`)."""
    seen = {"whole": [], "near": 0}
    real = diamond.Visible.__init__

    def counted(self, db, allow, deny, action, **kw):
        allow = list(allow)
        if len(allow) >= GRANTS:
            seen["whole"].append(action)
        else:
            seen["near"] += 1
        real(self, db, allow, deny, action, **kw)
    monkeypatch.setattr(diamond.Visible, "__init__", counted)
    return seen


async def _world(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    _board_id, ids, _grant = await _board(db, 6)
    _hold_many(db)
    return db, ids


async def test_a_request_walks_the_whole_reach_once_per_action(tmp_path, monkeypatch, walks):
    db, ids = await _world(tmp_path, monkeypatch)
    with one_read():
        docs = [{"id": i} for i in ids]
        assert [c["id"] for c in artifacts._readable_members(docs, _auth(OTHER), db)] == ids
        artifacts._attach_allowed_actions(db, _auth(OTHER), docs)
        assert all("read" in d["allowed_actions"] for d in docs)
        for i in ids:
            check_access(_auth(OTHER), i, "read", db)
            assert "read" in allowed_actions(_auth(OTHER), i, db)
    per_action = {a: walks["whole"].count(a) for a in set(walks["whole"])}
    assert per_action.get("read") == 1 and set(per_action.values()) == {1}, per_action


async def test_outside_a_request_each_check_walks(tmp_path, monkeypatch, walks):
    db, ids = await _world(tmp_path, monkeypatch)
    for i in ids[:3]:
        check_access(_auth(OTHER), i, "read", db)
    assert walks["whole"] == ["read"] * 3


async def test_a_target_is_walked_once_a_request(tmp_path, monkeypatch, walks):
    db, ids = await _world(tmp_path, monkeypatch)
    resolver = LightConeResolver(db)
    monkeypatch.setattr(resolver, "_from_held", lambda *a, **k: None)
    with one_read():
        first = resolver.visible_of(OTHER, ids[:3])
        built = walks["near"] + len(walks["whole"])
        assert resolver.visible_of(OTHER, ids[:3]) == first == set(ids[:3])
        assert resolver.visible_of(OTHER, ids[1:2]) == {ids[1]}
        assert walks["near"] + len(walks["whole"]) == built


async def test_a_grant_the_request_writes_answers_its_next_check(tmp_path, monkeypatch):
    db, _ids = await _world(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        private = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                      name="Private").id
    with one_read():
        with pytest.raises(HTTPException):
            check_access(_auth(OTHER), private, "read", db)
        assert LightConeResolver(db).visible_of(OTHER, [private]) == set()
        la.create_grant(db, Grant(id="g-private", resource_id=private, grantee_type="user",
                                  grantee_id=OTHER, granted_by=USER, can_read=True))
        check_access(_auth(OTHER), private, "read", db)
        assert LightConeResolver(db).visible_of(OTHER, [private]) == {private}


async def test_each_mcp_message_is_one_request(monkeypatch):
    scopes = []

    async def dispatch(msg, **_kw):
        scopes.append(_ONE_READ.get())
        return {"jsonrpc": "2.0", "id": msg.get("id"), "result": {}}
    monkeypatch.setattr(mcp_router, "_dispatch", dispatch)

    class _Req:
        def __init__(self, body):
            self._body = body

        async def json(self):
            return self._body

    await mcp_router.mcp_post(_Req({"jsonrpc": "2.0", "id": 1, "method": "ping"}), auth=None,
                              store_db=None)
    await mcp_router.mcp_post(_Req([{"jsonrpc": "2.0", "id": 2, "method": "ping"},
                                    {"jsonrpc": "2.0", "id": 3, "method": "ping"}]),
                              auth=None, store_db=None)
    assert len(scopes) == 3 and all(s is not None for s in scopes)
    assert scopes[1] is not scopes[2]
    assert _ONE_READ.get() is None
