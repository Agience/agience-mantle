"""Using a grant key writes nothing to the store.

Authentication is a read. A write per request would take the write lock and a new replicated
seq for every call a key makes, and a grant write moves the reach generation, so a busy key
would have every held cone walked again.
"""
from __future__ import annotations

from mantle.db import backend as store
from mantle.search.mantle.lightcone import reach_generation
from mantle.services import grant_key_service
from mantle.services.dependencies import resolve_auth

from .test_an_access_check_reads_the_callers_grants_once import _board
from .test_there_is_no_promotion_state import OTHER, real_node


async def test_a_hundred_requests_with_one_key_write_no_grant_and_move_no_reach(
        tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    board, _ids, _ = await _board(db, 1)
    root, raw = grant_key_service.mint(db, user_id=OTHER, name="agent", resource_id=board,
                                       flags={"can_read": True})
    writes = []
    real_update = store.update_grant
    monkeypatch.setattr(store, "update_grant",
                        lambda *a, **k: writes.append(a) or real_update(*a, **k))
    before = reach_generation(db)
    for _ in range(100):
        ctx = resolve_auth(token=raw, store_db=db)
        assert ctx.principal_type == "grant_key" and ctx.principal_id == root.id
    assert writes == []
    assert reach_generation(db) == before
