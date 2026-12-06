"""A search settles which collections its reader may open once, from the diamond resolver.

A reader of thousands of collections, each its own owner, had each collection's key checked by a
walk of its own: a seek up the collection's chain for an allow, and another for a deny. The search
now asks the resolver once (`LightConeResolver.visible_of`) for every collection it will open, and
each key check answers from that set, a deny included, since the cone carries it.
"""
from __future__ import annotations

import uuid

from mantle.db import lattice_api as la
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _found, _note
from .test_there_is_no_promotion_state import USER, real_node

COLLECTIONS = 12


async def _world(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    # The node's own key checks, which the test node replaces with one that grants every key.
    oracle = wiring._build_oracle()
    monkeypatch.setattr(oracle, "_verifier", LightConeGrantVerifier(db))
    oracle.evict()
    with acting_as(USER, principal_type="user"):
        homes = [ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE,
                                     name="Collection %d" % i).id for i in range(COLLECTIONS)]
    notes = [await _note(db, h, "Note %d" % i, "lanternfish marker %d" % i)
             for i, h in enumerate(homes)]
    return db, homes, notes


def _asks(monkeypatch):
    """How many times the key checks asked the resolver, and for how many collections in all."""
    n = {"asks": 0, "targets": 0}
    real = LightConeGrantVerifier._resolve_visible

    def counted(self, requester_id, requester_type, wanted, action):
        n["asks"] += 1
        n["targets"] += len(wanted)
        return real(self, requester_id, requester_type, wanted, action)

    monkeypatch.setattr(LightConeGrantVerifier, "_resolve_visible", counted)
    return n


async def test_a_search_asks_the_resolver_once_for_its_keys(tmp_path, monkeypatch):
    db, homes, notes = await _world(tmp_path, monkeypatch)
    n = _asks(monkeypatch)
    found = await _found(db, "lanternfish")
    assert set(notes) <= found
    assert n["asks"] == 1 and n["targets"] >= COLLECTIONS, n


async def test_a_deny_still_closes_its_collection(tmp_path, monkeypatch):
    db, homes, notes = await _world(tmp_path, monkeypatch)
    db.artifacts.put_many([la._to_grant_doc(Grant(
        id=str(uuid.uuid4()), resource_id=homes[0], grantee_type="user", grantee_id=USER,
        granted_by=USER, state=Grant.STATE_ACTIVE, effect="deny", can_read=True))])
    n = _asks(monkeypatch)
    found = await _found(db, "lanternfish")
    assert notes[0] not in found
    assert set(notes[1:]) <= found
    # The cone carries the deny: a reader who holds one is settled in the same single ask.
    assert n["asks"] == 1, n
