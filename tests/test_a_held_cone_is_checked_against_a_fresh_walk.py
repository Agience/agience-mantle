"""A cone served from what is held is checked against a fresh walk of the store.

`search.mantle.lightcone` serves a held or carried cone without reading the store. The shadow
check walks that cone again on a background thread, once per cone per generation, and compares
the sets: a match counts as checked, a mismatch is counted, logged and drops the held cone, so
the next read walks it. These tests run on a real on-disk lattice.
"""

from __future__ import annotations

import logging
import uuid

import pytest

from mantle.attenuation import ACTIONS
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle import lightcone
from mantle.search.mantle.lightcone import LightConeResolver, shadow_counts, shadow_settle


@pytest.fixture(autouse=True)
def _test_master_key(monkeypatch):
    from mantle.services import content_crypto

    monkeypatch.setattr(
        content_crypto, "_default_master_key",
        lambda principal_id, collection_id=None, *, may_create=False, creator_id=None: b"\x01" * 32,
    )
    monkeypatch.setattr(
        content_crypto, "_default_collection_key",
        lambda principal_id, collection_id, *, may_create=False, creator_id=None: b"\x02" * 32,
    )


@pytest.fixture(autouse=True)
def _every_cone_checked(monkeypatch):
    """The check runs with no rest between checks, so each read these tests make is checked."""
    monkeypatch.setattr(lightcone, "SHADOW_DUTY", 1.0)
    monkeypatch.setattr(lightcone, "_shadow_rest_until", 0.0)


@pytest.fixture()
def store(tmp_path):
    from mantle.db import lattice_api as la

    return la.open_database(str(tmp_path / "lat.db"), origin="test-shadow")


def _grant(store, resource_id, grantee="alice"):
    from mantle.db import lattice_api as la

    la.create_grant(store, GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by="owner", effect="allow",
        state=GrantEntity.STATE_ACTIVE, **{f"can_{a}": (a == "read") for a in ACTIONS},
    ))


def _read(store, who="alice"):
    r = LightConeResolver(store)
    got = r.resolve(who, "read")
    shadow_settle()
    return got, r.read_of(who, "read")[0]


def _delta(before):
    now = shadow_counts()
    return {k: now[k] - before[k] for k in now}


def test_a_held_cone_is_checked_once_per_generation_and_a_carried_one_again(store) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    before = shadow_counts()

    assert _read(store) == ({"ws", "doc"}, "rebuilt")
    assert _delta(before)["checked"] == 0, "a walked cone is already fresh"
    assert _read(store) == ({"ws", "doc"}, "held")
    assert _delta(before)["checked"] == 1
    assert _read(store) == ({"ws", "doc"}, "held")
    assert _delta(before)["checked"] == 1, "the same cone at the same generation was checked twice"

    la.add_artifact_to_collection(store, "ws", "more", origin=True, propagate=None)
    assert _read(store) == ({"ws", "doc", "more"}, "carried")
    d = _delta(before)
    assert d["checked"] == 2 and d["mismatched"] == 0 and d["failed"] == 0, d


def test_a_wrong_held_cone_is_found_and_the_next_read_walks_it(store, caplog) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    _read(store)
    held = lightcone._cones[store.conn]
    (key,) = [k for k in held if k[0] == "alice" and k[2] == "read"]
    wrong = lightcone._Cone(held[key].gen, held[key].until, frozenset({"ws"}),
                            held[key].denied, held[key].seeds)
    held[key] = wrong
    before = shadow_counts()

    with caplog.at_level(logging.WARNING, logger="mantle.search.mantle.lightcone"):
        assert _read(store) == ({"ws"}, "held")
    d = _delta(before)
    assert d["mismatched"] == 1 and d["checked"] == 1, d
    assert any("shadow mismatch" in r.getMessage() for r in caplog.records)
    assert key not in held, "the wrong cone is still held"
    assert _read(store) == ({"ws", "doc"}, "rebuilt")


def test_a_check_finding_one_under_way_leaves_the_cone_for_a_later_read(store, monkeypatch) -> None:
    import threading

    _grant(store, "ws")
    _read(store)
    gate = threading.Event()
    real = lightcone._resolve_fresh

    def slow(self, *a, **kw):
        gate.wait(10)
        return real(self, *a, **kw)

    monkeypatch.setattr(lightcone, "_resolve_fresh", slow)
    _grant(store, "ws", grantee="bob")
    LightConeResolver(store).resolve("bob", "read")     # walked: nothing to check
    before = shadow_counts()
    LightConeResolver(store).resolve("bob", "read")     # held: starts bob's check, which waits
    LightConeResolver(store).resolve("alice", "read")   # carried: finds bob's check under way
    assert _delta(before)["busy"] == 1
    gate.set()
    shadow_settle()
    monkeypatch.setattr(lightcone, "_resolve_fresh", real)
    assert _read(store)[1] == "held"
    assert _delta(before)["checked"] >= 2, "the cone left while busy was never checked"


def test_the_check_rests_after_each_check_for_its_duty_cycle(store, monkeypatch) -> None:
    import time

    real = lightcone._resolve_fresh

    def slow(self, *a, **kw):
        time.sleep(0.05)
        return real(self, *a, **kw)

    monkeypatch.setattr(lightcone, "_resolve_fresh", slow)
    monkeypatch.setattr(lightcone, "SHADOW_DUTY", 0.1)
    _grant(store, "ws")
    _grant(store, "theirs", grantee="bob")
    LightConeResolver(store).resolve("alice", "read")
    LightConeResolver(store).resolve("bob", "read")
    before = shadow_counts()
    LightConeResolver(store).resolve("alice", "read")   # held: checked, then the check rests
    shadow_settle()
    assert lightcone._shadow_rest_until - time.monotonic() > 0.3, "the check did not rest"
    LightConeResolver(store).resolve("bob", "read")     # held, while the check rests
    d = _delta(before)
    assert d["checked"] == 1 and d["paced"] == 1, d
