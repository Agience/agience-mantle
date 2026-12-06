"""A light cone is read once and held, and carried over the reach writes that move it.

`search.mantle.lightcone` holds each resolved cone per store, keyed on the principal, its kind
and the action. Every grant write and every containment or context edge written moves the
store's reach generation in the writing transaction and logs the step, so a held cone reads the
steps since its generation: one outside it keeps it, an origin edge added under it extends it,
and one that touches it otherwise walks it again. These tests run on a real on-disk lattice: the
generation and its log live in the store.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from mantle.attenuation import ACTIONS
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle import lightcone
from mantle.search.mantle.lightcone import LightConeResolver, reach_generation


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


@pytest.fixture()
def store(tmp_path):
    from mantle.db import lattice_api as la

    return la.open_database(str(tmp_path / "lat.db"), origin="test-cone")


@pytest.fixture()
def reads(monkeypatch):
    """Counts the walks a resolve makes: one per cone walked, none per cone held or carried."""
    n = {"walks": 0}
    real = LightConeResolver.walk

    def counted(self, *a, **kw):
        n["walks"] += 1
        return real(self, *a, **kw)

    monkeypatch.setattr(LightConeResolver, "walk", counted)
    return n


def _grant(store, resource_id, grantee="alice", *, grantee_type="user", **kw):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type=grantee_type,
        grantee_id=grantee, granted_by="owner", effect="allow",
        state=GrantEntity.STATE_ACTIVE,
        **{**{f"can_{a}": (a == "read") for a in ACTIONS}, **kw},
    )
    la.create_grant(store, g)
    return g


def test_a_second_resolve_reads_the_held_cone(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)

    first = LightConeResolver(store).resolve("alice", "read")
    second = LightConeResolver(store).resolve("alice", "read")

    assert first == second == {"ws", "doc"}
    assert reads["walks"] == 1, "the second resolve read the store again"
    second.add("not-in-the-cone")
    assert LightConeResolver(store).resolve("alice", "read") == {"ws", "doc"}, (
        "a caller changing its set changed the held cone")


def test_each_reach_write_moves_the_generation_and_the_cone(store, reads) -> None:
    from mantle.db import lattice_api as la

    g = _grant(store, "ws")
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws"}
    gen = reach_generation(store)

    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    assert reach_generation(store) > gen
    assert r.resolve("alice", "read") == {"ws", "doc"}
    gen = reach_generation(store)

    _grant(store, "other")
    assert reach_generation(store) > gen
    assert r.resolve("alice", "read") == {"ws", "doc", "other"}
    gen = reach_generation(store)

    assert la.remove_artifact_from_collection(store, "ws", "doc")
    assert reach_generation(store) > gen
    assert r.resolve("alice", "read") == {"ws", "other"}
    gen = reach_generation(store)

    assert la.delete_artifact(store, g.id)
    assert reach_generation(store) > gen
    assert r.resolve("alice", "read") == {"other"}
    assert reads["walks"] == 3, "the edge or the grant added under the cone walked it again"


def test_a_write_that_is_not_reach_keeps_the_cone(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    LightConeResolver(store).resolve("alice", "read")
    gen = reach_generation(store)

    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    after_edge = reach_generation(store)
    assert after_edge == gen + 1, "re-adding the same edge moved the generation"


def test_a_write_from_another_connection_is_seen(store, tmp_path, reads) -> None:
    """The generation is in the file, so a second process writing the same store drops the
    cone this one holds."""
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    assert LightConeResolver(store).resolve("alice", "read") == {"ws"}

    other = la.open_database(str(tmp_path / "lat.db"), origin="test-cone")
    _grant(other, "elsewhere")

    assert LightConeResolver(store).resolve("alice", "read") == {"ws", "elsewhere"}


def test_a_grant_expiry_ends_the_held_cone(store, reads, monkeypatch) -> None:
    soon = datetime.now(timezone.utc) + timedelta(hours=1)
    _grant(store, "ws", expires_at=soon.isoformat())
    LightConeResolver(store).resolve("alice", "read")
    LightConeResolver(store).resolve("alice", "read")
    assert reads["walks"] == 1

    later = soon.timestamp() + 1
    monkeypatch.setattr(lightcone.time, "time", lambda: later)
    LightConeResolver(store).resolve("alice", "read")
    assert reads["walks"] == 2, "a cone was held past its grant's expiry"


def test_the_sorted_cone_is_the_cone_in_id_order(store) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    for child in ("c", "a", "b"):
        la.add_artifact_to_collection(store, "ws", child, origin=True, propagate=None)
    r = LightConeResolver(store)

    assert r.sorted_cone("alice", "read") == ("a", "b", "c", "ws")
    assert r.sorted_last("alice", "read") == ("a", "b", "c", "ws")
    assert r.sorted_last("bob", "read") is None, "sorted_last answered for a cone never read"


def test_a_grant_key_principal_is_resolved_each_time(store, reads) -> None:
    _grant(store, "ws", grantee="key-1", grantee_type="grant_key")
    LightConeResolver(store).resolve("key-1", "read", principal_type="grant_key")
    LightConeResolver(store).resolve("key-1", "read", principal_type="grant_key")
    assert reads["walks"] == 2


def test_principals_and_actions_are_held_apart(store) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    _grant(store, "theirs", grantee="bob")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=["read"])
    r = LightConeResolver(store)

    assert r.resolve("alice", "read") == {"ws", "doc"}
    assert r.resolve("bob", "read") == {"theirs"}
    assert r.resolve("alice", "update") == set()


def _deny(store, resource_id, grantee="alice"):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by="owner", effect="deny",
        state=GrantEntity.STATE_ACTIVE, **{f"can_{a}": (a == "read") for a in ACTIONS},
    )
    la.create_grant(store, g)
    return g


def test_an_edge_written_outside_the_cone_keeps_it(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    _grant(store, "board", grantee="bob")
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws"}

    for i in range(5):
        la.add_artifact_to_collection(store, "board", f"note-{i}", origin=True, propagate=None)
    assert la.remove_artifact_from_collection(store, "board", "note-0")
    _grant(store, "more", grantee="bob")

    assert r.resolve("alice", "read") == {"ws"}
    assert reads["walks"] == 1, "a write outside the cone walked it again"


def test_an_edge_added_under_the_cone_extends_it_with_the_child_s_members(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "folder", "inner", origin=True, propagate=None)
    la.add_artifact_to_collection(store, "inner", "leaf", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws"}

    la.add_artifact_to_collection(store, "ws", "folder", origin=True, propagate=None)
    la.add_artifact_to_collection(store, "ws", "seen", origin=False, propagate=None)
    la.add_artifact_to_collection(store, "ws", "edit-only", origin=True, propagate=["update"])

    # A conducting link extends the cone as a creation edge does; one that does not carry read
    # (`edit-only`) does not.
    assert r.resolve("alice", "read") == {"ws", "folder", "inner", "leaf", "seen"}
    assert reads["walks"] == 1, "an edge added under the cone walked it again"
    assert r.resolve("alice", "read") == r.walk("alice", "read")


def test_a_removal_under_the_cone_walks_it_again(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws", "doc"}

    assert la.remove_artifact_from_collection(store, "ws", "doc")
    assert r.resolve("alice", "read") == {"ws"}
    assert reads["walks"] == 2


def test_an_edge_added_under_a_deny_walks_the_cone_again(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    la.add_artifact_to_collection(store, "ws", "secret", origin=True, propagate=None)
    _deny(store, "secret")
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws", "doc"}

    la.add_artifact_to_collection(store, "secret", "doc", origin=True, propagate=None)
    assert r.resolve("alice", "read") == {"ws"}, "a member placed under a deny stayed readable"
    assert reads["walks"] == 2


def test_a_gap_in_the_log_walks_the_cone_again(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    r = LightConeResolver(store)
    r.resolve("alice", "read")
    la.add_artifact_to_collection(store, "elsewhere", "x", origin=True, propagate=None)
    with store.conn.write() as cur:
        cur.execute("DELETE FROM reach_change")

    assert r.resolve("alice", "read") == {"ws"}
    assert reads["walks"] == 2, "a cone was carried over steps it could not read"


def test_a_carried_cone_is_the_walked_cone_over_any_writes(store) -> None:
    """A seeded sweep of edge adds, removals and grants: after each write the held cone, carried
    or walked, is exactly what a fresh walk of the store reads."""
    import random

    from mantle.db import lattice_api as la

    rnd = random.Random(420)
    nodes = [f"n{i}" for i in range(14)]
    _grant(store, "n0")
    _grant(store, "n7", grantee="bob")
    r = LightConeResolver(store)
    for step in range(120):
        pick = rnd.random()
        a, b = rnd.sample(nodes, 2)
        if pick < 0.55:
            la.add_artifact_to_collection(store, a, b, origin=rnd.random() < 0.85,
                                          propagate=rnd.choice([None, None, ["read"], ["update"]]))
        elif pick < 0.8:
            la.remove_artifact_from_collection(store, a, b)
        elif pick < 0.9:
            _grant(store, a, grantee=rnd.choice(["alice", "bob"]))
        else:
            _deny(store, a, grantee=rnd.choice(["alice", "bob"]))
        for who in ("alice", "bob"):
            assert r.resolve(who, "read") == r.walk(who, "read"), (step, who)


def test_each_read_says_whether_the_cone_was_held_or_rebuilt_and_at_which_generation(store) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    r = LightConeResolver(store)
    assert r.read_of("alice") is None, "no cone read yet"
    r.resolve("alice", "read")
    gen = reach_generation(store)
    assert r.read_of("alice") == ("rebuilt", gen)
    r.resolve("alice", "read")
    assert r.read_of("alice") == ("held", gen)
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    moved = reach_generation(store)
    assert moved != gen
    r.resolve("alice", "read")
    assert r.read_of("alice") == ("carried", moved), "an edge added under the cone carries it"
    assert la.remove_artifact_from_collection(store, "ws", "doc")
    gone = reach_generation(store)
    r.resolve("alice", "read")
    assert r.read_of("alice") == ("rebuilt", gone), "a removal under the cone walks it again"
    assert r.read_of("alice", "update") is None, "actions are read apart"


def test_a_grant_to_the_principal_on_a_new_resource_carries_the_cone(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "new", "inside", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws"}

    _grant(store, "new")
    gen = reach_generation(store)
    assert r.resolve("alice", "read") == {"ws", "new", "inside"}
    assert r.read_of("alice") == ("carried", gen), "a new grant to the principal walked the cone"
    assert reads["walks"] == 1
    assert r.resolve("alice", "read") == r.walk("alice", "read")


def test_a_context_edge_under_the_cone_keeps_it(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws", "doc"}

    la.add_artifact_to_collection(store, "doc", "cited", relationship="context")
    la.add_artifact_to_collection(store, "ws", "cited", relationship="context")
    assert la.remove_artifact_from_collection(store, "doc", "cited")

    assert r.resolve("alice", "read") == {"ws", "doc"}
    assert reads["walks"] == 1, "a context edge walked the cone again"
    assert r.resolve("alice", "read") == r.walk("alice", "read")


def test_a_revoked_grant_or_a_new_deny_walks_the_cone_again(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    g = _grant(store, "other")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws", "doc", "other"}

    assert la.delete_artifact(store, g.id)
    assert r.resolve("alice", "read") == {"ws", "doc"}
    assert reads["walks"] == 2

    _deny(store, "doc")
    assert r.resolve("alice", "read") == {"ws"}
    assert reads["walks"] == 3


def test_an_edge_narrowed_above_a_member_walks_the_cone_again(store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws", "doc"}

    assert la.set_edge_propagate(store, "ws", "doc", ["update"])
    assert r.resolve("alice", "read") == {"ws"}
    assert reads["walks"] == 2

    assert la.set_edge_propagate(store, "ws", "doc", ["read"])
    assert r.resolve("alice", "read") == {"ws", "doc"}
    assert reads["walks"] == 2, "an edge opened under the cone walked it again"


def test_concurrent_resolves_of_a_stale_cone_walk_it_once(store, reads) -> None:
    import threading

    from mantle.db import lattice_api as la

    _grant(store, "ws")
    LightConeResolver(store).resolve("alice", "read")
    la.add_artifact_to_collection(store, "elsewhere", "x", origin=True, propagate=None)
    with store.conn.write() as cur:
        cur.execute("DELETE FROM reach_change")

    start, out = threading.Barrier(6), []

    def read() -> None:
        start.wait()
        out.append(LightConeResolver(store).resolve("alice", "read"))

    threads = [threading.Thread(target=read) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == [{"ws"}] * 6
    assert reads["walks"] == 2, "concurrent requests each walked the same stale cone"


def test_concurrent_resolves_after_a_write_carry_the_cone_once(store, reads, monkeypatch) -> None:
    """Readers of one cone that arrive together after a reach write carry it once: the first
    holds it at the new generation and the rest read it held. Carried by every reader at once, a
    grant step rereads the principal's grants on each thread, and on a store with a grant per
    artifact those readers held each other up for seconds (B-924)."""
    import threading
    import time

    from mantle.db import lattice_api as la

    _grant(store, "ws")
    la.add_artifact_to_collection(store, "new", "inside", origin=True, propagate=None)
    LightConeResolver(store).resolve("alice", "read")
    _grant(store, "new")

    carries, real = [], LightConeResolver._carry

    def slow_carry(self, *a, **kw):
        carries.append(1)
        time.sleep(0.05)                 # long enough that every reader arrives while it runs
        return real(self, *a, **kw)

    monkeypatch.setattr(LightConeResolver, "_carry", slow_carry)
    start, out = threading.Barrier(6), []

    def read() -> None:
        start.wait()
        out.append(LightConeResolver(store).resolve("alice", "read"))

    threads = [threading.Thread(target=read) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == [{"ws", "new", "inside"}] * 6
    assert len(carries) == 1, "each concurrent reader carried the same cone"
    assert reads["walks"] == 1


def test_a_cone_held_at_a_later_generation_answers_an_earlier_reader(store, reads) -> None:
    """A reader whose generation is older than the held cone reads the held cone, and a cone
    from an earlier generation never replaces a later one."""
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    r = LightConeResolver(store)
    r.resolve("alice", "read")
    early = reach_generation(store)
    key = ("alice", "user", "read", ())
    with lightcone._cones_lock:
        stale = lightcone._cones[store.conn][key]
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    assert r.resolve("alice", "read") == {"ws", "doc"}
    later = reach_generation(store)
    assert later > early

    c = r._from_held(store.conn, key, early, "alice", "read", "user", carry=False)
    assert c is not None and c.gen == later and c.ids == {"ws", "doc"}
    LightConeResolver._hold(store.conn, key, stale)
    with lightcone._cones_lock:
        assert lightcone._cones[store.conn][key].gen == later
    assert r.resolve("alice", "read") == {"ws", "doc"}
    assert reads["walks"] == 1


def test_a_carried_cone_is_the_walked_cone_over_every_kind_of_write(store) -> None:
    """A seeded sweep over edge adds, changes and removals, context edges, grants, revokes,
    denies and relabels: after each write the held cone is what a fresh walk reads."""
    import random

    from mantle.db import lattice_api as la

    rnd = random.Random(842)
    nodes = [f"n{i}" for i in range(14)]
    held = [_grant(store, "n0"), _grant(store, "n7", grantee="bob")]
    r = LightConeResolver(store)
    for step in range(200):
        pick = rnd.random()
        a, b = rnd.sample(nodes, 2)
        if pick < 0.35:
            la.add_artifact_to_collection(store, a, b, origin=rnd.random() < 0.85,
                                          propagate=rnd.choice([None, None, ["read"], ["update"]]))
        elif pick < 0.5:
            la.set_edge_propagate(store, a, b, rnd.choice([None, ["read"], ["update"]]))
        elif pick < 0.65:
            la.remove_artifact_from_collection(store, a, b)
        elif pick < 0.75:
            la.add_artifact_to_collection(store, a, b, relationship="context")
        elif pick < 0.85:
            held.append(_grant(store, a, grantee=rnd.choice(["alice", "bob"])))
        elif pick < 0.92 and held:
            la.delete_artifact(store, held.pop(rnd.randrange(len(held))).id)
        elif pick < 0.97:
            _deny(store, a, grantee=rnd.choice(["alice", "bob"]))
        else:
            store.artifacts.relabel_state("draft")
        for who in ("alice", "bob"):
            assert r.resolve(who, "read") == r.walk(who, "read"), (step, who)


@pytest.fixture()
def rereads(monkeypatch):
    """Counts the times a carry or a walk reads every grant the principal holds."""
    from mantle.db import lattice_api as la

    n = {"rereads": 0}
    for name in ("get_active_grants_for_grantee", "active_reach_grants"):
        real = getattr(la, name)

        def counted(*a, _real=real, **kw):
            n["rereads"] += 1
            return _real(*a, **kw)

        monkeypatch.setattr(la, name, counted)
    return n


def test_a_new_grant_to_the_principal_is_read_alone(store, reads, rereads) -> None:
    from mantle.db import lattice_api as la

    for i in range(5):
        _grant(store, f"held{i}")
    la.add_artifact_to_collection(store, "new0", "inside", origin=True, propagate=None)
    r = LightConeResolver(store)
    r.resolve("alice", "read")
    base = rereads["rereads"]

    _grant(store, "new0")
    _grant(store, "new1")
    _grant(store, "theirs", grantee="bob")
    gen = reach_generation(store)
    got = r.resolve("alice", "read")
    assert r.read_of("alice") == ("carried", gen)
    assert {"new0", "inside", "new1"} <= got and "theirs" not in got
    assert reads["walks"] == 1 and rereads["rereads"] == base, "a new grant reread every grant"
    assert got == r.walk("alice", "read")


def test_a_new_grant_that_seeds_nothing_carries_the_cone_unchanged(store, reads, rereads) -> None:
    _grant(store, "ws")
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws"}
    base = rereads["rereads"]

    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    _grant(store, "expired", expires_at=past)
    _grant(store, "writes", can_read=False, can_update=True)
    _grant(store, "keyed", grantee_type="grant_key")
    assert r.resolve("alice", "read") == {"ws"}
    assert reads["walks"] == 1 and rereads["rereads"] == base
    assert r.resolve("alice", "read") == r.walk("alice", "read")


def test_a_new_deny_or_a_changed_grant_is_read_again(store, reads, rereads, monkeypatch) -> None:
    """The grant written is read again by its id (`reach_grants_by_id`), not every grant."""
    from mantle.db import lattice_api as la

    g = _grant(store, "ws")
    la.add_artifact_to_collection(store, "ws", "doc", origin=True, propagate=None)
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws", "doc"}
    base = rereads["rereads"]
    by_id = []
    real = la.reach_grants_by_id
    monkeypatch.setattr(la, "reach_grants_by_id",
                        lambda db, ids, *a, **k: by_id.append(set(ids)) or real(db, ids, *a, **k))

    g.expires_at = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    la.update_grant(store, g)
    assert r.resolve("alice", "read") == {"ws", "doc"}
    assert {g.id} in by_id, "a grant changed in place was not read again"
    assert rereads["rereads"] == base

    _deny(store, "doc")
    assert r.resolve("alice", "read") == {"ws"}
    assert r.resolve("alice", "read") == r.walk("alice", "read")


def test_a_grant_moved_to_the_principal_carries_the_cone_and_one_moved_away_does_not(
        store, reads) -> None:
    from mantle.db import lattice_api as la

    _grant(store, "ws")
    g = _grant(store, "theirs", grantee="bob")
    r = LightConeResolver(store)
    assert r.resolve("alice", "read") == {"ws"}
    assert r.resolve("bob", "read") == {"theirs"}

    g.grantee_id = "alice"
    la.update_grant(store, g)
    assert r.resolve("alice", "read") == {"ws", "theirs"}
    assert r.read_of("alice")[0] == "carried"
    assert r.resolve("bob", "read") == set()
    assert r.resolve("alice", "read") == r.walk("alice", "read")
    assert r.resolve("bob", "read") == r.walk("bob", "read")


def test_a_grant_step_names_the_grant(store) -> None:
    g = _grant(store, "ws")
    rows = store.conn.read().execute(
        "SELECT src, dst, mask FROM reach_change WHERE kind = 'grant' ORDER BY gen").fetchall()
    assert [tuple(x) for x in rows][-1] == ("alice", "", g.id)
