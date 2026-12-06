"""`visible_of` is the light cone at the targets: for every world, grant set, action and target
set below, `visible_of(T)` equals `walk() & T`, walked from both ends without the
whole cone. A down walk too wide to read leaves the up walk to settle it, with the same answer."""
from __future__ import annotations

import random
from unittest.mock import patch

import pytest

from mantle.db import backend as db_store
from mantle.db import lattice_api
from mantle.db.edge import EdgesTruncated
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle import LightConeResolver
from mantle.search.mantle.diamond import Reach, Visible

pytestmark = pytest.mark.usefixtures("content_keys")

ACTIONS = ("read", "update")


def _art(db, aid):
    lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id="", name=aid,
                                             content="x", created_by="u-1", modified_by="u-1"))


def _grant(resource_id, effect="allow"):
    return GrantEntity(resource_id=resource_id, grantee_type="user", grantee_id="u-1",
                       granted_by="admin", effect=effect, can_read=True, can_update=True)


def _world(tmp_path, seed):
    """Nested collections with masked edges, non-origin links and cycles."""
    rng = random.Random(seed)
    db = lattice_api.LatticeDatabase(str(tmp_path / ("w%d.db" % seed)), origin="node-a")
    nodes = ["n%d" % i for i in range(36)]
    for n in nodes:
        _art(db, n)
    for _ in range(70):
        a, b = rng.sample(nodes, 2)
        origin = rng.random() < 0.8
        propagate = rng.choice([None, None, ["update"], ["read", "update"]])
        try:
            lattice_api.add_artifact_to_collection(db, a, b, origin=origin, propagate=propagate)
        except Exception:
            pass                         # an edge the store refuses is simply not in the world
    return db, nodes


def _patched(db):
    """The grants are patched rather than written, so the reach generation does not move: the
    grants held at it (`lightcone._grants_held`) are dropped before each patched read."""
    from mantle.search.mantle import lightcone
    lightcone._grants_held.pop(db.conn, None)


def _cone(db, grants, action):
    _patched(db)
    with patch.object(db_store, "get_active_grants_for_grantee", return_value=grants), \
            patch.object(db_store, "active_reach_grants", return_value=grants):
        return LightConeResolver(db).walk("u-1", action)


def _on(grants):
    """`lattice_api.active_reach_grants_on` over `grants`: those on the resources asked."""
    return lambda _db, _who, resource_ids, *_a, **_k: [
        g for g in grants if g.resource_id in set(resource_ids)]


def _visible(db, grants, targets, action):
    _patched(db)
    with patch.object(db_store, "get_active_grants_for_grantee", return_value=grants), \
            patch.object(db_store, "active_reach_grants", return_value=grants), \
            patch.object(lattice_api, "active_reach_grants_on", side_effect=_on(grants)):
        return LightConeResolver(db).visible_of("u-1", targets, action)


@pytest.mark.parametrize("seed", range(4))
def test_visible_of_is_the_cone_at_the_targets(tmp_path, seed):
    db, nodes = _world(tmp_path, seed)
    rng = random.Random(100 + seed)
    for _ in range(6):
        grants = [_grant(n) for n in rng.sample(nodes, rng.randint(1, 3))]
        grants += [_grant(n, "deny") for n in rng.sample(nodes, rng.randint(0, 2))]
        for action in ACTIONS:
            cone = _cone(db, grants, action)
            for size in (1, 3, 12, len(nodes)):
                targets = set(rng.sample(nodes, size))
                assert _visible(db, grants, targets, action) == cone & targets


@pytest.mark.parametrize("seed", range(3))
def test_one_reach_answers_many_calls_alike(tmp_path, seed):
    """Verdicts kept from one call answer the next the same way."""
    db, nodes = _world(tmp_path, seed)
    rng = random.Random(200 + seed)
    allow = rng.sample(nodes, 2)
    want = set(allow) | lattice_api.list_cone_descendants(db, allow, "read")
    reach = Reach(db, allow, "read")
    for _ in range(10):
        targets = set(rng.sample(nodes, rng.randint(1, 8)))
        assert reach.of(targets) == want & targets


@pytest.mark.parametrize("seed", range(3))
def test_a_down_walk_too_wide_to_read_is_settled_from_above(tmp_path, seed):
    db, nodes = _world(tmp_path, seed)
    rng = random.Random(300 + seed)
    grants = [_grant(n) for n in rng.sample(nodes, 2)] + [_grant(rng.choice(nodes), "deny")]
    cone = _cone(db, grants, "read")
    real = db_store.cone_neighbours

    def no_down(d, nodes_, action, *, direction="out", deny=False):
        if direction == "out":
            raise EdgesTruncated("too wide")
        return real(d, nodes_, action, direction=direction, deny=deny)

    with patch.object(db_store, "cone_neighbours", side_effect=no_down):
        assert _visible(db, grants, set(nodes), "read") == cone & set(nodes)


def test_a_deny_above_and_an_allow_below(tmp_path):
    db = lattice_api.LatticeDatabase(str(tmp_path / "d.db"), origin="node-a")
    for n in ("top", "mid", "leaf", "side"):
        _art(db, n)
    lattice_api.add_artifact_to_collection(db, "top", "mid", origin=True)
    lattice_api.add_artifact_to_collection(db, "mid", "leaf", origin=True)
    lattice_api.add_artifact_to_collection(db, "top", "side", origin=True)
    every = {"top", "mid", "leaf", "side"}
    # A deny on a container takes its members, even under a nearer allow.
    grants = [_grant("top"), _grant("leaf"), _grant("mid", "deny")]
    assert _visible(db, grants, every, "read") == _cone(db, grants, "read") == {"top", "side"}
    # A deny on a member leaves its container.
    grants = [_grant("top"), _grant("leaf", "deny")]
    assert _visible(db, grants, every, "read") == _cone(db, grants, "read") == {"top", "mid",
                                                                                 "side"}


def test_a_large_collection_is_not_read_member_by_member(tmp_path):
    """One target under a grant on a wide collection: the walk reads the seed's level and the
    target's parents, never the level below the collection."""
    db = lattice_api.LatticeDatabase(str(tmp_path / "wide.db"), origin="node-a")
    _art(db, "big")
    for i in range(30):
        sub = "sub-%d" % i
        _art(db, sub)
        lattice_api.add_artifact_to_collection(db, "big", sub, origin=True)
        for j in range(4):
            _art(db, "%s-%d" % (sub, j))
            lattice_api.add_artifact_to_collection(db, sub, "%s-%d" % (sub, j), origin=True)
    read_down = []
    real = db_store.cone_neighbours

    def counted(d, nodes_, action, *, direction="out", deny=False):
        if direction == "out":
            read_down.extend(nodes_)
        return real(d, nodes_, action, direction=direction, deny=deny)

    with patch.object(db_store, "cone_neighbours", side_effect=counted):
        assert Visible(db, ["big"], [], "read").of({"sub-17-2", "stray"}) == {"sub-17-2"}
    assert read_down == ["big"]


def test_a_held_cone_answers_without_a_walk(tmp_path):
    db, nodes = _world(tmp_path, 7)
    grants = [_grant(nodes[0]), _grant(nodes[5])]
    with patch.object(db_store, "get_active_grants_for_grantee", return_value=grants), \
            patch.object(db_store, "active_reach_grants", return_value=grants):
        r = LightConeResolver(db)
        cone = r.resolve("u-1", "read")
        with patch.object(db_store, "cone_neighbours", side_effect=AssertionError("walked")):
            assert r.visible_of("u-1", set(nodes), "read") == cone & set(nodes)


def test_no_allow_and_an_unknown_action_see_nothing(tmp_path):
    db, nodes = _world(tmp_path, 1)
    assert _visible(db, [_grant(nodes[0], "deny")], set(nodes), "read") == set()
    assert _visible(db, [_grant(nodes[0])], set(nodes), "fly") == set()
