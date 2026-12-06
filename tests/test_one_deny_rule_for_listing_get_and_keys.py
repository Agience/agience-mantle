"""One access rule answers listing, search and a collection key check alike: the diamond resolver's.

An allow reaches down every `contains` edge whose propagate mask carries the action, a creation
edge or a link. A link conducts only when its writer held Share on the item (BUG-074), so a link
widens nothing its writer could not share. A live deny for an action reaches down every creation
edge whatever it conducts, and down every contains edge that carries the action, and beats every
allow however that allow reaches. The key check is `visible_of` over the collection, so it opens
exactly what listing shows.
"""
from __future__ import annotations

import itertools
import random
import uuid

import pytest

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.search.mantle.lightcone import LightConeResolver
from mantle.search.mantle.oracle import LightConeGrantVerifier

READER = "reader-1"


def _grant(db, resource, actions=("read",), effect="allow", who=READER):
    la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=resource, grantee_type="user",
                              grantee_id=who, granted_by="owner", effect=effect,
                              state=Grant.STATE_ACTIVE,
                              **{f"can_{a}": a in actions for a in ACTIONS}))


def _edge(db, src, dst, *, origin=True, propagate=None):
    assert la.add_artifact_to_collection(db, src, dst, origin=origin, propagate=propagate)


@pytest.fixture
def db(tmp_path):
    return la.LatticeDatabase(str(tmp_path / "rule.db"), origin="rule")


def _lists(db, node, action="read"):
    return node in LightConeResolver(db).visible_of(READER, [node], action)


def _opens(db, node, action="read"):
    return LightConeGrantVerifier(db, ttl_s=0).authorized(
        requester_id=READER, requester_type="user", principal_id="owner",
        collection_id=node, action=action)


def test_a_share_made_link_lists_and_opens_like_get(db):
    """An item homed in A and linked into B by someone who could share it: B's reader sees it
    listed and opens its key, as GET's walk already lets them."""
    _edge(db, "A", "item")
    _edge(db, "B", "item", origin=False, propagate=None)
    _grant(db, "B")
    assert _lists(db, "item") and _opens(db, "item")
    assert not _lists(db, "A") and not _opens(db, "A")


def test_a_blocked_link_lists_and_opens_nothing(db):
    _edge(db, "A", "item")
    _edge(db, "B", "item", origin=False, propagate=[])
    _grant(db, "B")
    assert not _lists(db, "item") and not _opens(db, "item")


@pytest.mark.parametrize("mask", [[], ["create"], "r"])
def test_a_deny_on_a_creation_ancestor_across_a_blocked_edge_refuses_the_key(db, mask):
    """W creates C over an edge that does not carry read. A deny on W still holds against C,
    whatever the edge conducts, and beats the allow on C itself."""
    _edge(db, "W", "C", propagate=mask)
    _grant(db, "C")
    _grant(db, "W", effect="deny")
    assert not _lists(db, "C") and not _opens(db, "C")


def test_a_deny_through_a_conducting_link_beats_an_allow_on_the_creation_parent(db):
    """Allowed through its creation parent, denied through a second container it is linked into:
    refused for listing and for the key alike."""
    _edge(db, "P", "item")
    _edge(db, "Q", "item", origin=False, propagate=None)
    _grant(db, "P")
    _grant(db, "Q", effect="deny")
    assert not _lists(db, "item") and not _opens(db, "item")
    assert _lists(db, "P") and _opens(db, "P")


def test_a_deny_does_not_cross_a_link_that_does_not_carry_its_action(db):
    _edge(db, "P", "item")
    _edge(db, "Q", "item", origin=False, propagate=["update"])
    _grant(db, "P")
    _grant(db, "Q", effect="deny")
    assert _lists(db, "item") and _opens(db, "item")


MASKS = (None, [], ["read"], ["update"], ["read", "update"])


@pytest.mark.parametrize("seed", range(20))
def test_with_no_deny_the_cone_equals_the_walk(tmp_path, seed):
    """Over a swept set of shapes (creation trees with masks, links with masks) and allow grants
    only, a node is in the reader's cone exactly when GET's walk up from it meets a grant."""
    rnd = random.Random(seed)
    db = la.LatticeDatabase(str(tmp_path / ("sweep%d.db" % seed)), origin="sweep")
    nodes = ["n%d" % i for i in range(9)]
    for i, n in enumerate(nodes[1:], start=1):
        _edge(db, nodes[rnd.randrange(i)], n, propagate=rnd.choice(MASKS))
    for _ in range(3):
        src, dst = rnd.sample(nodes, 2)
        if nodes.index(src) < nodes.index(dst):
            _edge(db, src, dst, origin=False, propagate=rnd.choice(MASKS))
    granted = {}
    for n in rnd.sample(nodes, 3):
        granted[n] = rnd.choice([("read",), ("update",), ("read", "update")])
        _grant(db, n, granted[n])
    for node, action in itertools.product(nodes, ("read", "update")):
        held = {r for r, acts in granted.items() if action in acts}
        walk = bool(set(la.light_cone(db, node, action, root_id=node)) & held)
        assert _lists(db, node, action) == walk, (seed, node, action)
        assert _opens(db, node, action) == walk, (seed, node, action)


@pytest.mark.parametrize("seed", range(20))
def test_with_denies_the_cone_never_opens_what_the_walk_refuses(tmp_path, seed):
    rnd = random.Random(1000 + seed)
    db = la.LatticeDatabase(str(tmp_path / ("deny%d.db" % seed)), origin="sweep")
    nodes = ["n%d" % i for i in range(9)]
    parent = {}
    for i, n in enumerate(nodes[1:], start=1):
        parent[n] = nodes[rnd.randrange(i)]
        _edge(db, parent[n], n, propagate=rnd.choice(MASKS))

    def creation_chain(n):
        while n:
            yield n
            n = parent.get(n)

    allowed = set(rnd.sample(nodes, 3))
    denied = set(rnd.sample(nodes, 2))
    for n in allowed:
        _grant(db, n)
    for n in denied:
        _grant(db, n, effect="deny")
    for node in nodes:
        if _lists(db, node):
            assert set(la.light_cone(db, node, "read", root_id=node)) & allowed, (seed, node)
            assert not set(creation_chain(node)) & denied, (seed, node)
