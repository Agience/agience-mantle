"""Two nodes that pack the same collection agree on every region and address (B-1076).

The bridge places each artifact in the anchor cell its vector routes to and addresses it by its
owner's key. Built in two orders, the nodes hold the same regions with the same addresses; a query
vector routes to the region its entry was placed in; and after one edit, an address-tree comparison
finds that one entry and no other.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle.mesh import mantle_bridge
from mantle.mesh.address_tree import changed_entries, of_manifest
from mantle.mesh.anchor_routing import route_query_regions
from mantle.search.anchors.anchorset import AnchorSet

OWNER = bytes(range(32))
PRIV = Ed25519PrivateKey.from_private_bytes(bytes(32))
DIM = 8
PRINCIPAL, COLLECTION = "principal-1", "collection-1"
ARTIFACTS = [{"id": "art-%03d" % i, "title": "topic %d" % (i % 23),
              "content": "entry %d of the shared collection" % i} for i in range(120)]


def describe(a):
    """The writer's vector for an artifact: a fixed function of its title, so an edit to the
    content keeps the entry in its cell."""
    d = hashlib.sha256(a["title"].encode()).digest()
    return np.frombuffer(d[:DIM], dtype=np.uint8).astype(np.float32) - 127.5


def anchors():
    rng = np.random.default_rng(7)
    s = AnchorSet("test-model", DIM)
    for k in range(5):
        s.add_text("anchor %d" % k, rng.standard_normal(DIM))
    return s


def build(node_id, artifacts, monkeypatch, secret):
    monkeypatch.setattr(mantle_bridge, "fetch_visible", lambda url, token: list(artifacts))
    node, _ = mantle_bridge.build_node_from_mantle(
        node_id, "http://mantle.invalid", "token", PRIV, anchorset=anchors(), describe=describe,
        principal=PRINCIPAL, collection=COLLECTION, address_key=OWNER, secret=secret)
    return node


def placed(node):
    """{region: {id: address}} for every shard the node holds."""
    return {m.region_id: {si["id"]: si["address"] for si in m.items} for m in node.manifests()}


SECRETS = [None, b"s" * 32]


@pytest.mark.parametrize("secret", SECRETS, ids=["plain", "blinded"])
def test_two_orders_agree_on_every_region_and_address(monkeypatch, secret):
    a = build("node-a", ARTIFACTS, monkeypatch, secret)
    b = build("node-b", list(reversed(ARTIFACTS)), monkeypatch, secret)
    pa, pb = placed(a), placed(b)
    assert pa == pb
    assert len(pa) > 1 and sum(len(v) for v in pa.values()) == len(ARTIFACTS)
    for region in pa:
        ma, mb = a.get_shard(region)[0], b.get_shard(region)[0]
        assert of_manifest(ma.items).root == of_manifest(mb.items).root


@pytest.mark.parametrize("secret", SECRETS, ids=["plain", "blinded"])
def test_a_query_vector_routes_to_the_region_its_entry_was_placed_in(monkeypatch, secret):
    region_of = {i: r for r, ids in placed(build("node-a", ARTIFACTS, monkeypatch, secret)).items()
                 for i in ids}
    for a in ARTIFACTS:
        got = route_query_regions(anchors(), describe(a), PRINCIPAL, COLLECTION, nprobe=1,
                                  secret=secret, legacy_read=False)
        assert got == [region_of[a["id"]]]


def test_an_address_tree_comparison_finds_the_one_changed_entry(monkeypatch):
    a = build("node-a", ARTIFACTS, monkeypatch, None)
    edited = [dict(x, content="entry 57, edited") if x["id"] == "art-057" else x for x in ARTIFACTS]
    b = build("node-b", edited, monkeypatch, None)
    found = []
    for region in sorted(set(placed(a)) | set(placed(b))):
        ma, mb = a.get_shard(region)[0], b.get_shard(region)[0]
        mine, theirs = (ma.items if ma else []), (mb.items if mb else [])
        found += changed_entries(mine, theirs, of_manifest(theirs).node)
    assert found == ["art-057"]
