"""A home node syncs only the rows in its owner's collections.

Two real on-disk lattices share one spool plane: the origin and the owner's enrolled home node. The
origin holds the owner's collection, two members and a lineage edge between them, plus a row in
a collection the owner does not reach. A full mesh round on each side puts the owner's collection on
the home node with its edges, and leaves the other row on the origin. A plain peer on the same plane
does pull the other row, so it is on the leaves and the home node's scope is what keeps it out.
"""

from __future__ import annotations

import uuid

import pyrage
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (Encoding, NoEncryption, PrivateFormat,
                                                          PublicFormat)

from mantle.attenuation import ACTIONS
from mantle.db import access
from mantle.entities.grant import Grant as GrantEntity
from mantle.mesh import home_lane, sync

COL = "application/vnd.agience.collection+json"


@pytest.fixture(autouse=True)
def _test_keys(monkeypatch):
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
def _authority(tmp_path, monkeypatch):
    k = Ed25519PrivateKey.generate()
    path = tmp_path / "mesh-authority.key"
    path.write_text(k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex())
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", str(path))
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_PUB",
                       k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex())


@pytest.fixture()
def mesh(tmp_path, monkeypatch):
    from mantle.db import lattice_api as la

    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "content.key").write_bytes(Fernet.generate_key())    # a test key, shared by the nodes
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))
    monkeypatch.delenv(home_lane.IDENTITY_ENV, raising=False)

    def node(name):
        s = la.open_database(str(tmp_path / ("%s.db" % name)), origin=name)
        s.keys_dir = keys
        return s

    return node


def _as_node(monkeypatch, name, identity_path=None):
    monkeypatch.setenv("EMBER_NODE_ID", name)
    if identity_path:
        monkeypatch.setenv(home_lane.IDENTITY_ENV, str(identity_path))
    else:
        monkeypatch.delenv(home_lane.IDENTITY_ENV, raising=False)


def _grant(store, resource_id, grantee):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by=grantee, effect="allow",
        state=GrantEntity.STATE_ACTIVE, **{f"can_{a}": (a == "read") for a in ACTIONS},
    )
    la.create_grant(store, g)


def _seed(origin):
    """The owner's collection with two members and a lineage edge between them, and a row the owner
    does not reach. Membership edges follow from `collection_id`; the lineage edge does not."""
    from mantle.db import lattice_api as la
    from mantle.entities.artifact import Artifact

    origin.artifacts.put_artifact({"id": "col-a", "content_type": COL, "state": "live",
                                   "created_by": "alice"})
    origin.artifacts.put_artifact({"id": "m1", "content_type": "text/plain", "state": "live",
                                   "collection_id": "col-a", "origin_root": "col-a",
                                   "content": "the owner's note"})
    origin.artifacts.put_artifact({"id": "m2", "content_type": "text/plain", "state": "live",
                                   "collection_id": "col-a", "origin_root": "col-a",
                                   "content": "the owner's next note"})
    origin.graph.add_edge("m1", "m2", "lineage", {"order_key": "a"})
    _grant(origin, "col-a", "alice")

    other = str(uuid.uuid4())
    la.create_artifact(origin, Artifact(id=other, root_id=other, collection_id=other,
                                        content="someone else's row", context={"title": "other"}))
    return other


def _edge(store, src, dst, label):
    return [e for e in store.graph.edges_of_many([src], direction="out")[src]
            if e["dst"] == dst and e["label"] == label]


def test_a_home_node_syncs_only_its_owners_collections(mesh, tmp_path, monkeypatch) -> None:
    origin, home, peer = mesh("origin"), mesh("home-1"), mesh("peer-2")
    other = _seed(origin)
    ident = pyrage.x25519.Identity.generate()
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    identity_path = tmp_path / "lane.identity"
    home_lane.write_identity(str(identity_path), str(ident))

    # Each node publishes its tree, then the origin publishes again with the lane, then each pulls.
    for name, store, ident_path in (("home-1", home, identity_path), ("peer-2", peer, None),
                                    ("origin", origin, None), ("home-1", home, identity_path),
                                    ("peer-2", peer, None)):
        _as_node(monkeypatch, name, ident_path)
        sync.reconcile_via_s3(store)

    _as_node(monkeypatch, "home-1", identity_path)
    assert home_lane.is_home_node()
    doc = home.artifacts.get_artifact("m1")
    assert doc is not None and access.can_read(home, doc, "alice")
    assert _edge(home, "col-a", "m1", "contains")
    lineage = _edge(home, "m1", "m2", "lineage")
    assert lineage and lineage[0]["order_key"] == "a", "the lineage edge did not reach the home node"
    assert home.artifacts.get_artifact(other) is None, "the home node pulled a row outside its scope"

    assert peer.artifacts.get_artifact(other) is not None, "the other row is not on the leaves"
    assert peer.artifacts.get_artifact("m1") is None, "the leaves carry the owner's private row"


def test_a_lane_carries_only_the_edges_among_its_rows(mesh) -> None:
    origin = mesh("origin")
    _seed(origin)
    origin.artifacts.put_artifact({"id": "loose", "content_type": "text/plain", "state": "live"})
    origin.graph.add_edge("m1", "loose", "lineage", {})

    rows = home_lane.lane_rows(origin, "alice")
    edges = sorted((e["f"], e["t"], e["label"]) for e in rows if "f" in e)
    assert edges == [("col-a", "m1", "contains"), ("col-a", "m2", "contains"),
                     ("m1", "m2", "lineage")]
    lineage = next(e for e in rows if e.get("label") == "lineage")
    assert lineage["props"].get("order_key") == "a"


def test_a_node_without_a_lane_identity_is_not_a_home_node(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(home_lane.IDENTITY_ENV, raising=False)
    assert not home_lane.is_home_node()
    monkeypatch.setenv(home_lane.IDENTITY_ENV, "  ")
    assert not home_lane.is_home_node()
    monkeypatch.setenv(home_lane.IDENTITY_ENV, str(tmp_path / "lane.identity"))
    assert home_lane.is_home_node()
