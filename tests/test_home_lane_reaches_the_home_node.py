"""An owner's private collections reach their own home node, sealed to it, and to no other peer.

Three real on-disk lattices over a spool plane: the origin, the owner's enrolled home node and a
third peer. A row in the owner's gated collection is withheld from the leaves, published in the
owner's lane sealed to the home node's recipient, and readable on the home node after one round.
The third peer's identity does not open the lane. A grant revoked on the origin stops the home
node serving the collection to that grantee after the next round.
"""

from __future__ import annotations

import os
import uuid

import pyrage
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (Encoding, NoEncryption, PrivateFormat,
                                                          PublicFormat)

from mantle.attenuation import ACTIONS
from mantle.db import access
from mantle.entities.grant import Grant as GrantEntity
from mantle.mesh import home_lane, sync

COL = "application/vnd.agience.collection+json"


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
def key(tmp_path, monkeypatch):
    k = Ed25519PrivateKey.generate()
    path = tmp_path / "mesh-authority.key"
    path.write_text(k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex())
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", str(path))
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_PUB",
                       k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex())
    return k


@pytest.fixture(autouse=True)
def plane(tmp_path, monkeypatch):
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))
    monkeypatch.delenv(home_lane.IDENTITY_ENV, raising=False)
    return sync._mesh_s3(None)


def _db(tmp_path, name):
    from mantle.db import lattice_api as la

    return la.open_database(str(tmp_path / f"{name}.db"), origin=f"test-{name}")


@pytest.fixture(autouse=True)
def _origin_node(monkeypatch):
    monkeypatch.setenv("EMBER_NODE_ID", "origin")


@pytest.fixture()
def origin(tmp_path):
    return _db(tmp_path, "origin")


@pytest.fixture()
def home(tmp_path):
    return _db(tmp_path, "home")


@pytest.fixture()
def other(tmp_path):
    return _db(tmp_path, "other")


@pytest.fixture()
def ident():
    return pyrage.x25519.Identity.generate()


def _grant(store, resource_id, grantee):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by="alice", effect="allow",
        state=GrantEntity.STATE_ACTIVE, **{f"can_{a}": (a == "read") for a in ACTIONS},
    )
    la.create_grant(store, g)
    return g


def _private_collection(origin):
    origin.artifacts.put_artifact({"id": "col-a", "content_type": COL, "state": "live",
                                   "created_by": "alice"})
    origin.artifacts.put_artifact({"id": "m1", "content_type": "text/plain", "state": "live",
                                   "collection_id": "col-a", "origin_root": "col-a",
                                   "content": "the owner's private note"})
    return _grant(origin, "col-a", "alice")


def _pull_as_home(store, ident):
    """Pull as `home-1`, whose upstream is `origin`."""
    home_lane.register(store, "alice", "origin", upstream=True)
    os.environ["EMBER_NODE_ID"] = "home-1"
    try:
        return home_lane.pull_lanes(store, str(ident))["origin"]
    finally:
        os.environ["EMBER_NODE_ID"] = "origin"


def _round(origin, home, ident):
    home_lane.publish_lanes(origin)
    return _pull_as_home(home, ident)


def _reads(store, who):
    doc = store.artifacts.get_artifact("m1")
    return bool(doc) and access.can_read(store, doc, who)


def test_a_gated_row_is_readable_on_the_home_node_after_one_round(origin, home, ident) -> None:
    _private_collection(origin)
    withheld, exhaustive = sync._private_set(origin)
    assert exhaustive and {"col-a", "m1"} <= withheld, "the leaves would carry the private row"

    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    out = _round(origin, home, ident)
    assert out["lane"] == "applied" and out.get("verified_authority") == 1
    assert _reads(home, "alice")
    assert not _reads(home, "bob"), "the home node serves the private row to someone else"


def test_no_other_peer_opens_the_lane(origin, home, other, ident, plane) -> None:
    _private_collection(origin)
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    home_lane.publish_lanes(origin)

    raw = plane.get(home_lane.lane_key("origin", "home-1"))
    assert raw and b"private note" not in raw
    stranger = pyrage.x25519.Identity.generate()
    with pytest.raises(home_lane.LaneRefused):
        _pull_as_home(other, stranger)
    assert other.artifacts.get_artifact("m1") is None


def test_a_revoked_grant_stops_the_home_node_serving_it(origin, home, ident) -> None:
    from mantle.db import lattice_api as la

    _private_collection(origin)
    bob = _grant(origin, "col-a", "bob")
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    _round(origin, home, ident)
    assert _reads(home, "bob")

    bob.state = GrantEntity.STATE_REVOKED
    la.update_grant(origin, bob)
    _round(origin, home, ident)
    assert not _reads(home, "bob"), "a revoked grant still opens the row on the home node"
    assert _reads(home, "alice")


def test_an_unchanged_lane_is_not_put_again(origin, ident) -> None:
    _private_collection(origin)
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    assert home_lane.publish_lanes(origin)["put"] == 1
    assert home_lane.publish_lanes(origin)["put"] == 0
    origin.artifacts.put_artifact({"id": "m2", "content_type": "text/plain", "state": "live",
                                   "collection_id": "col-a", "origin_root": "col-a"})
    assert home_lane.publish_lanes(origin)["put"] == 1


def test_the_round_pulls_with_the_configured_identity(origin, home, ident, tmp_path,
                                                      monkeypatch) -> None:
    _private_collection(origin)
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    path = tmp_path / "lane.identity"
    home_lane.write_identity(str(path), str(ident))
    assert home_lane.round_(origin)["publish"]["put"] == 1
    monkeypatch.setenv(home_lane.IDENTITY_ENV, str(path))
    monkeypatch.setenv("EMBER_NODE_ID", "home-1")
    home_lane.register(home, "alice", "origin", upstream=True)
    assert home_lane.round_(home)["pull"]["origin"]["lane"] == "applied"
    assert _reads(home, "alice")


def test_the_registration_never_replicates(origin, ident) -> None:
    doc = home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    assert home_lane.HOME_NODE_CT in sync._OP_EXCLUDE
    assert not sync._is_replicated(doc["content_type"])
    assert all(r.get("content_type") != home_lane.HOME_NODE_CT
               for r in home_lane.lane_rows(origin, "alice"))


@pytest.mark.parametrize("node", ["", "a/b", "..", ".hidden"])
def test_a_node_id_is_a_plain_name(origin, ident, node) -> None:
    with pytest.raises(home_lane.LaneRefused):
        home_lane.register(origin, "alice", node, str(ident.to_public()))


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_the_identity_file_is_private(tmp_path, ident) -> None:
    path = tmp_path / "lane.identity"
    home_lane.write_identity(str(path), str(ident))
    assert (path.stat().st_mode & 0o777) == 0o600
    assert home_lane.read_identity(str(path)) == str(ident)
    path.chmod(0o644)
    with pytest.raises(home_lane.LaneRefused):
        home_lane.read_identity(str(path))


def test_enrol_home_keeps_its_identity_and_reuses_it(tmp_path) -> None:
    from mantle.system.enrol_home import lane_identity

    path = tmp_path / "lane.identity"
    first = lane_identity(str(path))
    assert path.is_file() and lane_identity(str(path)) == first
    assert lane_identity("") != first
