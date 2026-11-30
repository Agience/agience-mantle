"""A grant crosses the mesh signed by the origin and is verified before a peer applies it.

The origin signs each grant row it publishes with the mesh authority key; a peer applies an
inbound grant only when the signature verifies against the authority public key
(`mesh/authority.py`). These tests run two real on-disk lattices, an origin and a peer: a grant
written on the origin reaches the peer, a revoke on the origin removes the access on the peer in
the next round, and a grant that is unsigned, tampered with or signed by another key is refused.
"""

from __future__ import annotations

import json
import uuid

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from mantle.attenuation import ACTIONS
from mantle.entities.grant import Grant as GrantEntity
from mantle.mesh import authority, sync
from mantle.search.mantle.lightcone import LightConeResolver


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


def _raw_pub(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


@pytest.fixture()
def key(tmp_path, monkeypatch):
    """The mesh authority key pair: the private key on the origin, the public key on the peer."""
    from cryptography.hazmat.primitives.serialization import NoEncryption, PrivateFormat

    k = Ed25519PrivateKey.generate()
    path = tmp_path / "mesh-authority.key"
    path.write_text(k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex())
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", str(path))
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_PUB", _raw_pub(k))
    return k


@pytest.fixture()
def origin(tmp_path):
    from mantle.db import lattice_api as la

    return la.open_database(str(tmp_path / "origin.db"), origin="test-origin")


@pytest.fixture()
def peer(tmp_path):
    from mantle.db import lattice_api as la

    return la.open_database(str(tmp_path / "peer.db"), origin="test-peer")


def _grant(store, resource_id, grantee="alice"):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by="owner", effect="allow",
        state=GrantEntity.STATE_ACTIVE, **{f"can_{a}": (a == "read") for a in ACTIONS},
    )
    la.create_grant(store, g)
    return g


def _wire(origin, grant_id, key):
    """The grant row as the origin publishes it and the peer reads it off the plane."""
    doc = origin.artifacts.get_artifact(grant_id)
    return json.loads(json.dumps(sync._published(doc, key), separators=(",", ":")))


def _reach(store, who="alice"):
    return LightConeResolver(store).resolve_uncached(who, "read")


def test_a_grant_written_on_the_origin_is_applied_on_the_peer(origin, peer, key) -> None:
    g = _grant(origin, "ws")
    stats: dict = {}
    assert sync._apply_artifacts(peer, [_wire(origin, g.id, authority.signing_key())], stats=stats)
    assert stats.get("verified_authority") == 1
    assert not stats.get("refused_unverified_authority")
    assert "ws" in _reach(peer)


def test_a_revoke_on_the_origin_removes_the_access_on_the_peer(origin, peer, key) -> None:
    from mantle.db import lattice_api as la

    g = _grant(origin, "ws")
    sync._apply_artifacts(peer, [_wire(origin, g.id, authority.signing_key())])
    assert "ws" in _reach(peer)

    g.state = GrantEntity.STATE_REVOKED
    la.update_grant(origin, g)
    stats: dict = {}
    sync._apply_artifacts(peer, [_wire(origin, g.id, authority.signing_key())], stats=stats)
    assert stats.get("verified_authority") == 1
    assert "ws" not in _reach(peer), "a revoked grant still opens the resource on the peer"


def test_an_unsigned_grant_is_refused(origin, peer, key) -> None:
    g = _grant(origin, "ws")
    stats: dict = {}
    assert sync._apply_artifacts(peer, [_wire(origin, g.id, None)], stats=stats) == 1
    assert stats.get("refused_unverified_authority") == 1
    assert "ws" not in _reach(peer)


def test_a_grant_changed_after_signing_is_refused(origin, peer, key) -> None:
    g = _grant(origin, "ws")
    row = _wire(origin, g.id, authority.signing_key())
    row["grantee_id"] = "mallory"
    stats: dict = {}
    sync._apply_artifacts(peer, [row], stats=stats)
    assert stats.get("refused_unverified_authority") == 1
    assert "ws" not in _reach(peer, "mallory")


def test_a_grant_signed_by_another_key_is_refused(origin, peer, key) -> None:
    g = _grant(origin, "ws")
    stats: dict = {}
    sync._apply_artifacts(peer, [_wire(origin, g.id, Ed25519PrivateKey.generate())], stats=stats)
    assert stats.get("refused_unverified_authority") == 1
    assert "ws" not in _reach(peer)


def test_a_peer_with_no_authority_key_refuses_every_grant(origin, peer, key, monkeypatch) -> None:
    g = _grant(origin, "ws")
    row = _wire(origin, g.id, authority.signing_key())
    monkeypatch.delenv("MANTLE_MESH_AUTHORITY_PUB")
    stats: dict = {}
    sync._apply_artifacts(peer, [row], stats=stats)
    assert stats.get("refused_unverified_authority") == 1
    assert "ws" not in _reach(peer)


def test_an_ordinary_row_is_published_unchanged(key) -> None:
    doc = {"id": "a1", "content_type": "application/vnd.agience.artifact+json", "_rev": 3}
    assert sync._published(doc, authority.signing_key()) == doc


def test_the_merkle_leaf_object_carries_published_rows() -> None:
    """The leaf object is the one place rows leave the node, so it is where grants are signed."""
    import inspect

    src = inspect.getsource(sync.publish_merkle_incremental)
    assert "_published(d, akey)" in src and "akey = signing_key()" in src
