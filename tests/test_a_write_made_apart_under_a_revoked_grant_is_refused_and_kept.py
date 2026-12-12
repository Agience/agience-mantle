"""A write a shard made while apart from the origin is checked, when it arrives, against the grants
as they stand on the origin. The origin signs every grant and so holds every revoke.

The person holds create and update on a collection, and their own shard writes into it. The origin
applies that write. The origin then revokes the grant, and the shard, still apart, edits the row and
makes another. When those rows arrive, the origin applies neither. It records each one with its
writer and the action it lacked, and the rows stay on the shard that wrote them. A node that does
not sign grants applies what arrives, because what the origin passes on it has already checked.
"""
from __future__ import annotations

import uuid

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (Encoding, NoEncryption, PrivateFormat,
                                                          PublicFormat)

from mantle.attenuation import ACTIONS
from mantle.entities.grant import Grant as GrantEntity
from mantle.mesh import sync

COL = "application/vnd.agience.collection+json"
SHARD = "local-1"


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


@pytest.fixture()
def signing(tmp_path, monkeypatch):
    """Make this process the node that signs grants (the origin), or not."""
    k = Ed25519PrivateKey.generate()
    path = tmp_path / "mesh-authority.key"
    path.write_text(k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex())
    monkeypatch.setenv("MANTLE_MESH_AUTHORITY_PUB",
                       k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex())

    def set_signing(on: bool) -> None:
        if on:
            monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", str(path))
        else:
            monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)

    set_signing(True)
    return set_signing


@pytest.fixture()
def node(tmp_path):
    from mantle.db import lattice_api as la

    def make(name):
        return la.open_database(str(tmp_path / ("%s.db" % name)), origin=name)

    return make


def _grant(store, resource_id, grantee):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by="owner", effect="allow", state=GrantEntity.STATE_ACTIVE,
        **{f"can_{a}": a in ("read", "create", "update") for a in ACTIONS},
    )
    la.create_grant(store, g)
    return g


def _revoke(store, grant):
    from mantle.db import lattice_api as la

    grant.state = GrantEntity.STATE_REVOKED
    la.update_grant(store, grant)


def _row(rid, seq, content, writer="alice", **extra):
    return {"id": rid, "content_type": "text/plain", "state": "live", "collection_id": "col-a",
            "origin_root": "col-a", "content": content, "created_by": writer,
            "modified_by": writer, "_origin": SHARD, "_seq": seq, **extra}


def _origin_with_grant(node):
    origin = node("origin")
    origin.artifacts.put_artifact({"id": "col-a", "content_type": COL, "state": "live",
                                   "created_by": "owner"})
    return origin, _grant(origin, "col-a", "alice")


def _content(store, rid):
    doc = store.artifacts.get_artifact(rid)
    return None if doc is None else doc.get("content")


def test_a_write_by_someone_who_holds_the_grant_is_applied(node, signing):
    origin, _ = _origin_with_grant(node)
    sync._apply_artifacts(origin, [_row("n1", 1, "made on the shard")])
    assert _content(origin, "n1") == "made on the shard"
    assert sync.refused_writes_report(origin)["refused"] == 0


def test_after_a_revoke_the_shard_s_edit_and_new_row_are_refused_and_recorded(node, signing):
    origin, grant = _origin_with_grant(node)
    sync._apply_artifacts(origin, [_row("n1", 1, "made on the shard")])
    _revoke(origin, grant)

    stats = {}
    handled = sync._apply_artifacts(origin, [_row("n1", 2, "edited while apart"),
                                             _row("n2", 3, "made while apart")], stats=stats)
    assert handled == 2, "a refused row is handled, so the cursor moves past it"
    assert _content(origin, "n1") == "made on the shard"
    assert origin.artifacts.get_artifact("n2") is None
    assert stats["refused_unauthorised_writes"] == 2
    rows = sync.refused_writes_report(origin)["rows"]
    assert rows["n1"] == [SHARD, 2, "alice", "update"]
    assert rows["n2"] == [SHARD, 3, "alice", "create"]


def test_a_node_that_does_not_sign_grants_applies_what_arrives(node, signing):
    signing(False)
    peer = node("peer-2")
    peer.artifacts.put_artifact({"id": "col-a", "content_type": COL, "state": "live",
                                 "created_by": "owner"})
    sync._apply_artifacts(peer, [_row("n2", 3, "made while apart")])
    assert _content(peer, "n2") == "made while apart"
    assert sync.refused_writes_report(peer)["refused"] == 0


def test_rows_with_no_writer_and_rows_this_node_wrote_pass_unchecked(node, signing):
    origin, grant = _origin_with_grant(node)
    _revoke(origin, grant)
    anonymous = _row("n3", 4, "no writer named")
    del anonymous["created_by"], anonymous["modified_by"]
    own = _row("n4", 1, "written here", _origin="origin")
    sync._apply_artifacts(origin, [anonymous, own])
    assert _content(origin, "n3") == "no writer named"
    assert _content(origin, "n4") == "written here"
    assert sync.refused_writes_report(origin)["refused"] == 0
