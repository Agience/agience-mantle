"""A home node's own writes in its owner's collections reach the origin, by a lane sealed to it.

Two real on-disk lattices share one spool plane: the origin, and the owner's enrolled home node,
each with its own lane identity. The home node writes a row into the owner's private collection
while the plane cannot be written; once it can, one round on each side puts the row on the origin.
The origin applies the home node's lane as the owner's writes: a row where the owner may not
create, and a grant the home node wrote, are refused, so the origin's grants stay as they were.
"""
from __future__ import annotations

import os
import uuid

import pyrage
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (Encoding, NoEncryption, PrivateFormat,
                                                          PublicFormat)

from mantle.attenuation import ACTIONS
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
def pair(tmp_path, monkeypatch):
    """The origin and alice's home node, enrolled both ways: `(origin, home, act_as)`, where
    `act_as(name)` makes that node the current one (its mesh id and its lane identity). Only the
    origin holds the mesh authority key."""
    from mantle.db import lattice_api as la

    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "content.key").write_bytes(Fernet.generate_key())
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))

    stores, paths = {}, {}
    for name in ("origin", "home-1"):
        s = la.open_database(str(tmp_path / ("%s.db" % name)), origin=name)
        s.keys_dir = keys
        ident = pyrage.x25519.Identity.generate()
        paths[name] = tmp_path / ("%s.identity" % name)
        home_lane.write_identity(str(paths[name]), str(ident))
        stores[name] = (s, str(ident.to_public()))
    origin, home = stores["origin"][0], stores["home-1"][0]
    home_lane.register(origin, "alice", "home-1", stores["home-1"][1])
    home_lane.register(home, "alice", "origin", stores["origin"][1], upstream=True)

    authority = os.environ["MANTLE_MESH_AUTHORITY_KEY"]

    def act_as(name):
        if name == "origin":
            monkeypatch.setenv("MANTLE_MESH_AUTHORITY_KEY", authority)
        else:
            monkeypatch.delenv("MANTLE_MESH_AUTHORITY_KEY", raising=False)
        monkeypatch.setenv("EMBER_NODE_ID", name)
        monkeypatch.setenv(home_lane.IDENTITY_ENV, str(paths[name]))

    return origin, home, act_as


def _grant(store, resource_id, grantee, actions):
    from mantle.db import lattice_api as la

    g = GrantEntity(
        id=str(uuid.uuid4()), resource_id=resource_id, grantee_type="user",
        grantee_id=grantee, granted_by="alice", effect="allow",
        state=GrantEntity.STATE_ACTIVE, **{f"can_{a}": (a in actions) for a in ACTIONS},
    )
    la.create_grant(store, g)
    return g


def _seed(origin, actions=("read", "create", "update")):
    origin.artifacts.put_artifact({"id": "col-a", "content_type": COL, "state": "live",
                                   "created_by": "alice"})
    origin.artifacts.put_artifact({"id": "m1", "content_type": "text/plain", "state": "live",
                                   "collection_id": "col-a", "origin_root": "col-a",
                                   "created_by": "alice", "content": "the owner's note"})
    _grant(origin, "col-a", "alice", actions)


def _rounds(act_as, *nodes):
    for name, store in nodes:
        act_as(name)
        sync.reconcile_via_s3(store)


def _home_write(home, row_id="m3", **extra):
    home.artifacts.put_artifact({"id": row_id, "content_type": "text/plain", "state": "live",
                                 "collection_id": "col-a", "origin_root": "col-a",
                                 "created_by": "alice", "content": "written on the home node",
                                 **extra})


def _grants(store):
    from mantle.db import access

    la, db = access._api(), access._DB(store)
    return sorted((g["id"], g.get("state"), g.get("_seq")) for g in
                  la._grant_docs_by(db, "resource_id", "col-a"))


def test_a_write_made_while_the_plane_is_down_reaches_the_origin(pair, tmp_path,
                                                                 monkeypatch) -> None:
    origin, home, act_as = pair
    _seed(origin)
    _rounds(act_as, ("origin", origin), ("home-1", home))
    assert home.artifacts.get_artifact("m1") is not None, "the origin's lane did not arrive"
    before = _grants(origin)

    blocked = tmp_path / "not-a-directory"
    blocked.write_text("the plane is down")
    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(blocked / "plane"))
    _home_write(home)
    act_as("home-1")
    with pytest.raises(Exception):
        sync.reconcile_via_s3(home)
    assert origin.artifacts.get_artifact("m3") is None

    monkeypatch.setenv(sync.MESH_SPOOL_DIR, str(tmp_path / "plane"))
    _rounds(act_as, ("home-1", home), ("origin", origin))
    got = origin.artifacts.get_artifact("m3")
    assert got is not None and got.get("_origin") == "home-1", "the home node's write is not here"
    assert got.get("content") == "written on the home node"
    assert _grants(origin) == before, "the origin's grants changed"


def test_a_row_where_the_owner_may_not_create_is_refused(pair) -> None:
    origin, home, act_as = pair
    _seed(origin, actions=("read",))
    _rounds(act_as, ("origin", origin), ("home-1", home))
    _home_write(home)
    act_as("home-1")
    sync.reconcile_via_s3(home)
    act_as("origin")
    out = home_lane.pull_lanes(origin)["home-1"]
    assert out["refused"] >= 1
    assert origin.artifacts.get_artifact("m3") is None


def test_a_grant_written_on_the_home_node_is_refused(pair) -> None:
    origin, home, act_as = pair
    _seed(origin)
    _rounds(act_as, ("origin", origin), ("home-1", home))
    before = _grants(origin)
    act_as("home-1")
    _grant(home, "col-a", "bob", ("read",))
    _rounds(act_as, ("home-1", home), ("origin", origin))
    assert _grants(origin) == before, "a grant the home node wrote took effect on the origin"


def test_a_row_another_person_created_is_refused(pair) -> None:
    origin, home, act_as = pair
    _seed(origin)
    _rounds(act_as, ("origin", origin), ("home-1", home))
    _home_write(home, "m4", **{"created_by": "mallory"})
    _rounds(act_as, ("home-1", home), ("origin", origin))
    assert origin.artifacts.get_artifact("m4") is None
