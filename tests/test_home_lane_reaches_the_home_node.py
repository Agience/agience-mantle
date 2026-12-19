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


def test_a_shard_enrolled_with_two_origins_holds_both_lanes_and_a_revoke_ends_only_its_own(
        origin, other, home, ident) -> None:
    """B-9153: one shard, enrolled to two units' origins, takes each lane, and a revoke in one unit
    drops only what that unit's lane brought."""
    from mantle.db import lattice_api as la
    from mantle.search.mantle.oracle import LatticeMasterKeyStore, collection_key_id

    _private_collection(origin)
    other.artifacts.put_artifact({"id": "col-b", "content_type": COL, "state": "live", "created_by": "dave"})
    other.artifacts.put_artifact({"id": "b1", "content_type": "text/plain", "state": "live",
                                  "collection_id": "col-b", "origin_root": "col-b", "content": "dave's note"})
    _grant(other, "col-b", "dave")
    share = _grant(other, "col-b", "bob")
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    home_lane.register(other, "bob", "home-1", str(ident.to_public()))
    home_lane.register(home, "alice", "origin", upstream=True)
    home_lane.register(home, "bob", "other", upstream=True)
    for cid in ("col-a", "col-b"):
        home.artifacts.put_artifact({"id": "master-key:" + collection_key_id(cid),
                                     "content_type": LatticeMasterKeyStore.CONTENT_TYPE, "token": "wrapped"})

    def round_():
        for node, store in (("origin", origin), ("other", other)):
            os.environ["EMBER_NODE_ID"] = node
            home_lane.publish_lanes(store)
        os.environ["EMBER_NODE_ID"] = "home-1"
        try:
            return home_lane.pull_lanes(home, str(ident))
        finally:
            os.environ["EMBER_NODE_ID"] = "origin"

    out = round_()
    assert out["origin"]["lane"] == out["other"]["lane"] == "applied"
    assert home.artifacts.get_artifact("m1") and home.artifacts.get_artifact("b1"), "both lanes are held"
    out = round_()
    assert out["origin"]["dropped_collections"] == 0 and home.artifacts.get_artifact("b1"), \
        "alice's lane drops nothing bob's lane brought"
    share.state = GrantEntity.STATE_REVOKED
    la.update_grant(other, share)
    out = round_()
    assert out["other"]["dropped_collections"] == 1 and not home.artifacts.get_artifact("b1")
    assert home.artifacts.get_artifact("m1"), "a revoke in one unit leaves the other's lane"


def test_a_revoked_share_s_key_and_rows_leave_the_home_node(origin, home, ident) -> None:
    from mantle.db import lattice_api as la
    from mantle.search.mantle.oracle import LatticeMasterKeyStore, collection_key_id

    _private_collection(origin)
    origin.artifacts.put_artifact({"id": "col-s", "content_type": COL, "state": "live",
                                   "created_by": "carol"})
    origin.artifacts.put_artifact({"id": "s1", "content_type": "text/plain", "state": "live",
                                   "collection_id": "col-s", "origin_root": "col-s",
                                   "content": "carol's note, shared with alice"})
    _grant(origin, "col-s", "carol")
    share = _grant(origin, "col-s", "alice")
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    _round(origin, home, ident)
    assert home.artifacts.get_artifact("s1"), "the lane brings what is shared with the owner"
    key_row = "master-key:" + collection_key_id("col-s")
    home.artifacts.put_artifact({"id": key_row, "content_type": LatticeMasterKeyStore.CONTENT_TYPE,
                                 "token": "wrapped"})          # as enrolment writes it
    own_key = "master-key:" + collection_key_id("col-a")
    home.artifacts.put_artifact({"id": own_key, "content_type": LatticeMasterKeyStore.CONTENT_TYPE,
                                 "token": "wrapped"})

    assert _round(origin, home, ident).get("dropped_collections") == 0, "still shared: kept"
    share.state = GrantEntity.STATE_REVOKED
    la.update_grant(origin, share)
    out = _round(origin, home, ident)
    assert out["dropped_collections"] == 1
    for gone in ("s1", "col-s", key_row):
        assert home.artifacts.get_artifact(gone) is None, gone
    assert origin.artifacts.get_artifact("s1"), "nothing of the sharer's goes at the origin"
    assert home.artifacts.get_artifact(own_key) and _reads(home, "alice"), "what she reaches stays"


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


class _AtOrigin:
    """The origin's HTTP face for a test that runs both nodes in one process: each request runs
    as the origin, on its plane, and the home node's own settings come back after it."""

    def __init__(self, client, spool):
        self.client, self.spool = client, spool

    def request(self, *a, **kw):
        saved = {k: os.environ.get(k) for k in ("EMBER_NODE_ID", sync.MESH_SPOOL_DIR)}
        os.environ.update({"EMBER_NODE_ID": "origin"}, **({sync.MESH_SPOOL_DIR: self.spool} if self.spool else {}))
        try:
            return self.client.request(*a, **kw)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _origin_app(origin, monkeypatch, who="alice", **auth):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mantle.db import backend
    from mantle.routers.home_enrol_router import plane_router
    from mantle.services.dependencies import AuthContext, get_auth

    app = FastAPI()
    app.include_router(plane_router)
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=who, principal_type=auth.pop("principal_type", "user"), user_id=who, **auth)
    monkeypatch.setattr(backend, "store_handle", lambda: origin)
    return TestClient(app)


def test_a_home_node_on_its_owner_s_machine_takes_its_lane_over_https(origin, home, ident,
                                                                      monkeypatch) -> None:
    from mantle.scripts import login

    _private_collection(origin)
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    home_lane.publish_lanes(origin)
    spool = os.environ[sync.MESH_SPOOL_DIR]
    client = _AtOrigin(_origin_app(origin, monkeypatch), spool)
    made, real = [], home_lane.HttpPlane

    def plane(url, token):
        made.append(url)
        return real(url, token, client)
    monkeypatch.setattr(home_lane, "HttpPlane", plane)
    monkeypatch.setattr(login, "current_token", lambda url: "alice-sign-in")
    monkeypatch.delenv(sync.MESH_SPOOL_DIR)               # the home node holds no plane of its own

    home_lane.register(home, "alice", "origin", upstream=True, url="https://origin.test/")
    os.environ["EMBER_NODE_ID"] = "home-1"
    try:
        out = home_lane.pull_lanes(home, str(ident))["origin"]
    finally:
        os.environ["EMBER_NODE_ID"] = "origin"
    assert made == ["https://origin.test"], "the upstream's lane did not go over HTTPS"
    assert out["lane"] == "applied" and _reads(home, "alice")


def test_an_origin_with_no_bucket_or_spool_serves_a_home_node_from_its_own_data_directory(
        origin, home, ident, monkeypatch, tmp_path) -> None:
    """B-9200: peering needs no store two nodes share. The origin keeps its plane beside its store,
    and the home node takes its lane and puts its own back over HTTPS."""
    from mantle.mesh.carrier import SpoolPlane
    from mantle.scripts import login

    monkeypatch.delenv(sync.MESH_SPOOL_DIR)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(tmp_path / "origin-data" / ".data" / "mantle-lattice.db"))
    own = sync._mesh_s3(origin)
    assert isinstance(own, SpoolPlane) and str(tmp_path / "origin-data") in str(own.root)
    _private_collection(origin)
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    home_lane.publish_lanes(origin)
    client = _AtOrigin(_origin_app(origin, monkeypatch), None)
    real = home_lane.HttpPlane
    monkeypatch.setattr(home_lane, "HttpPlane", lambda url, token: real(url, token, client))
    monkeypatch.setattr(login, "current_token", lambda url: "alice-sign-in")
    home_lane.register(home, "alice", "origin", upstream=True, url="https://origin.test/")
    os.environ["EMBER_NODE_ID"] = "home-1"
    try:
        out = home_lane.pull_lanes(home, str(ident))["origin"]
    finally:
        os.environ["EMBER_NODE_ID"] = "origin"
    assert out["lane"] == "applied" and _reads(home, "alice")
    up = home_lane.lane_key("home-1", "origin")
    real("https://origin.test", "alice-sign-in", client).put(up, b"sealed")
    assert own.get(up) == b"sealed", "the home node's lane lands in the origin's own plane"


@pytest.mark.parametrize("who,key,put,auth,code", [
    ("bob", "mesh/lane/origin/home-1.age", False, {}, 403),          # not bob's home node
    ("alice", "mesh/lane/origin/home-2.age", False, {}, 403),        # not a node she enrolled
    ("alice", "mesh/lane/origin/home-1.age", True, {}, 403),         # only her node's lane goes up
    ("alice", "mesh/lane/origin/home-1.age", False, {"grant_key_id": "g1"}, 403),
    ("alice", "mesh/lane/home-1/origin.age", True, {}, 204),
])
def test_the_origin_serves_only_the_lanes_of_a_node_its_caller_enrolled(origin, ident, monkeypatch,
                                                                       who, key, put, auth, code):
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    client = _origin_app(origin, monkeypatch, who, **auth)
    resp = (client.put("/mesh/plane/" + key, content=b"sealed") if put
            else client.get("/mesh/plane/" + key))
    assert resp.status_code == code, resp.text
    if code == 204:
        assert sync._mesh_s3(origin).get(key) == b"sealed"


def test_a_home_node_asks_whether_its_lane_is_there_before_it_puts_it_again(origin, ident,
                                                                          monkeypatch) -> None:
    home_lane.register(origin, "alice", "home-1", str(ident.to_public()))
    up = home_lane.HttpPlane("http://testserver", "alice-sign-in",
                             _origin_app(origin, monkeypatch))
    key = home_lane.lane_key("home-1", "origin")
    assert not up.exists(key)
    up.put(key, b"sealed")
    assert up.exists(key) and up.get(key) == b"sealed"
