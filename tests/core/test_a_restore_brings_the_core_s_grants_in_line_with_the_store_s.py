"""A restore brings the core's grants in line with the current store's (`core.grants.resync`).

A node's two stores are backed up in separate calls (`services.backup`), so a grant made or revoked
between the two copies is in one of them only. A restore with the core's copy decides every grant
again from the restored current store, in either order of the copies: both restored stores then
agree on who holds what. The core's own grants on nodes only it holds are kept.
"""
from __future__ import annotations

import os

import pytest
from cryptography.fernet import Fernet

from mantle.core import router as core_router
from mantle.core.seal import make_secret, read_secret
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.db import lattice_api as la
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.services import backup
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from ..test_there_is_no_promotion_state import USER, real_node

FRIEND = "friend-7981"
OWN = GrantRow("own:core-only-7981", USER, "core-only-7981", 1023, "active")


@pytest.fixture
def node(tmp_path, monkeypatch):
    """`(db, core, data, keys)`: a node's current store and core under `data`, the grant mirror on."""
    data = tmp_path / "node"
    keys = data / "keys"
    keys.mkdir(parents=True)
    make_secret(str(keys))
    (keys / "encryption.key").write_bytes(Fernet.generate_key())
    (keys / "content.key").write_bytes(os.urandom(32))
    monkeypatch.setenv("KEYS_DIR", str(keys))
    db = real_node(data, monkeypatch)
    core = Core(Store(str(data / "mantle-core.db")), lambda: read_secret(str(keys)))
    monkeypatch.setattr(core_router, "_core", core)
    core.store.put_grant(OWN)
    with acting_as(USER, principal_type="user"):
        desk = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Desk").id
    yield db, core, data, keys, desk
    core.store.close()


def _share(db, desk) -> str:
    with acting_as(USER, principal_type="user"):
        grant, _ = la.upsert_user_collection_grant(db, user_id=FRIEND, collection_id=desk,
                                                   granted_by=USER, can_read=True)
    return grant.id


def _revoke(db, gid) -> None:
    grant = la.get_grant_by_id(db, gid)
    grant.state = Grant.STATE_REVOKED
    with acting_as(USER, principal_type="user"):
        la.update_grant(db, grant)


def _snap(db, data, keys, out, which):
    if which == "lattice":
        db.artifacts.db.conn().execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return backup.snapshot(data / "live.db", out / "lattice.db", keys_dirs=[keys])
    return backup.snapshot(data / "mantle-core.db", out / "core.db", keys_dirs=[keys],
                           key_names=backup.CORE_KEY_NAMES)


def _held(store, who):
    return {r[0] for r in store.connect().execute(
        "SELECT id FROM grants WHERE grantee = ? AND state = 'active'", (who,))}


@pytest.mark.parametrize("first", ["lattice", "core"])
@pytest.mark.parametrize("between", ["grant", "revoke"])
def test_both_restored_stores_agree_on_a_grant_changed_between_their_copies(
        node, tmp_path, first, between):
    db, core, data, keys, desk = node
    shared = _share(db, desk) if between == "revoke" else None
    out = tmp_path / "out"
    out.mkdir()
    copies = {first: _snap(db, data, keys, out, first)}
    if between == "grant":
        shared = _share(db, desk)
    else:
        _revoke(db, shared)
    second = "core" if first == "lattice" else "lattice"
    copies[second] = _snap(db, data, keys, out, second)

    env = backup.restore(copies["lattice"], keys, tmp_path / "restored", core=copies["core"])
    restored = la.LatticeDatabase(env["MANTLE_LATTICE_PATH"], origin="restored-7981")
    store = Store(env["MANTLE_CORE_PATH"])
    try:
        on_lattice = {g.id for g in la.active_reach_grants(restored, FRIEND, "user")}
        # The restored store is as its copy was: after the change when it was copied second.
        shared_then = (between == "grant") == (first == "core")
        assert on_lattice == ({shared} if shared_then else set())
        assert _held(store, FRIEND) == on_lattice, "the core holds what the restored store holds"
        assert OWN.id in _held(store, USER), "the core's own grant on its own node is kept"
    finally:
        store.close()
        restored.close()
