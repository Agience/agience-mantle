"""Pilot A9, on the core: a local shard's operator exports the core and puts it back.

The core's store (`mantle-core.db`) is a file of its own beside the lattice store, sealed under
`core.key`. `GET /system/backup/core` (an admin's) and `python -m mantle.scripts.backup --core`
snapshot it, recording the check values of `core.key` and `content.key`; `restore(..., core=)`
puts the copy beside the restored lattice store, and refuses keys it was not taken under. A shard
opened on the restored directory finds by search what the shard it was taken from found.
"""
from __future__ import annotations

import os
import sqlite3

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.seal import make_secret, read_secret
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import backup
from mantle.services.dependencies import AuthContext, get_auth

TITLES = ("Osprey ledger for the spring count", "Heron register", "Osprey nesting survey")
QUERIES = ("osprey", "heron register", "survey ledger")


def _client(core: Core):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    return TestClient(app)


def _found(client) -> dict:
    return {q: sorted(i["id"] for i in client.get("/core/search", params={"q": q}).json()["items"])
            for q in QUERIES}


def _keys(d):
    d.mkdir(parents=True)
    make_secret(str(d))
    (d / "encryption.key").write_bytes(Fernet.generate_key())
    (d / "content.key").write_bytes(os.urandom(32))
    return d


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """`(data, keys, found)`: a shard's lattice and core files under `data`, and what its search
    finds."""
    data = tmp_path / "shard"
    keys = _keys(data / "keys")
    with sqlite3.connect(data / "mantle-lattice.db") as c:
        c.execute("CREATE TABLE t (x)")
    core = Core(Store(str(data / "mantle-core.db")), lambda: read_secret(str(keys)))
    monkeypatch.setattr(core_router, "_core", core)
    with _client(core) as client:
        desk = client.post("/core/nodes", json={"context": {"title": "Desk"}}).json()["id"]
        for title in TITLES:
            r = client.post("/core/nodes", json={"content_type": "text/plain", "parent": desk,
                                                 "context": {"title": title}})
            assert r.status_code == 201, r.text
        found = _found(client)
    core.store.close()
    assert found["osprey"] and found["heron register"], "the shard finds what it holds"
    return data, keys, found


def _copies(data, keys, out):
    out.mkdir()
    lattice = backup.snapshot(data / "mantle-lattice.db", out / "lattice.db", keys_dirs=[keys])
    core = backup.snapshot(data / "mantle-core.db", out / "core.db", keys_dirs=[keys],
                           key_names=backup.CORE_KEY_NAMES)
    return lattice, core


def test_an_export_restores_into_a_fresh_shard_with_the_same_search(shard, tmp_path, monkeypatch):
    data, keys, found = shard
    lattice, core_copy = _copies(data, keys, tmp_path / "out")
    assert set(backup.recorded_checks(core_copy)) == {"core.key", "content.key"}

    env = backup.restore(lattice, keys, tmp_path / "fresh", core=core_copy)
    assert env["MANTLE_CORE_PATH"] == str(tmp_path / "fresh" / backup.CORE_NAME)
    restored = Core(Store(env["MANTLE_CORE_PATH"]), lambda: read_secret(env["KEYS_DIR"]))
    monkeypatch.setattr(core_router, "_core", restored)
    try:
        with _client(restored) as client:
            assert _found(client) == found
    finally:
        restored.store.close()
    assert backup.recorded_checks(env["MANTLE_CORE_PATH"]) is None, "the copy's checks are dropped"


def test_a_core_copy_is_refused_under_keys_it_was_not_taken_under(shard, tmp_path):
    data, keys, _ = shard
    lattice, core_copy = _copies(data, keys, tmp_path / "out")
    other = tmp_path / "other-keys"
    other.mkdir()
    for f in keys.iterdir():
        (other / f.name).write_bytes(f.read_bytes())
    (other / "core.key").unlink()
    make_secret(str(other))                       # the lattice's keys, another core.key
    with pytest.raises(backup.RestoreRefused, match="core.key"):
        backup.restore(lattice, other, tmp_path / "fresh", core=core_copy)
    assert not (tmp_path / "fresh").exists(), "nothing is written when the keys are refused"


def test_the_backup_command_copies_the_core(shard, tmp_path, monkeypatch):
    from mantle.scripts import backup as cmd
    data, keys, _ = shard
    monkeypatch.setenv("MANTLE_CORE_PATH", str(data / "mantle-core.db"))
    monkeypatch.setenv("KEYS_DIR", str(keys))
    assert cmd.main(["--core", "--to", str(tmp_path / "core.db")]) == 0
    assert set(backup.recorded_checks(tmp_path / "core.db")) == {"core.key", "content.key"}


def _admin_app(monkeypatch):
    from mantle import main
    from mantle.routers import system_router
    from mantle.services.dependencies import get_store_db

    main.app.dependency_overrides[get_auth] = lambda: object()
    main.app.dependency_overrides[get_store_db] = lambda: object()
    monkeypatch.setattr(system_router, "require_platform_admin", lambda auth, store: "admin")
    return main.app


def test_the_core_backup_route_is_for_platform_admins():
    from mantle import main
    assert TestClient(main.app, raise_server_exceptions=False).get(
        "/system/backup/core").status_code in (401, 403)


def test_the_core_backup_route_streams_the_core_to_an_admin(shard, tmp_path, monkeypatch):
    data, keys, _ = shard
    monkeypatch.setenv("MANTLE_CORE_PATH", str(data / "mantle-core.db"))
    monkeypatch.setenv("KEYS_DIR", str(keys))
    app = _admin_app(monkeypatch)
    try:
        r = TestClient(app).get("/system/backup/core")
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200, r.text
    got = tmp_path / "got.db"
    got.write_bytes(r.content)
    assert set(backup.recorded_checks(got)) == {"core.key", "content.key"}
    assert not list(data.glob(".backup-*")), "the snapshot is removed once sent"


def test_the_core_backup_route_is_404_on_a_node_with_no_core(tmp_path, monkeypatch):
    monkeypatch.setenv("MANTLE_CORE_PATH", str(tmp_path / "absent.db"))
    app = _admin_app(monkeypatch)
    try:
        r = TestClient(app, raise_server_exceptions=False).get("/system/backup/core")
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 404


def test_health_answers_with_no_token(monkeypatch):
    from mantle import main

    async def ok():
        return {"store_status": True, "status": "ok"}

    monkeypatch.setattr(main, "check_backend_status", ok)
    r = TestClient(main.app, raise_server_exceptions=False).get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_the_schema_names_its_release_and_the_core_export():
    from mantle import main
    client = TestClient(main.app, raise_server_exceptions=False)
    schema = client.get("/openapi.json").json()
    assert schema["info"]["version"] in (client.get("/version").json()["version"], "0.0.0+unknown")
    assert "/system/backup/core" in schema["paths"] and "/core/search" in schema["paths"]
