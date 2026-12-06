"""A shard restores from its own backup: the store copy, its key files, its content blobs and its
search indexes, into an empty directory, and reads there as it read before.

A backup records the check value of each key the store is sealed under (`services.backup`), and a
restore under any other keys is refused before it writes anything: a store opened under the wrong
keys reads as one with nothing in it, which no one notices until they look for something.

Run on a real shard (`real_content_store`): the store file, the local encrypted CAS beside it, and
the local search index, written through the real write paths. Only key custody is stood in for
(`real_node`).
"""
from __future__ import annotations

import json
import shutil
from unittest.mock import patch

import pytest
from cryptography.fernet import Fernet
from fastapi.responses import Response
from starlette.requests import Request

from mantle.db import lattice_api as store
from mantle.events import event_bus
from mantle.routers import artifacts_router as artifacts
from mantle.services import backup
from mantle.services import content_service as cs
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, _auth, _recall, real_node

pytestmark = pytest.mark.real_content_store

BODIES = ("osprey-ledger-first-5301", "osprey-ledger-second-5301", "osprey-ledger-third-5301")
OTHER = "heron-register-5301"


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """`(db, data)`: a node whose store, keys, CAS and indexes all live under `data`."""
    data = tmp_path / "shard"
    (data / "keys").mkdir(parents=True)
    (data / "keys" / "encryption.key").write_bytes(Fernet.generate_key())
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(data / "live.db"))
    monkeypatch.setenv("KEYS_DIR", str(data / "keys"))
    real_store = ws._store_content_in_s3
    db = real_node(data, monkeypatch)
    monkeypatch.setattr(ws, "_store_content_in_s3", real_store)
    import mantle.db.backend as backend
    backend._CONTENT = None
    cs._LOCAL_TIER_ABSENT_LOGGED = False
    monkeypatch.setattr(event_bus, "publish_event_sync", lambda e: None)
    monkeypatch.setattr(event_bus, "publish_event_in", lambda conn, e: None)
    with patch.object(cs, "edge_store_configured", return_value=False):
        yield db, data
    backend._CONTENT = None


def _req() -> Request:
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                    "query_string": b""})


async def _create(db, shelf: str, body: str) -> str:
    doc = await artifacts.create_artifact(
        request=_req(), response=Response(), auth=_auth(), store_db=db,
        body=artifacts.CreateArtifactRequest(
            container_id=shelf, content=body,
            context=json.dumps({"title": "ledger", "content_type": "text/plain"})))
    return doc["id"]


async def _written(db):
    """A shelf, an artifact with three versions, and a second artifact."""
    shelf = ws.create_container(db, USER, content_type="application/vnd.agience.collection+json",
                                name="Ledgers").id
    aid = await _create(db, shelf, BODIES[0])
    for body in BODIES[1:]:
        await artifacts.update_artifact(artifact_id=aid,
                                        body=artifacts.UpdateArtifactRequest(content=body),
                                        auth=_auth(), store_db=db)
    other = await _create(db, shelf, OTHER)
    return shelf, aid, other


async def _seen(db, ids) -> dict:
    """What a reader sees of each artifact: its content, its versions' content refs, and what
    recall finds for each body."""
    out = {}
    with acting_as(USER, principal_type="user"):
        for aid in ids:
            doc = await artifacts.read_artifact(artifact_id=aid, response=Response(),
                                                auth=_auth(), store_db=db)
            root = db.artifacts.get_artifact(aid).get("root_id") or aid
            out[aid] = (doc["content"],
                        sorted(r.get("content_ref") or "" for r in db.artifacts.versions_of(root)))
        out["recall"] = {b: _recall(db, b) for b in (BODIES[2], OTHER)}
    return out


def _settle(db) -> None:
    db.artifacts.db.conn().execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _open(env: dict, monkeypatch):
    """A node on the restored directory: its store, and every setting pointed at it."""
    import mantle.db.backend as backend
    import mantle.services.dependencies as deps
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend._CONTENT = None
    db = store.LatticeDatabase(env["MANTLE_LATTICE_PATH"], origin="restored-test")

    def _store_db():
        yield db
    monkeypatch.setattr(deps, "get_store_db", _store_db)
    return db


async def _backed_up(shard, tmp_path):
    db, data = shard
    with acting_as(USER, principal_type="user"):
        _shelf, aid, other = await _written(db)
    before = await _seen(db, (aid, other))
    _settle(db)
    copy = backup.snapshot(data / "live.db", tmp_path / "backup.db")
    return db, data, copy, (aid, other), before


async def test_a_restored_shard_reads_every_artifact_version_and_recall_as_before(
        shard, tmp_path, monkeypatch):
    db, data, copy, ids, before = await _backed_up(shard, tmp_path)
    assert len(before[ids[0]][1]) == 3, "an update keeps the versions it replaces"
    assert before["recall"][BODIES[2]] and before["recall"][OTHER], before["recall"]

    env = backup.restore(copy, data / "keys", tmp_path / "restored", cas=data / "cas",
                         sse=data / "sse", cells=data / "cells")
    restored = _open(env, monkeypatch)
    assert await _seen(restored, ids) == before
    assert backup.CHECK_TABLE not in {r[0] for r in restored.artifacts.db.conn().execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}


@pytest.mark.parametrize("name", backup.KEY_NAMES)
async def test_a_restore_under_another_key_is_refused_and_writes_nothing(
        shard, tmp_path, name):
    _db, data, copy, _ids, _before = await _backed_up(shard, tmp_path)
    assert set(backup.recorded_checks(copy)) == set(backup.KEY_NAMES)
    wrong = tmp_path / "wrong-keys"
    shutil.copytree(data / "keys", wrong)
    (wrong / name).write_bytes(Fernet.generate_key())
    into = tmp_path / "restored"
    with pytest.raises(backup.RestoreRefused, match=name):
        backup.restore(copy, wrong, into, cas=data / "cas")
    assert not into.exists()
    (wrong / name).unlink()
    with pytest.raises(backup.RestoreRefused, match="missing"):
        backup.restore(copy, wrong, into, cas=data / "cas")


async def test_a_copy_that_records_no_key_checks_restores_only_unverified(shard, tmp_path):
    db, data = shard
    with acting_as(USER, principal_type="user"):
        await _written(db)
    _settle(db)
    copy = backup.snapshot(data / "live.db", tmp_path / "bare.db", keys_dirs=())
    assert backup.recorded_checks(copy) is None
    with pytest.raises(backup.RestoreRefused, match="records no key check"):
        backup.restore(copy, data / "keys", tmp_path / "a")
    env = backup.restore(copy, data / "keys", tmp_path / "b", cas=data / "cas", unverified=True)
    assert (tmp_path / "b" / backup.STORE_NAME).is_file() and env["KEYS_DIR"]


async def test_a_restore_writes_only_into_an_empty_directory(shard, tmp_path):
    _db, data, copy, _ids, _before = await _backed_up(shard, tmp_path)
    into = tmp_path / "busy"
    into.mkdir()
    (into / "something").write_text("x")
    with pytest.raises(backup.RestoreRefused, match="not empty"):
        backup.restore(copy, data / "keys", into)


def test_the_command_restores_and_names_the_settings(tmp_path, capsys):
    from mantle.scripts import restore as cli
    src = tmp_path / "live.db"
    import sqlite3
    with sqlite3.connect(src) as c:
        c.execute("CREATE TABLE t (x)")
    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "encryption.key").write_bytes(Fernet.generate_key())
    copy = backup.snapshot(src, tmp_path / "copy.db", keys_dirs=(keys,))
    assert cli.main(["--backup", str(copy), "--keys", str(keys), "--into",
                     str(tmp_path / "out")]) == 0
    assert "MANTLE_LATTICE_PATH=" in capsys.readouterr().out
    other = tmp_path / "other"
    other.mkdir()
    (other / "encryption.key").write_bytes(Fernet.generate_key())
    assert cli.main(["--backup", str(copy), "--keys", str(other), "--into",
                     str(tmp_path / "out2")]) == 1
    assert "not the key" in capsys.readouterr().err
