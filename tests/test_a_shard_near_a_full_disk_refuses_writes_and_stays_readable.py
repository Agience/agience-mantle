"""A shard whose disk is nearly full refuses writes with 507 and stays readable.

`services.storage_room.require_room` measures the free space under the store file and the local
CAS before a create, an update or an upload writes anything. Below the reserve the write is refused
with 507 and nothing is written, while a read, a recall and an erase go on working: an erase is how
the owner makes room. A write that still fails for space part-way, its body stored and its row
not, leaves no blob behind.

Run on a real shard (one store file, its CAS and its local index, `real_node`). A full disk is
stood in for by the free space `require_room` reads: making a real one needs a mount, which a
test run has no right to.
"""
from __future__ import annotations

import json
import sqlite3
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.responses import Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import content_service as cs
from mantle.services import storage_room
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, _auth, real_node

pytestmark = pytest.mark.real_content_store

WORD = "fulldiskwrenx"
_Usage = namedtuple("_Usage", "total used free")


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """`(db, data_dir)`: a node whose store, CAS, keys and index live under `data_dir`."""
    data = tmp_path / "shard"
    (data / "keys").mkdir(parents=True)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(data / "live.db"))
    monkeypatch.setenv("KEYS_DIR", str(data / "keys"))
    monkeypatch.setenv(storage_room.RESERVE_ENV, "64")
    real_store = ws._store_content_in_s3
    db = real_node(data, monkeypatch)
    monkeypatch.setattr(ws, "_store_content_in_s3", real_store)
    import mantle.db.backend as backend
    backend._CONTENT = None
    cs._LOCAL_TIER_ABSENT_LOGGED = False
    with patch.object(cs, "edge_store_configured", return_value=False):
        yield db, data
    backend._CONTENT = None


def _disk(monkeypatch, free_mb: float) -> None:
    """The disk under the shard reports `free_mb` free."""
    free = int(free_mb * 2**20)
    monkeypatch.setattr(storage_room.shutil, "disk_usage", lambda _p: _Usage(10 * free + 1, 0, free))


def _req() -> Request:
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                    "query_string": b""})


async def _create(db, shelf: str, body: str) -> str:
    doc = await artifacts.create_artifact(
        request=_req(), response=Response(), auth=_auth(), store_db=db,
        body=artifacts.CreateArtifactRequest(
            container_id=shelf, content=body,
            context=json.dumps({"title": "note", "content_type": "text/plain"})))
    return doc["id"]


async def _update(db, artifact_id: str, body: str) -> None:
    await artifacts.update_artifact(artifact_id=artifact_id,
                                    body=artifacts.UpdateArtifactRequest(content=body),
                                    auth=_auth(), store_db=db)


def _shelf(db) -> str:
    return ws.create_container(db, USER, content_type="application/vnd.agience.collection+json",
                               name="Notes").id


def _blobs(data: Path) -> set:
    return {p for p in (data / "cas").rglob("*") if p.is_file()} if (data / "cas").exists() else set()


def _rows(db) -> int:
    return db.artifacts.db.read().execute("SELECT COUNT(*) FROM vertex").fetchone()[0]


async def test_below_the_reserve_a_write_is_refused_507_and_reads_recall_and_erase_work(
        shard, monkeypatch):
    db, data = shard
    with acting_as(USER, principal_type="user"):
        shelf = _shelf(db)
        kept = await _create(db, shelf, "a body to keep " + WORD)
        gone = await _create(db, shelf, "a body to erase " + WORD)

        _disk(monkeypatch, 10)
        blobs, rows = _blobs(data), _rows(db)
        with pytest.raises(HTTPException) as created:
            await _create(db, shelf, "a body with no room " + WORD)
        with pytest.raises(HTTPException) as updated:
            await _update(db, kept, "a new version with no room " + WORD)
        assert created.value.status_code == 507 and updated.value.status_code == 507
        assert "erase" in created.value.detail, "the refusal says how to make room"
        assert _blobs(data) == blobs and _rows(db) == rows, "a refused write wrote something"

        read = await artifacts.read_artifact(artifact_id=kept, response=Response(), auth=_auth(),
                                             store_db=db)
        assert WORD in (read.get("content") or ""), "a read below the reserve answers"
        hits = await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text=WORD, state="live", size=20),
            auth=_auth(), store_db=db)
        found = {h.get("id") for h in (hits if isinstance(hits, dict) else hits.model_dump())["hits"]}
        assert kept in found, "a recall below the reserve finds what is there"
        erased = await artifacts.delete_artifact(artifact_id=gone, cascade=False, auth=_auth(),
                                                 store_db=db)
        assert erased["deleted"] is True, "an erase below the reserve runs"

        _disk(monkeypatch, 1000)
        await _update(db, kept, "room again " + WORD)


async def test_a_create_that_fails_for_space_after_its_body_is_stored_leaves_no_blob(shard, monkeypatch):
    db, data = shard
    with acting_as(USER, principal_type="user"):
        shelf = _shelf(db)
        blobs, rows = _blobs(data), _rows(db)

        def full(*_a, **_k):
            raise sqlite3.OperationalError("database or disk is full")

        with patch.object(ws.store, "create_artifact", full):
            with pytest.raises(sqlite3.OperationalError):
                await _create(db, shelf, "a body whose row never lands " + WORD)
    assert _blobs(data) == blobs, "the body was stored and its row was not: an orphan blob"
    assert _rows(db) == rows


async def test_an_update_that_fails_for_space_leaves_its_new_blob_out_and_the_old_one_in(
        shard, monkeypatch):
    db, data = shard
    with acting_as(USER, principal_type="user"):
        shelf = _shelf(db)
        aid = await _create(db, shelf, "the first version " + WORD)
        blobs, rows = _blobs(data), _rows(db)

        def full(*_a, **_k):
            raise sqlite3.OperationalError("database or disk is full")

        with patch.object(ws.store, "update_artifact", full):
            with pytest.raises(sqlite3.OperationalError):
                await _update(db, aid, "a second version whose row never lands " + WORD)
    assert _blobs(data) == blobs, "the new version's blob outlived its failed row, or the old one went"
    assert _rows(db) == rows


def test_the_reserve_is_read_from_its_setting_then_the_environment(monkeypatch):
    monkeypatch.setenv(storage_room.RESERVE_ENV, "100")
    with patch("mantle.services.platform_settings_service.settings.get", return_value=None):
        assert storage_room.reserve_bytes() == 100 * 2**20
    with patch("mantle.services.platform_settings_service.settings.get", return_value="7"):
        assert storage_room.reserve_bytes() == 7 * 2**20
    monkeypatch.delenv(storage_room.RESERVE_ENV)
    with patch("mantle.services.platform_settings_service.settings.get", return_value=None):
        assert storage_room.reserve_bytes() == storage_room.DEFAULT_RESERVE_MB * 2**20
