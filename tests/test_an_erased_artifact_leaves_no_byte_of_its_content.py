"""An erased artifact leaves no byte of its content: not its body, not an earlier version's body.

B-4757. Create an artifact, update it twice, `DELETE /artifacts/{id}`: the answer was `deleted:
true, destroyed: 0`, and the shard's `cas/` count went 132, 133, 134, 135 and stayed at 135. Every
version's blob stayed on disk. The delete removed the live row and nothing else: the two archived
versions an update keeps (`vertex._snapshot_prior`), the three blobs they named, and their index
entries were all still there.

Run on a real shard: one store file, the local encrypted CAS beside it, the local search index, and
the real write paths (`_store_content_in_s3` is NOT stood in for). Only key custody is stood in for
(`real_node`). Bodies are encrypted at rest, so not finding a body's bytes in the files proves
little alone; the blob files each version had are recorded before the delete and must be gone.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.responses import Response
from starlette.requests import Request

from mantle.events import event_bus
from mantle.routers import artifacts_router as artifacts
from mantle.services import content_service as cs
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, _auth, real_node

#: The real `_store_content_in_s3`: the bodies go to the shard's CAS (`conftest`).
pytestmark = pytest.mark.real_content_store

BODIES = ("kestrel-ledger-ONE-4757", "kestrel-ledger-TWO-4757", "kestrel-ledger-THREE-4757")
REMAINS = ["tombstone", "history", "change_feed"]


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """`(db, data_dir)`: a node whose store, CAS, keys and index all live under `data_dir`."""
    data = tmp_path / "shard"
    (data / "keys").mkdir(parents=True)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(data / "live.db"))
    monkeypatch.setenv("KEYS_DIR", str(data / "keys"))
    real_store = ws._store_content_in_s3
    db = real_node(data, monkeypatch)
    # `real_node` keeps bodies out of the CAS; this file is about the CAS, so the real path writes.
    monkeypatch.setattr(ws, "_store_content_in_s3", real_store)
    import mantle.db.backend as backend
    backend._CONTENT = None
    cs._LOCAL_TIER_ABSENT_LOGGED = False
    events: list = []
    monkeypatch.setattr(event_bus, "publish_event_sync", events.append)
    monkeypatch.setattr(event_bus, "publish_event_in", lambda conn, e: events.append(e))
    with patch.object(cs, "edge_store_configured", return_value=False):
        yield db, data, events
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


async def _update(db, artifact_id: str, body: str) -> None:
    await artifacts.update_artifact(artifact_id=artifact_id,
                                    body=artifacts.UpdateArtifactRequest(content=body),
                                    auth=_auth(), store_db=db)


def _shelf(db) -> str:
    return ws.create_container(db, USER, content_type="application/vnd.agience.collection+json",
                               name="Ledgers").id


def _blob_path(data: Path, ref: str) -> Path:
    h = ref[len("cas/"):]
    return data / "cas" / h[:2] / h[2:4] / h


def _refs(db, root: str) -> list:
    return [r["content_ref"] for r in db.artifacts.versions_of(root) if r.get("content_ref")]


async def _three_versions(db, shelf: str) -> tuple:
    aid = await _create(db, shelf, BODIES[0])
    await _update(db, aid, BODIES[1])
    await _update(db, aid, BODIES[2])
    root = db.artifacts.get_artifact(aid).get("root_id") or aid
    return aid, root


def _settle(db) -> None:
    """Fold the WAL into the store file and truncate it, so every byte the store holds is in a
    file the scan reads, and none is in a log it no longer uses."""
    c = db.artifacts.db.conn()
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _files_holding(root: Path, needles) -> dict:
    hits: dict = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        for n in needles:
            if n.encode("utf-8") in raw:
                hits.setdefault(n, []).append(str(path.relative_to(root)))
    return hits


def _exported(db) -> bytes:
    """Everything a later shard export writes."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from mantle.mesh.export import export_shard

    class _Store:
        def __init__(self):
            self.objects: dict = {}

        def put(self, key, data, content_type=None):
            self.objects[key] = data

        def exists(self, key):
            return key in self.objects

    out = _Store()
    for state in ("live", "archived"):
        manifest = export_shard(db.artifacts, out, region_id="r", version=1, authority_id="a",
                                priv=Ed25519PrivateKey.generate(), state=state)
        out.objects["manifest:" + state] = repr(manifest).encode("utf-8")
    return b"".join(out.objects.values())


def _no_content_in(events: list) -> None:
    for e in events:
        text = repr(getattr(e, "payload", e))
        assert not [b for b in BODIES if b in text], ("an event carries content", e)
    deleted = [e for e in events if getattr(e, "name", "") == "artifact.deleted"]
    assert deleted, "the delete was not announced"
    for e in deleted:
        # Ids, the type and the creator: what a subscriber filters on, never the body.
        assert set(e.payload) <= {"artifact_id", "id", "collection_id", "content_type",
                                  "created_by"}, e.payload


async def test_a_deleted_artifact_takes_every_version_and_every_blob(shard, monkeypatch):
    db, data, events = shard
    with acting_as(USER, principal_type="user"):
        shelf = _shelf(db)
        aid, root = await _three_versions(db, shelf)

        refs = _refs(db, root)
        assert len(db.artifacts.versions_of(root)) == 3, "an update keeps the version it replaces"
        assert len(set(refs)) == 3, refs
        paths = [_blob_path(data, r) for r in refs]
        assert all(p.is_file() for p in paths), "each version's body is a blob in the shard's CAS"
        cas_before = sum(1 for p in (data / "cas").rglob("*") if p.is_file())

        answer = await artifacts.delete_artifact(artifact_id=aid, cascade=False, auth=_auth(),
                                                 store_db=db)

    gone = answer["destroyed"]
    assert answer["deleted"] is True
    assert gone["versions"] == 3 and gone["blobs"] == 3 and gone["members"] == 0, answer
    assert gone["edges"] >= 1, "the membership edge to the shelf goes with it"
    assert gone["index_entries"] >= 1, "its search postings go with it"
    assert answer["kept"] == {"shared_blobs": 0}, answer
    assert answer["remains"] == REMAINS
    artifacts.DeleteArtifactResponse.model_validate(answer)

    assert not [str(p) for p in paths if p.exists()], "a version's blob is still on disk"
    assert sum(1 for p in (data / "cas").rglob("*") if p.is_file()) == cas_before - 3
    assert db.artifacts.versions_of(root) == []
    assert db.artifacts.get_artifact(aid) is None

    _settle(db)
    assert _files_holding(data, BODIES) == {}
    exported = _exported(db)
    assert not [b for b in BODIES if b.encode("utf-8") in exported]
    _no_content_in(events)


async def test_a_blob_another_artifact_names_is_kept_and_counted(shard, monkeypatch):
    """Content is addressed by hash, so two rows can name one blob (two ingested files with the
    same bytes are one blob, `shard/content.put_content`). Deleting one keeps the other readable."""
    db, data, _events = shard
    with acting_as(USER, principal_type="user"):
        shelf = _shelf(db)
        first = await _create(db, shelf, BODIES[0])
        second = await _create(db, shelf, "placeholder body")
        ref = db.artifacts.get_artifact(first)["content_ref"]
        # The second names the first's blob, as a second ingest of the same bytes would.
        doc = db.artifacts.get_artifact(second)
        ctx = json.loads(doc["context"]) if isinstance(doc.get("context"), str) else dict(doc["context"])
        ctx["content_cas_ref"] = ref
        doc.update(content_ref=ref, context=json.dumps(ctx))
        db.artifacts.put_artifact(doc, snapshot=False)

        answer = await artifacts.delete_artifact(artifact_id=first, cascade=False, auth=_auth(),
                                                 store_db=db)
        assert answer["kept"] == {"shared_blobs": 1}, answer
        assert answer["destroyed"]["blobs"] == 0 and answer["destroyed"]["versions"] == 1, answer
        assert _blob_path(data, ref).is_file(), "a blob another artifact names was erased"

        still = await artifacts.read_artifact(artifact_id=second, response=Response(),
                                              auth=_auth(), store_db=db)
        assert still["content"] == BODIES[0], "the artifact sharing the blob no longer reads"

        # The last one to name it takes it.
        answer = await artifacts.delete_artifact(artifact_id=second, cascade=False, auth=_auth(),
                                                 store_db=db)
    assert answer["kept"] == {"shared_blobs": 0} and answer["destroyed"]["blobs"] == 1, answer
    assert not _blob_path(data, ref).exists()


async def test_a_person_s_erasure_removes_the_bytes_too(shard, monkeypatch):
    """`POST /system/erasure/{person_id}` and `manage_erasure.py` both run `shard/erasure.erase`,
    which erases each artifact as `DELETE` does: every version's blob goes, not only the row."""
    from mantle.shard import erasure

    db, data, events = shard
    with acting_as(USER, principal_type="user"):
        shelf = _shelf(db)
        aid, root = await _three_versions(db, shelf)
        paths = [_blob_path(data, r) for r in _refs(db, root)]
        assert len(paths) == 3 and all(p.is_file() for p in paths)

    report = erasure.erase(db, USER, apply=True)

    assert report["complete"] is True, report
    assert aid in report["found"]["authored"], report["found"]
    # The three versions, and the shelf they made and the grants issued to them, one version each.
    theirs = report["counts"]["collections"] + report["counts"]["grants"]
    assert report["counts"]["collections"] == 1, report["found"]
    assert report["destroyed"]["versions"] == 3 + theirs and report["destroyed"]["blobs"] == 3, report
    assert report["kept"] == {"shared_blobs": 0}
    assert not [str(p) for p in paths if p.exists()], "the person's erasure left a blob on disk"
    assert db.artifacts.versions_of(root) == []

    _settle(db)
    assert _files_holding(data, BODIES) == {}
    for e in events:
        assert not [b for b in BODIES if b in repr(getattr(e, "payload", e))], e


def test_the_cli_and_the_route_reach_the_same_erase():
    """`manage_erasure.py` opens the store and calls `shard/erasure.erase`; so does the route, and
    the scoped route calls `erasure.erase_scoped`. Both apply through `erasure._apply`, which is
    `services/artifact_erasure.erase_artifact` for each artifact, and nothing else deletes rows on
    that path."""
    import inspect

    from mantle.routers import system_router
    from mantle.scripts import manage_erasure
    from mantle.shard import erasure

    assert "erasure.erase(" in inspect.getsource(manage_erasure.erase)
    assert "erasure.erase" in inspect.getsource(system_router.erase_person)
    assert "erasure.erase_scoped" in inspect.getsource(system_router.erase_scoped)
    for entry in (erasure.erase, erasure.erase_scoped):
        assert "_apply(" in inspect.getsource(entry), entry.__name__
    src = inspect.getsource(erasure._apply)
    assert "erase_artifact(" in src and "delete_artifact(" not in src
