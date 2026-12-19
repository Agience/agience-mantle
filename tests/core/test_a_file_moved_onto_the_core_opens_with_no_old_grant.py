"""A file the current store holds under its own envelope moves with its node: the migration reads
it once through the current store's byte path and holds it on the core, sealed under the node's
root, so GET /core/nodes/{id}/content answers the same bytes with no current-store grant. A file
that does not open is reported and left where it is, and a second run reads no file again."""
from __future__ import annotations

import json
import os

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from mantle.core import router as core_router
from mantle.core.migrate import migrate
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext, get_auth

from ..test_a_client_cannot_forge_its_mint import _auth, db  # noqa: F401

USER = "u-filer"
PHOTO = b"\x89PNG" + bytes(range(64))


class _Tier:
    """The core's content store, in memory."""

    def __init__(self) -> None:
        self.held = {}

    def put(self, ref, blob, collection=None):
        self.held[ref] = blob

    def get(self, ref, collection=None):
        return self.held[ref]


def _bytes_request(body: bytes) -> Request:
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request({"type": "http", "method": "PUT", "path": "/artifacts/x/content",
                    "headers": [(b"content-type", b"image/png"),
                                (b"content-length", str(len(body)).encode())]}, receive)


def _old_store_files(monkeypatch):
    """The current store's byte path, in memory: what it seals it opens again, except a file
    whose envelope no longer opens."""
    import mantle.services.content_service as cs
    held, broken = {}, set()

    def put(content_key, data, content_type, *a, **k):
        ref = "cas/" + format(len(held) + 1, "064x")
        held[ref] = data
        return ref

    def get(content_key, owner_id, *, probing=False, cas_ref=None, collection_id=None):
        if cas_ref in broken:
            raise cs.ContentDecryptionError("the envelope does not open")
        return held[cas_ref]

    monkeypatch.setattr(cs, "put_bytes_encrypted", put)
    monkeypatch.setattr(cs, "get_bytes_decrypted", get)
    monkeypatch.setattr(cs, "local_content_has", lambda ref: ref in held)
    monkeypatch.setattr(cs, "head_object", lambda key: None)
    monkeypatch.setattr(cs, "persist_object_to_durable", lambda key: False)
    return held, broken


async def _file(db, inbox, name, data):  # noqa: F811
    init = await artifacts.upload_initiate(
        artifact_id=inbox, body=artifacts.UploadInitiateRequest(filename=name,
                                                                 content_type="image/png",
                                                                 size=len(data)),
        auth=_auth(USER, "user"), store_db=db)
    await artifacts.put_artifact_content(artifact_id=init["upload_id"],
                                         request=_bytes_request(data),
                                         auth=_auth(USER, "user"), store_db=db)
    return init["upload_id"]


def _read_on_the_core(core, node_id):
    app = FastAPI()
    app.include_router(core_router.router)
    app.dependency_overrides[core_router.get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id=USER,
                                                             principal_type="user", user_id=USER)
    with TestClient(app) as client:
        return client.get(f"/core/nodes/{node_id}/content")


async def test_a_moved_file_reads_the_same_bytes_from_the_core(db, tmp_path, monkeypatch):  # noqa: F811
    held, broken = _old_store_files(monkeypatch)
    with acting_as(USER, principal_type="user"):
        inbox = ws.create_container(db, USER, name="Home").id
        photo = await _file(db, inbox, "photo.png", PHOTO)
        lost = await _file(db, inbox, "lost.png", b"gone")
    ctx = db.artifacts.get_artifact(lost)["context"]
    lost_ref = (json.loads(ctx) if isinstance(ctx, str) else ctx)["content_cas_ref"]
    broken.add(lost_ref)

    tier = _Tier()
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    monkeypatch.setattr(core_router, "_core", core)
    with acting_as(USER, principal_type="user"):
        rep = migrate(db, core, USER)
    assert (rep.files, rep.files_moved, rep.unopened_files) == (2, 1, [lost])
    assert rep.ok, "a file that does not open is recorded, and does not fail the run"
    recorded = core.store.unopened_files()
    assert list(recorded) == [lost] and recorded[lost], "recorded once, by id, with why"
    first_at = core.store.connect().execute("SELECT at FROM files_unopened").fetchone()[0]

    got = _read_on_the_core(core, photo)
    assert got.status_code == 200, got.text
    assert got.content == PHOTO
    assert core.store.node(photo).content_ref, "the file is named by the node's own content_ref"
    assert all(PHOTO not in blob for blob in tier.held.values()), "held sealed"
    assert not core.store.node(lost).content_ref, "a file that does not open is left in place"
    lost_ctx = core.session(USER).read(lost)["context"]
    assert lost_ctx.get("content_cas_ref") == lost_ref

    held.clear()                                    # the current store's bytes are gone
    with acting_as(USER, principal_type="user"):
        again = migrate(db, core, USER)
    assert again.files_moved == 0 and again.unopened_files == [lost], \
        "a second run reads no file the core already holds"
    assert again.ok == rep.ok, "the second run over the same data reads as the first"
    assert core.store.connect().execute("SELECT at FROM files_unopened").fetchone()[0] == first_at, \
        "the record is kept as first made"
    assert _read_on_the_core(core, photo).content == PHOTO
    core.store.close()
