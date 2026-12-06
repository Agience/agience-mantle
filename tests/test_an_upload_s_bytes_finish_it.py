"""An upload's bytes finish it, and a finished upload stays finished.

Prod 202612.02.1: an uploaded image stayed at 'Uploading 0%' after a reload, its window empty. The
upload left `uploading` only on a second call, `PATCH /upload-status {complete}`, which a client
makes after its PUT answers; a reload, a closed tab or a lost answer left it open for good. The
content PUT now completes an open upload itself, and the progress reports a client sends without
waiting cannot reopen one that has finished.
"""
from __future__ import annotations

import json

from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_client_cannot_forge_its_mint import _auth, _ctx, db  # noqa: F401

USER = "u-uploader"
CAS_REF = "cas/" + "b" * 64


def _bytes_request(body: bytes, ctype: str = "image/png") -> Request:
    sent = {"done": False}

    async def receive():
        if sent["done"]:
            return {"type": "http.disconnect"}
        sent["done"] = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request({"type": "http", "method": "PUT", "path": "/artifacts/x/content",
                    "headers": [(b"content-type", ctype.encode()),
                                (b"content-length", str(len(body)).encode())]}, receive)


def _a_local_store_only(monkeypatch):
    import mantle.services.content_service as cs
    monkeypatch.setattr(cs, "put_bytes_encrypted", lambda *a, **k: CAS_REF)
    monkeypatch.setattr(cs, "local_content_has", lambda ref: ref == CAS_REF)
    monkeypatch.setattr(cs, "head_object", lambda key: None)
    monkeypatch.setattr(cs, "persist_object_to_durable", lambda key: False)


async def _initiate_and_put(db):  # noqa: F811
    with acting_as(USER, principal_type="user"):
        inbox = ws.create_container(db, USER, name="w").id
        init = await artifacts.upload_initiate(
            artifact_id=inbox,
            body=artifacts.UploadInitiateRequest(filename="dot.png", content_type="image/png", size=70),
            auth=_auth(USER, "user"), store_db=db)
        assert _ctx(db, init["upload_id"])["upload"]["status"] == "initiated"
        stored = await artifacts.put_artifact_content(
            artifact_id=init["upload_id"], request=_bytes_request(b"\x89PNG" + b"\0" * 66),
            auth=_auth(USER, "user"), store_db=db)
    return inbox, init["upload_id"], stored


async def test_the_bytes_of_an_upload_finish_it_with_no_second_call(db, monkeypatch):  # noqa: F811
    _a_local_store_only(monkeypatch)
    _inbox, aid, stored = await _initiate_and_put(db)
    assert stored["stored"] is True
    ctx = _ctx(db, aid)
    assert "upload" not in ctx, "the upload is still open after its bytes landed"
    assert ctx["content_cas_ref"] == CAS_REF


async def test_a_late_progress_report_does_not_reopen_a_finished_upload(db, monkeypatch):  # noqa: F811
    _a_local_store_only(monkeypatch)
    _inbox, aid, _ = await _initiate_and_put(db)
    with acting_as(USER, principal_type="user"):
        for status, progress in ((None, 0.5), ("uploading", 1.0), ("complete", None), ("failed", None)):
            await artifacts.upload_status(
                artifact_id=aid, body=artifacts.UploadStatusRequest(status=status, progress=progress),
                auth=_auth(USER, "user"), store_db=db)
            assert "upload" not in _ctx(db, aid), f"{status!r} reopened a finished upload"


async def test_an_upload_with_no_bytes_yet_still_takes_its_progress(db, monkeypatch):  # noqa: F811
    _a_local_store_only(monkeypatch)
    with acting_as(USER, principal_type="user"):
        inbox = ws.create_container(db, USER, name="w").id
        init = await artifacts.upload_initiate(
            artifact_id=inbox,
            body=artifacts.UploadInitiateRequest(filename="big.png", content_type="image/png", size=70),
            auth=_auth(USER, "user"), store_db=db)
        await artifacts.upload_status(
            artifact_id=init["upload_id"],
            body=artifacts.UploadStatusRequest(status="uploading", progress=0.25),
            auth=_auth(USER, "user"), store_db=db)
    up = _ctx(db, init["upload_id"])["upload"]
    assert (up["status"], up["progress"]) == ("uploading", 0.25)
