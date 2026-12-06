"""A scoped erasure runs in the live server: one artifact, or every artifact of one type in a
collection, erased through `POST /system/erasure` while other requests are answered.

The erasure runs on the server's own store handle, under its write lock, through the same
per-artifact erase as `DELETE /artifacts/{id}`. On a real shard (one store file, the local index,
the real write paths; only key custody stood in for), a dry run changes nothing, an applied run
removes exactly the scoped artifacts and reports their counts, and writes and reads made from other
threads while it runs all succeed.
"""
from __future__ import annotations

import asyncio
import json
import threading

import pytest
from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.routers.system_router import router
from mantle.services import dependencies
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import get_auth, get_store_db

from .test_there_is_no_promotion_state import USER, _auth, real_node

COLLECTION_CT = "application/vnd.agience.collection+json"
NOTE = "text/plain"
DRAFT = "text/markdown"


@pytest.fixture
def node(tmp_path, monkeypatch):
    data = tmp_path / "shard"
    (data / "keys").mkdir(parents=True)
    monkeypatch.setenv("MANTLE_LATTICE_PATH", str(data / "live.db"))
    monkeypatch.setenv("KEYS_DIR", str(data / "keys"))
    db = real_node(data, monkeypatch)
    monkeypatch.setattr(dependencies, "is_platform_admin", lambda *a, **k: True)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_auth] = lambda: _auth()
    app.dependency_overrides[get_store_db] = lambda: db
    with TestClient(app) as client:
        yield db, client


def _req() -> Request:
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                    "query_string": b""})


def _create(db, container: str, body: str, content_type: str) -> str:
    doc = asyncio.run(artifacts.create_artifact(
        request=_req(), response=Response(), auth=_auth(), store_db=db,
        body=artifacts.CreateArtifactRequest(
            container_id=container, content=body,
            context=json.dumps({"title": body, "content_type": content_type}))))
    return doc["id"]


def _container(db, name: str) -> str:
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=COLLECTION_CT, name=name).id


def _present(db, ids) -> set:
    return {i for i in ids if db.artifacts.get_artifact(i) is not None}


def test_a_dry_run_reports_the_scope_and_erases_nothing(node):
    db, client = node
    shelf = _container(db, "Shelf")
    notes = [_create(db, shelf, f"note {i}", NOTE) for i in range(3)]
    draft = _create(db, shelf, "draft", DRAFT)

    resp = client.post("/system/erasure", params={"collection_id": shelf, "content_type": NOTE})
    assert resp.status_code == 200, resp.text
    report = resp.json()
    assert report["dry_run"] is True and report["applied"] is False
    assert sorted(report["found"]["scoped"]) == sorted(notes) and report["total"] == 3
    assert _present(db, notes + [draft]) == set(notes + [draft])


def test_an_applied_scope_erases_its_type_while_other_requests_are_answered(node):
    db, client = node
    shelf = _container(db, "Shelf")
    other = _container(db, "Other")
    notes = [_create(db, shelf, f"note {i}", NOTE) for i in range(40)]
    draft = _create(db, shelf, "draft", DRAFT)
    elsewhere = _create(db, other, "a note elsewhere", NOTE)

    stop, written, read, errors = threading.Event(), [], [], []

    def writer():
        i = 0
        while not stop.is_set():
            try:
                written.append(_create(db, other, f"concurrent {i}", NOTE))
            except Exception as exc:  # noqa: BLE001 — every failure is the finding
                errors.append(repr(exc))
            i += 1

    def reader():
        while not stop.is_set():
            try:
                read.append(db.artifacts.get_artifact(elsewhere) is not None)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    try:
        resp = client.post("/system/erasure", params={
            "collection_id": shelf, "content_type": NOTE, "apply": "true"})
    finally:
        stop.set()
        for t in threads:
            t.join(30)

    assert resp.status_code == 200, resp.text
    report = resp.json()
    assert report["applied"] is True and report["complete"] is True, report
    assert report["removed"] == 40 and report["failed"] == []
    assert report["destroyed"]["versions"] >= 40, report["destroyed"]
    assert _present(db, notes) == set()
    assert _present(db, [draft, elsewhere]) == {draft, elsewhere}

    assert errors == [], errors[:3]
    assert written and _present(db, written) == set(written)
    assert read and all(read)


def test_one_artifact_is_erased_alone(node):
    db, client = node
    shelf = _container(db, "Shelf")
    gone, kept = _create(db, shelf, "gone", NOTE), _create(db, shelf, "kept", NOTE)

    report = client.post("/system/erasure", params={"artifact_id": gone, "apply": "true"}).json()
    assert report["removed"] == 1 and report["complete"] is True
    assert _present(db, [gone, kept]) == {kept}


def test_a_container_and_a_linked_member_are_refused_with_why(node):
    db, client = node
    shelf = _container(db, "Shelf")
    inner = _container(db, "Inner")

    report = client.post("/system/erasure", params={"artifact_id": inner, "apply": "true"}).json()
    assert report["total"] == 0 and [r["id"] for r in report["refused"]] == [inner]
    assert "container" in report["refused"][0]["reason"]
    assert _present(db, [inner, shelf]) == {inner, shelf}


@pytest.mark.parametrize("params", [{}, {"collection_id": "c"}, {"content_type": NOTE},
                                    {"artifact_id": "a", "collection_id": "c",
                                     "content_type": NOTE}])
def test_a_scope_that_is_not_one_of_the_two_shapes_is_refused(node, params):
    db, client = node
    assert client.post("/system/erasure", params=params).status_code == 400


def test_a_non_admin_is_refused(node, monkeypatch):
    db, client = node
    monkeypatch.setattr(dependencies, "is_platform_admin", lambda *a, **k: False)
    assert client.post("/system/erasure", params={"artifact_id": "a"}).status_code == 403
