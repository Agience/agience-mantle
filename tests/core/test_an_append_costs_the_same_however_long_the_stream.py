"""An append through `/artifacts` costs the same however long the stream is: the answer is the
segment's number and the stream's count, never the stream read back. A thousand appends to one
core node through the artifacts route open no segment, and take about as long each at the end as at
the start."""
from __future__ import annotations

import os
import time
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.routers import artifacts_router
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

APPENDS = 1000
BLOCK = 100


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    monkeypatch.setattr(core_router, "_core", core)
    monkeypatch.setattr(artifacts_router, "_find_artifact", lambda db, aid: None)
    app = FastAPI()
    app.include_router(artifacts_router.router)
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann",
                                                             principal_type="user", user_id="ann")
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    nid = core.session("ann").create(content_type="text/plain",
                                     context={"title": "Agent log"})["id"]
    with TestClient(app) as client:
        yield client, core, nid
    core.store.close()


def test_the_last_appends_take_about_as_long_as_the_first(world, monkeypatch):
    client, core, nid = world
    opened = []
    seal = type(core.session("ann").seal)
    real = seal.open_segment
    monkeypatch.setattr(seal, "open_segment",
                        lambda self, *a, **kw: opened.append(1) or real(self, *a, **kw))
    took = []
    for n in range(APPENDS):
        started = time.perf_counter()
        r = client.post(f"/artifacts/{nid}/segments", json={"text": f"step {n} done"})
        took.append(time.perf_counter() - started)
        assert r.status_code == 201, r.text
    assert not opened, f"{len(opened)} segments opened by {APPENDS} appends: an append reads none"
    first = sorted(took[:BLOCK])[BLOCK // 2]
    last = sorted(took[-BLOCK:])[BLOCK // 2]
    assert last < first * 2, f"median append {first * 1000:.1f} ms at the start, {last * 1000:.1f} ms at the end"
    body = r.json()
    assert body == {"id": nid, "segment": APPENDS - 1, "added": 1,
                    "stream": {"state": "open", "segments": APPENDS}}
    content = core.session("ann").read(nid)["content"].split("\n")
    assert len(content) == APPENDS and content[-1] == f"step {APPENDS - 1} done"
