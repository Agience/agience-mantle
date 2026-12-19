"""A live transcript streams over HTTP inside the request limit, and its writer's searches still
answer. The pace is a meeting's transcript: ten lines a second for two minutes, 1,200 lines. The
writer buffers about a second and sends it as one append of `chunks`, so the stream spends 120
requests of the 600 a minute the limiter gives one client, every line is taken, and a search from
the same client between appends answers each time. One request a line would be refused past the
limit, so the batch is what keeps the stream and the reads apart."""
from __future__ import annotations

import os
from collections import OrderedDict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle import main
from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth

LINES_A_SECOND = 10
SECONDS = 120
LIMIT = 600


@pytest.fixture
def client(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    monkeypatch.setattr(main, "_RL_HITS", OrderedDict())
    monkeypatch.setattr(main, "_RL_MAX", LIMIT)
    app = FastAPI()
    app.middleware("http")(main._rate_limit)
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann",
                                                             principal_type="user", user_id="ann")
    with TestClient(app, client=("203.0.113.9", 40000)) as c:
        yield c
    core.store.close()


def test_a_transcript_sent_a_second_at_a_time_is_all_taken_and_searches_still_answer(client):
    nid = client.post("/core/nodes", json={"context": {"title": "Standup transcript"},
                                           "content_type": "text/plain"}).json()["id"]
    line = 0
    for second in range(SECONDS):
        chunks = [f"line {line + n} said in second {second}" for n in range(LINES_A_SECOND)]
        line += LINES_A_SECOND
        r = client.post(f"/core/nodes/{nid}/segments", json={"chunks": chunks})
        assert r.status_code == 201, (second, r.status_code, r.text)
        assert r.json()["added"] == LINES_A_SECOND
        if second % 30 == 0:
            found = client.get("/core/search", params={"q": f"second {second}"})
            assert found.status_code == 200, (second, found.text)
    word = client.post(f"/core/nodes/{nid}/segments", json={"text": "we close on quetzalcoatl"})
    assert word.status_code == 201
    hits = client.get("/core/search", params={"q": "quetzalcoatl"})
    assert hits.status_code == 200 and [h["id"] for h in hits.json()["items"]] == [nid]
    node = client.get(f"/core/nodes/{nid}").json()
    assert node["stream"]["segments"] == SECONDS * LINES_A_SECOND + 1
    lines = node["content"].split("\n")
    assert lines[0] == "line 0 said in second 0" and lines[-1] == "we close on quetzalcoatl"
    assert client.post(f"/core/nodes/{nid}/finalise").status_code == 200


def test_one_request_a_line_meets_the_limit_and_takes_the_reads_with_it(client):
    nid = client.post("/core/nodes", json={"context": {"title": "Unbatched"},
                                           "content_type": "text/plain"}).json()["id"]
    codes = [client.post(f"/core/nodes/{nid}/segments", json={"text": f"line {n}"}).status_code
             for n in range(LIMIT)]
    assert 429 in codes, "a request a line runs past the window"
    assert client.get("/core/search", params={"q": "line"}).status_code == 429


def test_an_append_with_neither_text_nor_chunks_is_refused(client):
    nid = client.post("/core/nodes", json={"context": {"title": "Empty"},
                                           "content_type": "text/plain"}).json()["id"]
    assert client.post(f"/core/nodes/{nid}/segments", json={}).status_code == 422
