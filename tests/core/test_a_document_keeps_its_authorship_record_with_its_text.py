"""A document's text and its authorship record go in one write and read back together; a later write
of the text alone leaves the record in place, where its hash says it no longer covers the text."""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services.dependencies import AuthContext, get_auth


def test_the_record_is_written_with_the_text_and_kept_across_a_text_update(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="ann", principal_type="user", user_id="ann")
    record = {"record": {"origins": [{"kind": "typed"}], "spans": [[0, 5, 0]]}, "text_hash": "h-first"}
    try:
        with TestClient(app) as client:
            doc = client.post("/core/nodes", json={"context": {"title": "Essay"}, "content": ""}).json()
            r = client.put(f"/core/nodes/{doc['id']}", json={
                "content": "first", "context": {"title": "Essay", "authorship": record}},
                headers={"If-Match": doc["version"]})
            assert r.status_code == 200, r.text
            got = client.get(f"/core/nodes/{doc['id']}").json()
            assert got["content"] == "first" and got["context"]["authorship"] == record
            client.put(f"/core/nodes/{doc['id']}", json={"content": "first, then more"})
            got = client.get(f"/core/nodes/{doc['id']}").json()
            assert got["content"] == "first, then more"
            assert got["context"] == {"title": "Essay", "authorship": record}
    finally:
        core.store.close()
