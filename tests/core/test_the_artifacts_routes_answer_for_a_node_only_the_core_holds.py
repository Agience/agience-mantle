"""The `/artifacts` routes answer for a node only the core holds.

The web makes artifacts on the core; the persona servers read and write them through `/artifacts`
(Iris's MCP server, Lumen's workflow and its runs). Each route answers from the core, as the
caller, when the current store has no such artifact (B-7072, B-7071, B-7073).
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.routers import artifacts_router
from mantle.services.dependencies import AuthContext, get_auth, get_store_db

WORKSPACE = "application/vnd.agience.workspace+json"


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    monkeypatch.setattr(artifacts_router, "_find_artifact", lambda db, aid: None)
    who = {"id": "ann"}
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=who["id"], principal_type="user", user_id=who["id"])
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    desk = core.session("ann").create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    yield desk, who
    app.dependency_overrides.pop(get_store_db, None)
    core.store.close()


@pytest.mark.asyncio
async def test_a_persona_reads_writes_and_lists_in_a_core_workspace(client, world):
    desk, _ = world
    got = await client.get(f"/artifacts/{desk}")
    assert got.status_code == 200, got.text
    assert got.json()["name"] == "Desk" and got.json()["child_count"] == 0

    made = await client.post("/artifacts", json={
        "container_id": desk, "content_type": "text/markdown", "name": "Runs",
        "context": json.dumps({"kind": "runs"})})
    assert made.status_code in (200, 201), made.text
    runs = made.json()["id"]
    assert json.loads(made.json()["context"]) == {"kind": "runs", "title": "Runs"}

    listed = await client.get(f"/artifacts/{desk}/children")
    assert [i["id"] for i in listed.json()["items"]] == [runs]

    renamed = await client.patch(f"/artifacts/{runs}", json={"name": "Run log"})
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "Run log"

    access = await client.get("/grants/my-access", params={"resource_id": desk,
                                                            "action": "update"})
    assert access.json()["allowed"] is True


@pytest.mark.asyncio
async def test_an_artifact_names_the_workspace_it_was_made_in(client, world):
    """Lumen makes a workflow's Runs collection where the workflow is (B-7071), so a read names it."""
    desk, _ = world
    flow = (await client.post("/artifacts", json={
        "container_id": desk, "content_type": "application/vnd.agience.workflow+json",
        "name": "Flow"})).json()["id"]
    assert (await client.get(f"/artifacts/{flow}")).json()["collection_id"] == desk
    assert (await client.get(f"/artifacts/{desk}")).json()["collection_id"] is None, "a root has none"


@pytest.mark.asyncio
async def test_someone_else_reaches_nothing_there(client, world):
    desk, who = world
    who["id"] = "bob"
    assert (await client.get(f"/artifacts/{desk}")).status_code == 404
    made = await client.post("/artifacts", json={"container_id": desk, "name": "x"})
    assert made.status_code in (403, 404)
    access = await client.get("/grants/my-access", params={"resource_id": desk, "action": "read"})
    assert access.json()["allowed"] is False


@pytest.mark.asyncio
async def test_lumen_reads_a_core_workflow_and_its_links_for_run_now(client, world):
    """Run now asks Lumen what a run reaches before the web offers Continue at Origin; Lumen reads
    the workflow and its links through `/artifacts` on the person's delegation (B-7073)."""
    desk, _ = world
    core = core_router.open_core()
    ann = core.session("ann")
    flow = ann.create(content_type="application/vnd.agience.workflow+json", parent=desk, context={
        "title": "Flow", "run": {"type": "workflow", "steps": [{"operator_id": "op"}]}})["id"]
    runs = ann.create(content_type="application/vnd.agience.collection+json", parent=desk,
                      context={"title": "Runs"})["id"]
    ann.link(flow, "runs", runs)
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="ann", principal_type="user", user_id="ann", actor="agience-server-lumen")
    card = await client.get(f"/artifacts/{flow}")
    assert card.status_code == 200, card.text
    assert json.loads(card.json()["context"])["run"]["type"] == "workflow"
    linked = await client.get(f"/artifacts/{flow}/children", params={"links": "*"})
    assert [(i["relationship"], i["id"]) for i in linked.json()["items"]] == [("runs", runs)]
