"""The content tier pass gives each stored artifact that still holds its content in its row a
content address, reading and writing each as its maker: two people's artifacts, made before the
write path addressed content, are both addressed in one run with no principal named, and each
still reads back its body. Runs on a real node: real store, real sealing, real grants.
"""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response
from starlette.requests import Request

from mantle.db import backend as store
from mantle.db import doc_boundary
from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext
from mantle.services.system_identity import system_acting_context
from mantle.system.manage_content_tier import address_stored

from .test_there_is_no_promotion_state import OTHER, USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


async def _legacy_note(db, who, body):
    """A note of `who`'s, then put back as a row from before addressing: its content in the row."""
    req = Request({"type": "http", "method": "POST", "headers": [], "path": "/", "query_string": b""})
    auth = AuthContext(principal_id=who, principal_type="user", user_id=who)
    with acting_as(who, principal_type="user"):
        home = ws.create_container(db, who, content_type=WORKSPACE_CT, name="Inbox").id
        made = await artifacts.create_artifact(
            request=req, response=Response(), auth=auth, store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=home, content=body,
                                                 context=json.dumps({"title": "Plan"})))
        doc = dict(db.artifacts.get_artifact(made["id"]))
        doc.pop("content_ref", None)
        doc.pop("content_encrypted", None)
        doc["content"] = body
        doc_boundary.encrypt_artifact_content(doc)
        db.artifacts.put_artifact(doc)
    raw = db.artifacts.get_artifact(made["id"])
    assert (raw.get("content") or "").strip() and not raw.get("content_ref"), "a legacy row"
    return made["id"]


async def test_one_run_addresses_every_maker_s_artifact_as_its_maker(db):
    mine = await _legacy_note(db, USER, "Ship on Friday.")
    theirs = await _legacy_note(db, OTHER, "Review on Monday.")
    with system_acting_context(scope="platform.content-tier"):
        counts = address_stored(db)
    assert (counts["addressed"], counts["denied"], counts["failed"]) == (2, 0, 0), counts
    for who, aid, body in ((USER, mine, "Ship on Friday."), (OTHER, theirs, "Review on Monday.")):
        assert db.artifacts.get_artifact(aid).get("content_ref"), "addressed"
        with acting_as(who, principal_type="user"):
            assert store.get_artifact(db, aid).content == body
    with system_acting_context(scope="platform.content-tier"):
        assert address_stored(db)["todo"] == 0, "a second run finds nothing to do"
