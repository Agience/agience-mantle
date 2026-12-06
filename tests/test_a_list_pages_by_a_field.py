"""A queue reads its next item in one call: `/artifacts/visible` (and MCP `list_artifacts`) take
`sort=FIELD` and page by that field, lowest first, then oldest first; `-FIELD` pages highest first,
and an artifact without the field comes last."""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext
from mantle.services import workspace_service as ws

from .test_there_is_no_promotion_state import USER, real_node

CT = "application/vnd.agience.collection+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


async def _visible(db, sort, types=CT):
    from mantle.routers import artifacts_router as artifacts
    with acting_as(USER, principal_type="user"):
        page = await artifacts.list_visible(
            content_type=types, action="read", order="id", sort=sort, limit=100, offset=0,
            auth=AuthContext(principal_id=USER, principal_type="user", user_id=USER), store_db=db)
    return [i["id"] for i in page["items"]]


def _make(db, name, created, priority=None, as_text=False):
    """A collection the user reads, made at created, with its priority in context."""
    with acting_as(USER, principal_type="user"):
        aid = ws.create_container(db, USER, content_type=CT, name=name).id
    doc = db.artifacts.get_artifact(aid)
    ctx = doc.get("context")
    ctx = json.loads(ctx) if isinstance(ctx, str) and ctx else dict(ctx or {})
    if priority is not None:
        ctx["priority"] = priority
    doc["context"] = json.dumps(ctx) if as_text else ctx
    doc["created_time"] = created
    db.artifacts.put_artifact(doc)
    with db.artifacts.db.write() as cur:  # the indexed column, which a put keeps from the insert
        cur.execute("UPDATE vertex SET created_time = ? WHERE id = ?", (created, aid))
    return aid


async def test_items_page_by_priority_then_oldest_first_and_one_without_it_comes_last(db):
    late_p0 = _make(db, "late P0", "2026-12-03T10:00:00Z", 0)
    p2 = _make(db, "P2", "2026-12-01T00:00:00Z", 2, as_text=True)
    early_p0 = _make(db, "early P0", "2026-12-02T00:00:00Z", 0, as_text=True)
    p1 = _make(db, "P1", "2026-12-03T09:00:00Z", 1)
    none = _make(db, "no priority", "2026-11-01T00:00:00Z")
    mine = {late_p0, p2, early_p0, p1, none}
    ids = [i for i in await _visible(db, "priority") if i in mine]
    assert ids == [early_p0, late_p0, p1, p2, none]
    ids = [i for i in await _visible(db, "-priority") if i in mine]
    assert ids == [p2, p1, early_p0, late_p0, none]


async def test_sort_needs_a_type_and_a_plain_field(db):
    with pytest.raises(HTTPException) as untyped:
        await _visible(db, "priority", types=None)
    assert untyped.value.status_code == 400
    with pytest.raises(HTTPException) as odd:
        await _visible(db, "priority') --")
    assert odd.value.status_code == 400
