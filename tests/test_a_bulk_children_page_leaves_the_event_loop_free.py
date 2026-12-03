"""A bulk children page does its per-row work off the event loop.

The event loop serves every request on the process. The bulk lane's give-way (`services.thread_lanes`) reaches only
work in worker threads, so per-row work on a page of up to 1000 rows that ran on the loop held every interactive
request behind it, whatever the lanes did (B-987). An MCP `get_children` names each row, encodes the page, records
the observation and renders the response: each of those runs in a worker thread.
"""
from __future__ import annotations

import json
import threading

from starlette.requests import Request

from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.routers import mcp_router
from mantle.services import new_titles
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import USER, real_node


def _auth():
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER)


def _request(body: bytes):
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/mcp"}, receive)


async def test_a_children_page_over_mcp_does_its_row_work_off_the_loop(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Board").id
        for i in range(3):
            ws.create_workspace_artifact(db, USER, col, context=json.dumps({"title": "t%d" % i}),
                                         content="body %d" % i, content_type="text/markdown")

    loop = threading.get_ident()
    on_loop = []

    def watch(owner, attr):
        fn = getattr(owner, attr)

        def run(*a, **kw):
            if threading.get_ident() == loop:
                on_loop.append(attr)
            return fn(*a, **kw)
        monkeypatch.setattr(owner, attr, run)

    watch(new_titles, "name_as_shown")
    for attr in ("_jsonable", "_observe", "_as_text"):
        watch(mcp_router, attr)
    watch(mcp_router.JSONResponse, "render")

    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "get_children", "arguments": {"artifact_id": col, "limit": 1000}}}
    with acting_as(USER, principal_type="user"):
        resp = await mcp_router.mcp_post(_request(json.dumps(msg).encode()), auth=_auth(), store_db=db)

    out = json.loads(resp.body)["result"]
    assert not out.get("isError"), out
    assert sorted(i["name"] for i in out["structuredContent"]["items"]) == ["t0", "t1", "t2"]
    assert on_loop == [], "ran on the event loop: %s" % sorted(set(on_loop))


def test_a_page_encodes_as_the_whole_would():
    """Encoding `items` one at a time gives the encoding of the whole, key order included."""
    from fastapi.encoders import jsonable_encoder

    page = {"total": None, "items": [{"id": "a", "n": (1, 2)}, {"id": "b"}], "has_more": False}
    assert mcp_router._jsonable(page) == jsonable_encoder(page)
    assert list(mcp_router._jsonable(page)) == ["total", "items", "has_more"]
