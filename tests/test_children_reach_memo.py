"""A role key's children read shares the request's edge reads: the reach walk reads a node's
inbound edges once per pass over the page, as the grant walk does, not once per action."""
from __future__ import annotations

import json
import os
import time

from fastapi.responses import Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AGENT_SCOPE, JOB_REACH_ACTIONS, AuthContext

from .test_there_is_no_promotion_state import USER, real_node

# BOARD_N=2300 BOARD_LIVE=240 runs the Board's real size.
N = int(os.environ.get("BOARD_N", "30"))
LIVE = int(os.environ.get("BOARD_LIVE", "10"))
TICKET = "application/json"
# The page is read in four passes (authorize, two membership reads, allowed actions), each reading
# a member's inbound edges once.
PASSES = 4


def _owner():
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER)


def _role_key(board):
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER, scope=AGENT_SCOPE,
                       job_reach=(board,), reach_actions=JOB_REACH_ACTIONS)


def _req():
    return Request({"type": "http", "method": "GET", "headers": [], "path": "/", "query_string": b""})


async def test_role_key_children_read_reads_each_node_edges_once_per_pass(tmp_path, monkeypatch,
                                                                          capsys):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        space = ws.create_container(db, USER, content_type="application/vnd.agience.workspace+json",
                                    name="Agency").id
        board = (await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_owner(), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=space, content_type="application/vnd.agience.collection+json",
                name="Board")))["id"]
        for i in range(N):
            await artifacts.create_artifact(
                request=_req(), response=Response(), auth=_owner(), store_db=db,
                body=artifacts.CreateArtifactRequest(
                    container_id=board, content="x" * 80,
                    context=json.dumps({"title": "ticket %d" % i}),
                    content_type=TICKET if i < LIVE else "text/markdown"))

        async def read():
            return await artifacts.list_children(board, _req(), TICKET, None, "live", 1000, 0, None,
                                                 store_db=db, auth=_role_key(board))

        await read()  # warm
        t = time.perf_counter()
        await read()
        once = time.perf_counter() - t

        reads = []
        real = db.graph.edges_of

        def counted(node, *a, **k):
            reads.append(str(node))
            return real(node, *a, **k)

        monkeypatch.setattr(db.graph, "edges_of", counted)
        page = await read()

    with capsys.disabled():
        print("\nrole key read of %d/%d: %.2fs, %d edge reads" % (LIVE, N, once, len(reads)))
    assert len(page["items"]) == LIVE
    assert len(reads) <= PASSES * LIVE + 1, len(reads)
