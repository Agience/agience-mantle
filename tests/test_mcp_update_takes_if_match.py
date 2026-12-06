"""Over MCP, a read names its version and an update can write only over that version.

MCP carries no headers, so `get_artifact` and `update_artifact` return the `ETag` as `version`,
and `update_artifact` takes it back as `if_match`. The check is the REST one
(`test_a_claim_takes_if_match.py`): of two writers holding one version exactly one wins, and the
loser's tool error names the current version so it can re-read.
"""
from __future__ import annotations

from starlette.requests import Request

from mantle.db import lattice_api as store
from mantle.routers import mcp_router
from mantle.services.acting_principal import acting_as

from .test_a_claim_takes_if_match import VICTIM, _auth, _new, _ref, db  # noqa: F401,F811 - `db` is a fixture


def _request():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/mcp"})


async def _tool(store_db, name, **arguments):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": name, "arguments": arguments}}
    with acting_as(VICTIM, principal_type="user"):
        out = await mcp_router._dispatch(msg, auth=_auth(VICTIM, "user"), store_db=store_db, request=_request())
    assert "error" not in out, out
    return out["result"]


def _body(result):
    import json
    assert not result.get("isError"), result
    return result.get("structuredContent") or json.loads(result["content"][0]["text"])


async def test_the_read_names_its_version_and_one_writer_at_it_wins(db):  # noqa: F811
    aid, tag = await _new(db)
    read = _body(await _tool(db, "get_artifact", artifact_id=aid))
    assert read["version"] == tag
    won = _body(await _tool(db, "update_artifact", artifact_id=aid, if_match=tag, content="a"))
    assert won["version"] == store.version_tag(db, aid) != tag
    lost = await _tool(db, "update_artifact", artifact_id=aid, if_match=tag, content="b")
    assert lost["isError"]
    text = lost["content"][0]["text"]
    assert text.startswith("412: The artifact changed") and text.endswith(
        "Current version: " + won["version"])
    assert lost["structuredContent"]["current"]["content_ref"] == _ref("a"), "the loser is shown the winner"
    assert store.version_tag(db, aid) == won["version"], "the loser wrote nothing"


async def test_without_if_match_the_update_writes_as_before(db):  # noqa: F811
    aid, tag = await _new(db)
    out = _body(await _tool(db, "update_artifact", artifact_id=aid, content="c"))
    assert out["version"] != tag
