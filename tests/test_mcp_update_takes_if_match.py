"""Over MCP, a read names its version and an update can write only over that version.

MCP carries no headers, so `get_artifact` and `update_artifact` return the entity tag as `version`,
and `update_artifact` takes it back as `if_match`. Of two writers holding one version exactly one
wins, and the loser's tool error names the current version so it can re-read.
"""
from __future__ import annotations

import json
import os

import pytest
from starlette.requests import Request

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.routers import mcp_router
from mantle.services.dependencies import AuthContext

USER = "user-writer"


@pytest.fixture
def note(tmp_path, monkeypatch):
    """A note of `USER`'s on a core of its own, and its version."""
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    made = core.session(USER).create(content_type="text/markdown", context={"title": "n"},
                                      content="first")
    yield made["id"], f'"{made["version"]}"', core
    core.store.close()


def _request():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/mcp"})


async def _tool(name, **arguments):
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": name, "arguments": arguments}}
    auth = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    out = await mcp_router._dispatch(msg, auth=auth, store_db=None, request=_request())
    assert "error" not in out, out
    return out["result"]


def _body(result):
    assert not result.get("isError"), result
    return result.get("structuredContent") or json.loads(result["content"][0]["text"])


async def test_the_read_names_its_version_and_one_writer_at_it_wins(note):
    aid, tag, core = note
    read = _body(await _tool("get_artifact", artifact_id=aid))
    assert read["version"] == tag
    won = _body(await _tool("update_artifact", artifact_id=aid, if_match=tag, content="a"))
    assert won["version"] != tag
    lost = await _tool("update_artifact", artifact_id=aid, if_match=tag, content="b")
    assert lost["isError"]
    text = lost["content"][0]["text"]
    assert text.startswith("412: The artifact changed") and text.endswith(
        "Current version: " + won["version"])
    current = lost["structuredContent"]["current"]
    assert (current["content"], current["version"]) == ("a", won["version"]), (
        "the loser is shown the winner")
    assert core.session(USER).read(aid)["content"] == "a", "the loser wrote nothing"


async def test_without_if_match_the_update_writes_over_any_version(note):
    aid, tag, core = note
    out = _body(await _tool("update_artifact", artifact_id=aid, content="c"))
    assert out["version"] != tag
    assert core.session(USER).read(aid)["content"] == "c"
