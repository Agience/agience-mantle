"""A memory an agent saves through Mantle's MCP names the session it came from (B-9221). `initialize`
opens a session and answers its id in `Mcp-Session-Id`; each create and update over MCP keeps that
session and the client as the artifact's `writer`, set by the server: a model cannot write it, and
a later change from another session names that one."""
from __future__ import annotations

import json
import os

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.routers.mcp_router import SESSION_HEADER
from mantle.services.dependencies import AuthContext, get_auth

ANN = "user-ann"


@pytest.fixture
def core(tmp_path, monkeypatch):
    secret = os.urandom(32)
    made = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", made)
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=ANN, principal_type="mcp_client", user_id=ANN, actor="desktop-client")
    yield made
    app.dependency_overrides.pop(get_auth, None)
    made.store.close()


async def _session(client) -> str:
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                   "clientInfo": {"name": "t", "version": "1"}}})
    assert r.status_code == 200 and r.headers.get(SESSION_HEADER), r.headers
    return r.headers[SESSION_HEADER]


async def _call(client, session: str, tool: str, **arguments) -> dict:
    r = await client.post("/mcp", headers={SESSION_HEADER: session},
                          json={"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                "params": {"name": tool, "arguments": arguments}})
    body = r.json()
    assert "error" not in body and not body["result"].get("isError"), body
    return body["result"]["structuredContent"]


def _writer(made: dict) -> dict:
    ctx = made["context"]
    return (json.loads(ctx) if isinstance(ctx, str) else ctx).get("writer")


@pytest.mark.anyio
async def test_each_write_over_mcp_names_its_session_and_client(client, core):
    first, second = await _session(client), await _session(client)
    assert first != second, "each initialize opens its own session"
    made = await _call(client, first, "create_artifact", content="prefers tea",
                       context=json.dumps({"title": "Tea", "writer": {"session": "forged"}}))
    assert _writer(made) == {"via": "mcp", "session": first, "client": "desktop-client"}, \
        "the server sets it, and a context's own writer is dropped"
    again = await _call(client, second, "update_artifact", artifact_id=made["id"], content="prefers green tea")
    assert _writer(again)["session"] == second, "a later change names the session that made it"
