"""An MCP tool keeps every bound its schema declares, before any handler runs.

A list tool hands its page straight to what answers it (the core, for `list_artifacts`,
`get_children` and `list_links`), so a limit of 100000 would read and decrypt the whole cone in one
call and a negative offset would slice from the end. One check reads the bounds the TOOLS schemas
declare, for every tool, and refuses a call that breaks one with INVALID_PARAMS.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mantle.main import app
from mantle.routers import mcp_router
from mantle.services.dependencies import AuthContext, get_auth

INVALID_PARAMS = -32602


def _call(name, arguments):
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}}


@pytest.fixture(autouse=True)
def _signed_in(monkeypatch):
    from mantle.core import router as core_router
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id="u-1", principal_type="user", user_id="u-1")
    monkeypatch.setattr(core_router, "_core", MagicMock())


def _core_call(**kw):
    """The core's answer to a tool, replaced by a recorder."""
    return patch("mantle.core.artifacts.call", new=MagicMock(**kw))


REFUSED = [
    ("list_artifacts", {"limit": 100000}),
    ("list_artifacts", {"limit": 0}),
    ("list_artifacts", {"offset": -1}),
    ("list_artifacts", {"limit": "lots"}),
    ("list_artifacts", {"limit": True}),
    ("get_children", {"artifact_id": "a-1", "limit": 5000}),
    ("get_children", {"artifact_id": "a-1", "offset": -5}),
    ("get_children", {"artifact_id": "a-1", "state": "gone"}),
    ("list_links", {"artifact_id": "a-1", "limit": 1001}),
    ("list_links", {"artifact_id": "a-1", "offset": -1}),
    ("list_links", {"artifact_id": "a-1", "direction": "sideways"}),
    ("list_links", {"artifact_id": "a-1", "relationship": "no spaces allowed"}),
    ("list_links", {"artifact_id": "a-1", "relationship": 7}),
]


@pytest.mark.anyio
@pytest.mark.parametrize("name,arguments", REFUSED)
async def test_a_call_past_a_declared_bound_is_refused_before_the_handler(client, name, arguments):
    with _core_call() as handler:
        body = (await client.post("/mcp", json=_call(name, arguments))).json()
    assert body.get("error", {}).get("code") == INVALID_PARAMS, body
    key = next(k for k in arguments if k != "artifact_id")
    assert key in body["error"]["message"], "the argument out of bounds is not named"
    handler.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("name,arguments", [
    ("list_artifacts", {"limit": 1000, "offset": 0}),
    ("list_artifacts", {"limit": "25"}),
    ("list_links", {"artifact_id": "a-1", "relationship": "*", "direction": "in", "limit": 1}),
    ("list_links", {"artifact_id": "a-1", "relationship": "cites"}),
])
async def test_a_call_inside_the_bounds_reaches_the_handler(client, name, arguments):
    with _core_call(return_value={"items": []}) as handler:
        body = (await client.post("/mcp", json=_call(name, arguments))).json()
    assert "error" not in body, body
    handler.assert_called_once()
    assert handler.call_args.args[1:] == (name, arguments)


def test_every_bound_a_tool_schema_declares_is_one_the_check_reads():
    """A schema keyword the check does not read would tell the agent a limit the node never keeps."""
    seen = set()
    for tool in mcp_router.TOOLS:
        for prop in (tool.get("inputSchema") or {}).get("properties", {}).values():
            seen |= {k for k in prop if k in {"minimum", "maximum", "exclusiveMinimum",
                                              "exclusiveMaximum", "enum", "pattern", "minLength",
                                              "maxLength", "minItems", "maxItems", "multipleOf",
                                              "const", "format"}}
    assert seen <= set(mcp_router._BOUNDS), sorted(seen - set(mcp_router._BOUNDS))
