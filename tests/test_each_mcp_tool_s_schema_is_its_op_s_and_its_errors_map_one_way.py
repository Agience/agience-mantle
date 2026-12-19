"""Each MCP tool's `inputSchema` is derived from its op's parameters, and an op's error reaches
the caller through one map (Pharos design/components.md, 'One MCP standard for every component').

A tool's parameters are declared once: the core's model for a tool the core answers
(`core.artifacts.ARGS`), else the route's own request model with the route's path parameters
beside it. `tools/list` serves the schema `api.tool_args.input_schema` derives from each, so a
field added to the route's body is an input of its tool. `core.artifacts.refusal` turns an op's
error into the status and message its route answers, for every tool, and `initialize` names the
release that serves `/openapi.json`, so the tool list is versioned with the API.
"""
from __future__ import annotations

import ast
import inspect
import os
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from mantle.api.tool_args import input_schema
from mantle.core import artifacts as core_artifacts
from mantle.core.service import NoStream, NotFound, Stale, StreamFinal
from mantle.routers import artifacts_router, grants_router, mcp_router
from mantle.search.field_filters import QueryFilterError


def _rpc(method, params=None):
    return {"jsonrpc": "2.0", "id": 1, "method": method, **({"params": params} if params else {})}


async def _tool(client, name, arguments):
    body = (await client.post("/mcp", json=_rpc("tools/call", {"name": name,
                                                               "arguments": arguments}))).json()
    return body["result"]


def test_every_tool_s_input_schema_is_the_one_derived_from_its_op():
    names = [t["name"] for t in mcp_router.TOOLS]
    assert set(mcp_router.ARGS) == set(names), "every tool, and only a tool, names its op's model"
    for t in mcp_router.TOOLS:
        assert t["inputSchema"] == input_schema(mcp_router.ARGS[t["name"]]), t["name"]
    for name in core_artifacts.TOOLS:
        assert mcp_router.ARGS[name] is core_artifacts.ARGS[name], name


def test_no_tool_writes_its_schema_by_hand():
    tree = ast.parse(inspect.getsource(mcp_router))
    tools = next(n for n in tree.body if isinstance(n, ast.AnnAssign)
                 and getattr(n.target, "id", "") == "TOOLS")
    keys = {k.value for d in tools.value.elts for k in d.keys if isinstance(k, ast.Constant)}
    assert "inputSchema" not in keys


def test_a_tool_on_a_route_takes_the_route_s_own_request_model():
    """A field the route's body takes is an input of its tool, with no copy to keep in step."""
    for name, body in (("issue_grant", grants_router.CreateGrantRequest),
                       ("settle_claim", artifacts_router.QueueSettle),
                       ("settle_fork", artifacts_router.SettleForkRequest)):
        assert issubclass(mcp_router.ARGS[name], body), name
        declared = set(mcp_router._TOOLS_BY_NAME[name]["inputSchema"]["properties"])
        assert set(body.model_fields) <= declared, (name, set(body.model_fields) - declared)
    assert mcp_router.ARGS["issue_grant"] is grants_router.CreateGrantRequest


def test_an_input_schema_reads_an_optional_field_as_its_own_type():
    from typing import Any, Dict, Optional
    from pydantic import Field
    from mantle.api.tool_args import ToolArgs

    class Probe(ToolArgs):
        need: str
        maybe: Optional[int] = Field(None, ge=1, description="d")
        anything: Any = None
        ctx: Optional[Dict[str, Any]] = None
    assert input_schema(Probe) == {
        "type": "object", "required": ["need"], "additionalProperties": False,
        "properties": {"need": {"type": "string"},
                       "maybe": {"type": "integer", "minimum": 1, "description": "d"},
                       "anything": {}, "ctx": {"type": "object"}}}


@pytest.mark.parametrize("raised,status", [
    (NotFound("x"), 404), (Stale("7"), 412), (StreamFinal(), 409), (NoStream(), 409),
    (QueryFilterError("no such operator"), 400), (ValueError("not a relationship"), 422),
    (HTTPException(403, "not yours"), 403),
])
def test_the_one_map_answers_each_op_error_as_its_route_does(raised, status):
    assert core_artifacts.refusal(raised).status_code == status


def test_a_fault_is_not_a_refusal():
    assert core_artifacts.refusal(RuntimeError("store unavailable")) is None
    assert core_artifacts.refusal(KeyError("artifact_id")) is None


@pytest.fixture
def core(tmp_path, monkeypatch):
    from mantle.core import router as core_router
    from mantle.core.service import Core
    from mantle.core.store import Store
    secret = os.urandom(32)
    made = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", made)
    yield made
    made.store.close()


@pytest.mark.anyio
async def test_one_error_of_each_op_kind_reaches_the_mcp_caller_through_the_map(client, core):
    me = core.session("user-123")
    note = me.create(content_type="text/markdown", context={"title": "n"}, content="a")["id"]
    log = me.create(content_type="text/plain", context={"title": "log"})["id"]

    missing = await _tool(client, "get_artifact", {"artifact_id": "no-such-note"})
    assert missing["isError"] and missing["content"][0]["text"] == "404: not found"

    stale = await _tool(client, "update_artifact", {"artifact_id": note, "content": "b",
                                                    "if_match": '"not-the-version"'})
    assert stale["isError"] and stale["content"][0]["text"].startswith("412: ")
    assert "Current version:" in stale["content"][0]["text"]

    never = await _tool(client, "append_to_artifact", {"artifact_id": log, "finalise": True})
    assert never["isError"] and never["content"][0]["text"].startswith("409: ")
    await _tool(client, "append_to_artifact", {"artifact_id": log, "text": "x", "finalise": True})
    final = await _tool(client, "append_to_artifact", {"artifact_id": log, "text": "y"})
    assert final["content"][0]["text"] == "409: the artifact is finalised; it takes no appends"

    async def _refused(*_a, **_k):
        raise HTTPException(403, "you may not revoke that grant")
    with patch("mantle.routers.grants_router.grant_revoke", side_effect=_refused):
        route = await _tool(client, "revoke_grant", {"grant_id": "g-1"})
    assert route["isError"] and route["content"][0]["text"] == "403: you may not revoke that grant"

    with patch("mantle.core.artifacts._call", side_effect=ValueError("not a relationship")):
        bad = await _tool(client, "get_artifact", {"artifact_id": note})
    assert bad["content"][0]["text"] == "422: not a relationship"


@pytest.mark.anyio
async def test_the_tool_list_is_versioned_with_the_openapi_schema(client):
    init = (await client.post("/mcp", json=_rpc("initialize", {}))).json()["result"]
    schema = (await client.get("/openapi.json")).json()
    assert init["serverInfo"]["version"] == schema["info"]["version"]
