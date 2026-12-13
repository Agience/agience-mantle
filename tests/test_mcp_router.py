"""`/mcp` — Model Context Protocol over Streamable HTTP.

MCP is a second entry point onto the store, and the failure that matters is not a malformed
JSON-RPC envelope — it is a second door that reaches further than the first. The tools a client
pages, reads and writes with (`core.artifacts.TOOLS`) answer from the core as the caller's person,
held to what that person reaches; every other tool dispatches into the REST handler that owns the
operation, carrying the same `AuthContext`, so the light cone decides once.

The rest of the file pins the protocol edges that clients actually trip on: notifications must get
no response body, a failed tool is a result with `isError` rather than a JSON-RPC error, and the
absent GET stream must refuse rather than hang.
"""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest


def _rpc(method: str, params=None, req_id=1):
    msg = {"jsonrpc": "2.0", "method": method, "id": req_id}
    if params is not None:
        msg["params"] = params
    return msg


# ── protocol handshake ────────────────────────────────────────────────────────────────────────
@pytest.mark.anyio
async def test_initialize_reports_protocol_and_tool_capability(client):
    r = await client.post("/mcp", json=_rpc("initialize"))
    assert r.status_code == 200
    body = r.json()
    assert body["jsonrpc"] == "2.0" and body["id"] == 1
    assert body["result"]["protocolVersion"] == "2025-06-18"
    assert body["result"]["capabilities"]["tools"] == {"listChanged": False}
    assert body["result"]["serverInfo"]["name"] == "agience-mantle"


@pytest.mark.anyio
async def test_tools_list_advertises_schemas(client):
    r = await client.post("/mcp", json=_rpc("tools/list"))
    tools = r.json()["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {"list_artifacts", "get_artifact", "get_children", "create_artifact",
                     "update_artifact", "append_to_artifact", "claim_next", "renew_lease",
                     "release_claim", "settle_claim",
                     "delete_artifact", "list_forks", "settle_fork", "list_links", "remove_links",
                     "search",
                     "whoami", "list_grants", "issue_grant", "revoke_grant"}
    for t in tools:
        assert t["inputSchema"]["type"] == "object"
        # additionalProperties:false is what makes a client's argument typo an error rather than a
        # silently-ignored field that produces a confidently wrong result.
        assert t["inputSchema"]["additionalProperties"] is False


@pytest.mark.anyio
async def test_ping_answers(client):
    r = await client.post("/mcp", json=_rpc("ping"))
    assert r.json()["result"] == {}


@pytest.mark.anyio
async def test_unknown_method_is_a_jsonrpc_error(client):
    r = await client.post("/mcp", json=_rpc("tools/summon"))
    assert r.json()["error"]["code"] == -32601


# ── the rule: one authorization path ──────────────────────────────────────────────────────────
@pytest.fixture
def core(tmp_path, monkeypatch):
    """A core of its own, holding one note of the caller's (`user-123`) and one of another
    person's."""
    from mantle.core import router as core_router
    from mantle.core.service import Core
    from mantle.core.store import Store

    secret = os.urandom(32)
    made = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", made)
    mine = made.session("user-123").create(content_type="text/markdown",
                                           context={"title": "mine"})["id"]
    theirs = made.session("user-456").create(content_type="text/markdown",
                                             context={"title": "theirs"})["id"]
    yield made, mine, theirs
    made.store.close()


@pytest.mark.anyio
async def test_a_core_tool_answers_as_the_callers_person_and_reaches_nothing_further(client, core):
    """The caller's own note is read; another person's is a 404, as a note that does not exist
    is."""
    _, mine, theirs = core
    got = (await client.post("/mcp", json=_rpc(
        "tools/call", {"name": "get_artifact", "arguments": {"artifact_id": mine}}))).json()
    assert got["result"]["structuredContent"]["name"] == "mine"
    for missing in (theirs, "no-such-note"):
        refused = (await client.post("/mcp", json=_rpc(
            "tools/call", {"name": "get_artifact", "arguments": {"artifact_id": missing}}))).json()
        assert refused["result"]["isError"] is True
        assert refused["result"]["content"][0]["text"].startswith("404")


@pytest.mark.anyio
async def test_delete_artifact_erases_the_callers_note_on_the_core(client, core):
    made, mine, _ = core
    r = await client.post("/mcp", json=_rpc(
        "tools/call", {"name": "delete_artifact", "arguments": {"artifact_id": mine}}))
    assert r.json()["result"]["structuredContent"] == {"id": mine, "deleted": True}
    from mantle.core.service import NotFound
    with pytest.raises(NotFound):
        made.session("user-123").read(mine)


@pytest.mark.anyio
async def test_a_tool_on_the_current_store_dispatches_into_the_same_handler_as_rest(client):
    """Patching the handler and asserting it was reached proves the dispatch is real."""
    with patch("mantle.routers.grants_router.list_grants_endpoint") as handler:
        async def _ok(**kwargs):
            return {"items": []}
        handler.side_effect = _ok
        r = await client.post("/mcp", json=_rpc(
            "tools/call", {"name": "list_grants", "arguments": {"resource_id": "art-1"}}))

    assert r.status_code == 200
    assert handler.called, "list_grants did not reach the REST handler"
    assert handler.call_args.kwargs["resource_id"] == "art-1"
    # and the caller's identity was handed through rather than re-derived
    assert handler.call_args.kwargs["auth"].principal_id == "user-123"


@pytest.mark.anyio
async def test_every_tool_reaches_a_handler(client):
    """No tool may be advertised without a handler behind it — the manifest-vs-implementation gap.
    A core tool's branch is in `core.artifacts.call`; every other tool's is in `_call_tool`."""
    from mantle.core import artifacts as core_artifacts
    from mantle.routers import mcp_router as mcp
    import inspect
    on_core = inspect.getsource(core_artifacts.call)
    on_store = inspect.getsource(mcp._call_tool)
    for name in (t["name"] for t in mcp.TOOLS):
        src = on_core if name in core_artifacts.TOOLS else on_store
        assert f'name == "{name}"' in src, f"{name} is advertised but has no dispatch branch"


# ── tool results ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.anyio
async def test_a_failing_tool_is_a_result_with_isError_not_a_protocol_error(client, core):
    """A tool that raises must come back as a result the model can read and adapt to.

    Returning a JSON-RPC error instead hides the reason from the model and reads as a broken
    server rather than a failed call."""
    def _down(*_a, **_k):
        raise RuntimeError("store unavailable")
    with patch("mantle.core.artifacts.call", side_effect=_down):
        r = await client.post("/mcp", json=_rpc(
            "tools/call", {"name": "get_artifact", "arguments": {"artifact_id": "x"}}))

    body = r.json()
    assert "error" not in body, "a failed TOOL must not become a failed RPC"
    assert body["result"]["isError"] is True
    assert "store unavailable" in body["result"]["content"][0]["text"]


@pytest.mark.anyio
async def test_unknown_tool_is_invalid_params(client):
    r = await client.post("/mcp", json=_rpc("tools/call", {"name": "drop_everything"}))
    assert r.json()["error"]["code"] == -32602


@pytest.mark.anyio
async def test_a_missing_required_argument_is_invalid_params(client):
    r = await client.post("/mcp", json=_rpc("tools/call", {"name": "get_artifact",
                                                           "arguments": {}}))
    assert r.json()["error"]["code"] == -32602


# ── notifications and transport edges ─────────────────────────────────────────────────────────
@pytest.mark.anyio
async def test_a_notification_gets_202_and_no_body(client):
    """A notification has no `id`, so the client is not waiting for a reply.
    Answering one is a protocol violation that some clients surface as a hang."""
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert r.status_code == 202
    assert r.content == b""


@pytest.mark.anyio
async def test_a_batch_of_only_notifications_also_gets_202(client):
    r = await client.post("/mcp", json=[
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled"},
    ])
    assert r.status_code == 202
    assert r.content == b""


@pytest.mark.anyio
async def test_a_batch_returns_one_response_per_request(client):
    r = await client.post("/mcp", json=[_rpc("ping", req_id=1), _rpc("tools/list", req_id=2)])
    body = r.json()
    assert isinstance(body, list) and {m["id"] for m in body} == {1, 2}


@pytest.mark.anyio
async def test_get_refuses_rather_than_holding_a_stream_that_never_emits(client):
    """This server originates nothing, so it must say so.

    A 200 with an idle stream leaves the client waiting on a channel that will never carry a
    message — strictly worse than an honest refusal."""
    r = await client.get("/mcp")
    assert r.status_code == 405
    assert r.headers["allow"] == "POST"


@pytest.mark.anyio
async def test_malformed_json_is_a_parse_error(client):
    r = await client.post("/mcp", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == -32700


@pytest.mark.anyio
async def test_a_missing_jsonrpc_version_is_rejected(client):
    r = await client.post("/mcp", json={"method": "ping", "id": 1})
    assert r.json()["error"]["code"] == -32600


# ── the root: one URL, two audiences ──────────────────────────────────────────────────────────
@pytest.mark.anyio
async def test_root_serves_html_to_a_browser(client):
    r = await client.get("/", headers={"accept": "text/html,application/xhtml+xml"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Agience" in r.text and "/mcp" in r.text


@pytest.mark.anyio
async def test_root_serves_json_to_a_client(client):
    r = await client.get("/", headers={"accept": "application/json"})
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["links"]["mcp"] == "/mcp"


@pytest.mark.anyio
async def test_root_defaults_to_json_when_accept_is_absent(client):
    """A caller that states no preference is a machine — curl, a health check, a probe."""
    r = await client.get("/", headers={"accept": ""})
    assert r.headers["content-type"].startswith("application/json")


@pytest.mark.anyio
async def test_root_varies_on_accept(client):
    """Without `Vary: Accept` a cache keyed on URL alone can serve the HTML body to a JSON
    client (or the reverse)."""
    for accept in ("text/html", "application/json"):
        r = await client.get("/", headers={"accept": accept})
        assert "accept" in r.headers.get("vary", "").lower()
