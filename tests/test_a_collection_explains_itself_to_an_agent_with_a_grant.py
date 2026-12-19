"""A collection explains itself to any agent with a grant (architecture section 58).

A collection names its instructions artifact in its context's ``instructions``, so a read of the
collection leads to it. Every agent is told at ``initialize`` to read a collection's instructions
before acting in it, and a token that reaches one collection is handed that collection's
instructions there, read as the token, so it starts already told.
"""
from __future__ import annotations

import json
import os

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db import lattice_api as la
from mantle.main import app
from mantle.routers.mcp_router import INSTRUCTIONS, SCOPED_INSTRUCTIONS
from mantle.services.dependencies import AGENT_SCOPE, AuthContext, get_auth, get_store_db

ANN = "user-ann"
COLLECTION = "application/vnd.agience.collection+json"
HOW = "File one request per artifact: what it is for, who asks, and what done looks like."


@pytest.fixture
def core(tmp_path, monkeypatch):
    secret = os.urandom(32)
    made = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", made)
    # A real, empty node store: the collection is the core's, which this store never held.
    lattice = la.LatticeDatabase(str(tmp_path / "lattice.db"), origin="t")
    monkeypatch.setitem(app.dependency_overrides, get_store_db, lambda: lattice)
    yield made
    made.store.close()


def _as(**over) -> None:
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=ANN, principal_type="user", user_id=ANN, **over)


def _key(*reach) -> None:
    """A Key held to ``reach``, acting for Ann (`artifact_tokens.auth_of`)."""
    _as(scope=AGENT_SCOPE, job_reach=tuple(reach), reach_actions=frozenset({"read", "add"}),
        token_artifact="key-1")


async def _rpc(client, method: str, **params) -> dict:
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method,
                                        "params": params})
    body = r.json()
    assert "error" not in body and not body["result"].get("isError"), body
    return body["result"]


async def _call(client, tool: str, **arguments) -> dict:
    return (await _rpc(client, "tools/call", name=tool, arguments=arguments))["structuredContent"]


async def _intake(client) -> tuple:
    _as()
    intake = (await _call(client, "create_artifact", name="Requests", content_type=COLLECTION))["id"]
    how = (await _call(client, "create_artifact", container_id=intake, name="How to ask",
                       content=HOW))["id"]
    await _call(client, "update_artifact", artifact_id=intake,
                context={"title": "Requests", "instructions": how})
    return intake, how


def test_every_agent_is_told_to_read_a_collection_s_instructions_first():
    assert "`instructions`" in INSTRUCTIONS and "before acting in the collection" in INSTRUCTIONS


@pytest.mark.anyio
async def test_a_read_of_the_collection_names_its_instructions(client, core):
    intake, how = await _intake(client)
    ctx = (await _call(client, "get_artifact", artifact_id=intake))["context"]
    assert (json.loads(ctx) if isinstance(ctx, str) else ctx)["instructions"] == how


@pytest.mark.anyio
async def test_a_token_that_reaches_one_collection_starts_told(client, core):
    intake, _ = await _intake(client)
    _key(intake)
    said = (await _rpc(client, "initialize"))["instructions"]
    assert said == f"{INSTRUCTIONS}\n\n{SCOPED_INSTRUCTIONS}\n{HOW}"


@pytest.mark.anyio
async def test_a_person_s_own_token_and_a_wider_one_get_the_general_instructions(client, core):
    intake, _ = await _intake(client)
    other = (await _call(client, "create_artifact", name="Other", content_type=COLLECTION))["id"]
    assert (await _rpc(client, "initialize"))["instructions"] == INSTRUCTIONS
    _key(intake, other)
    assert (await _rpc(client, "initialize"))["instructions"] == INSTRUCTIONS


@pytest.mark.anyio
async def test_the_instructions_field_names_only_one_of_the_collection_s_own_members(client, core):
    intake, how = await _intake(client)
    elsewhere = (await _call(client, "create_artifact", name="Elsewhere", content="not a member"))["id"]
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "update_artifact", "arguments": {
                                            "artifact_id": intake,
                                            "context": {"title": "Requests", "instructions": elsewhere}}}})
    assert "one of its own members" in json.dumps(r.json())
    ctx = (await _call(client, "get_artifact", artifact_id=intake))["context"]
    assert (json.loads(ctx) if isinstance(ctx, str) else ctx)["instructions"] == how


def _grant(resource: str, state: str = "active", **can) -> dict:
    from mantle.entities.grant import Grant
    return Grant(id="g-bob", resource_id=resource, grantee_type="user", grantee_id="user-bob",
                 granted_by=ANN, effect="allow", state=state,
                 **{f"can_{a}": a in can.get("actions", ()) for a in
                    ("create", "read", "update", "delete", "evict", "invoke", "add", "share",
                     "admin")}).to_dict()


@pytest.mark.anyio
async def test_an_add_only_grant_reads_the_instructions_alone_until_it_is_revoked(client, core):
    from mantle.core import grants
    from mantle.core.service import NotFound
    intake, how = await _intake(client)
    other = (await _call(client, "create_artifact", container_id=intake, name="A request",
                         content="someone else's"))["id"]
    grants.mirror(_grant(intake, actions=("add",)))
    bob = core.session("user-bob")
    assert bob.read(how)["content"] == HOW
    for hidden in (intake, other):
        with pytest.raises(NotFound):
            bob.read(hidden)
    grants.mirror(_grant(intake, state="revoked", actions=("add",)))
    with pytest.raises(NotFound):
        core.session("user-bob").read(how)


@pytest.mark.anyio
async def test_a_key_that_may_only_add_starts_told_and_reads_nothing_else(client, core):
    intake, _ = await _intake(client)
    other = (await _call(client, "create_artifact", container_id=intake, name="A request",
                         content="someone else's"))["id"]
    _as(scope=AGENT_SCOPE, job_reach=(intake,), reach_actions=frozenset({"add"}),
        token_artifact="key-2")
    said = (await _rpc(client, "initialize"))["instructions"]
    assert said.endswith(HOW)
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "get_artifact",
                                                   "arguments": {"artifact_id": other}}})
    assert "someone else's" not in json.dumps(r.json())
