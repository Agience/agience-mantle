"""An agent keeps what it learns: Mantle's `initialize` instructions tell it to search first, then
save a decision, a fact about the person, a summary or an observation in the person's memory
collection, one artifact per thing, with its source (B-9152).

The practice is the instructions' words carried out with the tools as they are, so the test does
exactly what they say, through `/mcp`: the collection the first client makes is the one a second
client finds, a second mention updates the memory rather than adding one, the memory is found by
search with its source, and a person it is not theirs never sees it.
"""
from __future__ import annotations

import json
import os

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.main import app
from mantle.routers.mcp_router import INSTRUCTIONS
from mantle.services.dependencies import AuthContext, get_auth

ANN, BOB = "user-ann", "user-bob"
COLLECTION = "application/vnd.agience.collection+json"


@pytest.fixture
def core(tmp_path, monkeypatch):
    secret = os.urandom(32)
    made = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", made)
    yield made
    made.store.close()


def _as(user: str, kind: str = "user") -> None:
    """Claude Code signs in as the person; Claude Desktop as an OAuth client acting for them."""
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=user, principal_type=kind, user_id=user,
        actor="desktop-client" if kind == "mcp_client" else None)


async def _call(client, tool: str, **arguments) -> dict:
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": tool, "arguments": arguments}})
    body = r.json()
    assert "error" not in body and not body["result"].get("isError"), body
    return body["result"]["structuredContent"]


def test_the_instructions_say_search_first_and_keep_one_artifact_per_thing():
    said = INSTRUCTIONS.lower()
    assert said.index("search first") < said.index("keep what you learn")
    for words in ('identity: "memory"', COLLECTION, "container_id", "never saves a second copy",
                  "append_to_artifact", "`source`", "keep to this conversation"):
        assert words.lower() in said, words


@pytest.mark.anyio
async def test_the_instructions_reach_the_agent_at_initialize(client, core):
    _as(ANN)
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {}})
    assert r.json()["result"]["instructions"] == INSTRUCTIONS


@pytest.mark.anyio
async def test_a_memory_saved_from_one_client_is_one_artifact_found_from_another(client, core):
    _as(ANN)
    memory = await _call(client, "create_artifact", identity="memory", name="Memory",
                         content_type=COLLECTION)
    first = await _call(client, "create_artifact", container_id=memory["id"],
                        identity="preference:coffee", name="Coffee",
                        content="Ann takes her coffee black.",
                        context=json.dumps({"source": "session:monday"}))

    _as(ANN, "mcp_client")
    again = await _call(client, "create_artifact", identity="memory", name="Memory",
                        content_type=COLLECTION)
    assert again["id"] == memory["id"], "every client finds the one memory collection"
    second = await _call(client, "create_artifact", container_id=memory["id"],
                         identity="preference:coffee", name="Coffee",
                         content="Ann now takes oat milk in her coffee.",
                         context=json.dumps({"source": "session:friday"}))
    assert second["id"] == first["id"], "a second mention updates the memory"

    members = await _call(client, "get_children", artifact_id=memory["id"])
    assert [m["id"] for m in members["items"]] == [first["id"]], "and adds no second copy"
    found = await _call(client, "search", query="oat milk coffee")
    hit = next(h for h in found["results"] if h["id"] == first["id"])
    assert "oat milk" in hit["text"]
    read = await _call(client, "get_artifact", artifact_id=first["id"])
    assert json.loads(read["context"])["source"] == "session:friday", "it names where it came from"

    _as(BOB)
    assert first["id"] not in {h["id"] for h in (await _call(client, "search",
                                                             query="oat milk coffee"))["results"]}
    mine = await _call(client, "create_artifact", identity="memory", name="Memory",
                       content_type=COLLECTION)
    assert mine["id"] != memory["id"], "each person's memory is their own"
