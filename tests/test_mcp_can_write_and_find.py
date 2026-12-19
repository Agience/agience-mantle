"""`/mcp` can write and can find — and reaches nothing the person it acts for does not.

A read-only tool surface is not a store. `create_artifact` and `recall` close the loop, and the
whole risk in them is that a WRITE door and a SEARCH door are exactly the two places a second entry
point can reach further than the first. Both answer from the core, as the caller's person held to
what that person reaches. So the claims here are about reach, not about features:

* a create is the caller's own write, filed only where the caller may create;
* a recall finds what the caller wrote, and a refusal reaches the model as a tool result;
* and a recall whose only match is an artifact the caller may not read is indistinguishable from
  one matching nothing, for a signed-in user and for the OAuth client (`mcp_client`) acting for
  one. That is what "MCP does not widen the light cone" has to mean to be worth saying.
"""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import Mask
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.main import app
from mantle.services.dependencies import AuthContext, get_auth

ALICE = "user-alice"
BOB = "user-bob"
#: A word in two titles: Alice's note and Bob's withheld one.
TERM = "obsidianwren"
NOTE = "text/markdown"


def _rpc(method: str, params=None, req_id=1):
    msg = {"jsonrpc": "2.0", "method": method, "id": req_id}
    if params is not None:
        msg["params"] = params
    return msg


def _call(name: str, arguments: dict, req_id=1):
    return _rpc("tools/call", {"name": name, "arguments": arguments}, req_id=req_id)


def _tool(client_response) -> dict:
    """The `result` of a `tools/call`, asserting it was not a PROTOCOL error."""
    body = client_response.json()
    assert "error" not in body, body
    return body["result"]


def _as_user(user_id: str | None) -> None:
    """Rebind `get_auth` for this test. Cleared by conftest's `override_dependencies`."""
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=user_id or "", principal_type="user", user_id=user_id,
    )


#: The OAuth client in the `mcp_client` cases below. A string no grant is keyed by, on purpose:
#: if the light cone were ever resolved from it the recalls would answer emptily for the wrong
#: reason, so `test_the_client_id_is_not_what_carries_the_reach` pins that separately.
MCP_CLIENT_ID = "mcp-client-9f2a"


def _as_mcp_client(user_id: str | None, client_id: str = MCP_CLIENT_ID) -> None:
    """The shape `resolve_auth` builds from Origin's scoped token: the USER is the subject,
    the OAuth client is the actor. See `test_mcp_client_acts_for_its_user.py` for why."""
    app.dependency_overrides[get_auth] = lambda: AuthContext(
        principal_id=user_id or "", principal_type="mcp_client", user_id=user_id,
        actor=client_id,
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A core of its own: Alice's board holding a note titled with `TERM`, and Bob's note titled
    with `TERM`, which Alice does not reach."""
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    alice = core.session(ALICE)
    board = alice.create(content_type=NOTE, context={"title": "Board"})["id"]
    mine = alice.create(content_type=NOTE, context={"title": f"{TERM} minutes"}, parent=board)["id"]
    withheld = core.session(BOB).create(content_type=NOTE,
                                        context={"title": f"{TERM} salaries"})["id"]
    yield core, {"board": board, "mine": mine, "withheld": withheld}
    core.store.close()


# ── the surface ───────────────────────────────────────────────────────────────────────────────
@pytest.mark.anyio
class TestTheToolSurfaceCanWriteAndFind:
    async def _tools(self, client) -> dict:
        r = await client.post("/mcp", json=_rpc("tools/list"))
        return {t["name"]: t for t in r.json()["result"]["tools"]}

    async def test_both_halves_of_the_loop_are_advertised(self, client):
        tools = await self._tools(client)
        assert "create_artifact" in tools, "a client that cannot write has no use for a store"
        assert "search" in tools, "and one that cannot search cannot get back what it wrote"

    async def test_the_schemas_survive_the_wire(self, client):
        """`tools/list` is the only description of these tools a model ever sees."""
        for name in ("create_artifact", "search"):
            schema = (await self._tools(client))[name]["inputSchema"]
            assert schema["type"] == "object"
            assert schema["additionalProperties"] is False
            assert schema["properties"], "a schema with no properties describes nothing"

    async def test_search_takes_a_plain_query_and_says_what_it_does_in_one_sentence(self, client):
        """An agent reads the tool's text and nothing else: one argument to fill, one sentence. The
        query's vector and its space are there for an agent with its own embedder, and optional."""
        search = (await self._tools(client))["search"]
        schema = search["inputSchema"]
        assert set(schema["properties"]) == {"query", "size", "vector", "space_id"}
        assert schema["required"] == ["query"]
        description = search["description"]
        assert description.endswith(".") and description.count(".") == 1, description


# ── a write is the caller's, and a search finds it ────────────────────────────────────────────
@pytest.mark.anyio
class TestTheToolsWriteAndFindAsTheCaller:

    async def test_a_create_is_the_callers_own_and_search_finds_it(self, client, world):
        """A result is ready for an agent's context: the text, its type, the collection it was
        made in, who made it and when it last changed."""
        core, ids = world
        _as_user(ALICE)
        made = _tool(await client.post("/mcp", json=_call(
            "create_artifact", {"container_id": ids["board"], "content_type": NOTE,
                                "name": "quasarfinch plan", "content": "a conversation"})))
        made = made["structuredContent"]
        assert core.session(ALICE).read(made["id"])["content"] == "a conversation"
        found = await _search(client, "quasarfinch")
        assert [r["id"] for r in found["results"]] == [made["id"]]
        result = found["results"][0]
        assert result["text"] == "a conversation" and result["content_type"] == NOTE
        assert result["collection_id"] == ids["board"] and result["created_by"] == ALICE
        assert result["title"] == "quasarfinch plan" and result["modified_time"]

    async def test_the_create_result_carries_every_key_of_the_create_shape(self, client, world):
        from mantle.routers.artifacts_router import ArtifactResponse

        _, ids = world
        _as_user(ALICE)
        made = _tool(await client.post("/mcp", json=_call(
            "create_artifact", {"container_id": ids["board"], "content": "x"})))
        structured = made["structuredContent"]
        assert structured["state"] == "live"
        assert set(ArtifactResponse.model_fields) <= set(structured), (
            sorted(set(ArtifactResponse.model_fields) - set(structured)))

    async def test_a_container_create_needs_create_on_the_container(self, client, world):
        """Bob may not create in Alice's board: the refusal is a 404, as for a board that does not
        exist, and nothing is written."""
        core, ids = world
        _as_user(BOB)
        tool = _tool(await client.post("/mcp", json=_call(
            "create_artifact", {"container_id": ids["board"], "content": "x"})))
        assert tool["isError"] is True and tool["content"][0]["text"].startswith("404")
        page = core.session(ALICE).list(ids["board"], after="", limit=100)
        assert [n["id"] for n in page["items"]] == [ids["mine"]]


# ── a refusal reaches the model as a result ───────────────────────────────────────────────────
@pytest.mark.anyio
class TestARefusalReachesTheModelIntact:
    """An MCP client shows a tool error to the model, and the model is the only reader that can
    act on it."""

    async def test_a_caller_sending_query_text_instead_of_query_is_told_the_name(self, client):
        """The mistake the schema exists to prevent.

        Every tool schema declares `additionalProperties: false`, and `_schema_violation` reads
        the declaration, so the typo is refused up front and named. It is `INVALID_PARAMS` rather
        than a tool error: nothing was invoked, so there is no tool outcome to report. The reply
        names the key that was wrong AND the keys that exist.
        """
        r = await client.post("/mcp", json=_call("search", {"query_text": "budget"}))
        body = r.json()
        assert "error" in body, body
        assert body["error"]["code"] == -32602
        message = body["error"]["message"]
        assert "query_text" in message, "the key the caller got wrong is not named"
        assert "query" in message.replace("query_text", ""), "the key that would work is not named"

    async def test_a_failed_tool_is_still_a_result_and_not_a_protocol_error(self, client, world):
        """A refusal the model can read and adapt to. A JSON-RPC error would read as a broken
        server and hide the reason."""
        _, ids = world
        _as_user(ALICE)
        body = (await client.post("/mcp", json=_call(
            "get_artifact", {"artifact_id": ids["withheld"]}))).json()
        assert "error" not in body and body["result"]["isError"] is True
        assert body["result"]["content"][0]["text"].startswith("404")


# ── THE SECURITY PROPERTY ─────────────────────────────────────────────────────────────────────
async def _search(client, query: str) -> dict:
    tool = _tool(await client.post("/mcp", json=_call("search", {"query": query})))
    assert "isError" not in tool, tool["content"][0]["text"]
    return tool["structuredContent"]


def _same_but_the_echo(a: dict, b: dict) -> bool:
    echoes: set = set()
    return {k: v for k, v in a.items() if k not in echoes} == {
        k: v for k, v in b.items() if k not in echoes}


@pytest.mark.anyio
class TestAToolDoesNotWidenTheLightCone:
    """Bob's note is real, indexed, and carries the query term — and is not in Alice's light cone.
    If a recall whose only match is it differed in ANY observable from one matching nothing, the
    tool would be an oracle for the existence of artifacts outside the light cone."""

    async def test_the_corpus_answers_at_all(self, client, world):
        """Without this every assertion below passes on a tool that returns nothing, ever."""
        _, ids = world
        _as_user(ALICE)
        out = await _search(client, TERM)
        assert [r["id"] for r in out["results"]] == [ids["mine"]]

    async def test_a_match_outside_the_cone_is_indistinguishable_from_no_match(self, client, world):
        _as_user(ALICE)
        withheld = await _search(client, "salaries")
        nothing = await _search(client, "nosuchwordanywhere")
        assert withheld["results"] == [] and withheld["total"] == 0
        assert _same_but_the_echo(withheld, nothing)

    async def test_a_tool_cannot_search_outside_the_callers_light_cone(self, client, world):
        """The same tool, the same corpus, a different principal: the cone is resolved from the
        AuthContext the tool was handed, never from the arguments."""
        _, ids = world
        _as_user(BOB)
        out = await _search(client, TERM)
        assert [r["id"] for r in out["results"]] == [ids["withheld"]]

    async def test_the_withheld_artifact_is_genuinely_in_the_index(self, world):
        """The control: Bob's note is in the same index, not an absent one, so the empty answers
        above are custody and not vacuity."""
        core, ids = world
        assert [n["id"] for n in core.session(BOB).search("salaries")] == [ids["withheld"]]


# ── THE SAME PROPERTY, FOR THE PRINCIPAL THAT ACTUALLY ARRIVES OVER OAUTH ─────────────────────
@pytest.mark.anyio
class TestAnMcpClientDoesNotWidenTheLightCone:
    """`TestAToolDoesNotWidenTheLightCone` again, for an `mcp_client` rather than a `user`.

    The principal that reaches `/mcp` over an OAuth connection is an `mcp_client` — Origin's
    scoped token — and it resolves to the user it acts for (`sub`), with the OAuth client kept only
    as `actor`. That resolution is what decides the cone, so the property is measured under it: an
    `mcp_client` reaches exactly what the user it acts for reaches, no wider and no narrower.
    """

    async def test_it_reaches_exactly_what_the_user_it_acts_for_reaches(self, client, world):
        _, ids = world
        _as_mcp_client(ALICE)
        out = await _search(client, TERM)
        assert [r["id"] for r in out["results"]] == [ids["mine"]]

    async def test_a_match_outside_the_cone_is_indistinguishable_from_no_match(self, client, world):
        _as_mcp_client(ALICE)
        withheld = await _search(client, "salaries")
        nothing = await _search(client, "nosuchwordanywhere")
        assert withheld["results"] == [] and _same_but_the_echo(withheld, nothing)

    async def test_the_subject_is_what_carries_the_reach_not_the_client(self, client, world):
        """The same OAuth client, a different subject: the cone follows `sub`."""
        _, ids = world
        _as_mcp_client(BOB)
        out = await _search(client, TERM)
        assert [r["id"] for r in out["results"]] == [ids["withheld"]]

    async def test_the_client_id_is_not_what_carries_the_reach(self, client, world):
        """A subject that is the client id names no person with a grant, so it reaches nothing."""
        _as_mcp_client(MCP_CLIENT_ID)
        assert (await _search(client, TERM))["results"] == []


# ── own plus shared, less what is denied ──────────────────────────────────────────────────────
#: A word in Alice's own note and in two notes of a collection Bob shares with her.
SHARED_TERM = "cobaltheron"


@pytest.fixture
def shared_world(world):
    """`world`, plus Bob's collection shared with Alice for reading: one note in it she reads,
    and one she is denied by a grant of its own."""
    core, ids = world
    alice, bob = core.session(ALICE), core.session(BOB)
    own = alice.create(content_type=NOTE, context={"title": f"{SHARED_TERM} plan"},
                       parent=ids["board"])["id"]
    shelf = bob.create(content_type=NOTE, context={"title": "Shelf"})["id"]
    shared = bob.create(content_type=NOTE, context={"title": f"{SHARED_TERM} agenda"},
                        parent=shelf)["id"]
    denied = bob.create(content_type=NOTE, context={"title": f"{SHARED_TERM} review"},
                        parent=shelf)["id"]
    core.store.put_grant(GrantRow("share-shelf", ALICE, shelf, Mask.of(("read",)).code, "active"))
    core.store.put_grant(GrantRow("deny-review", ALICE, denied,
                                  Mask.of(("read",), allow=False).code, "active"))
    return core, {"own": own, "shared": shared, "denied": denied}


@pytest.mark.anyio
class TestASearchAnswersOwnPlusSharedLessDenied:
    """The cone over MCP is the person's own work, plus what is shared with them, less what a
    deny takes away: a collection shared for reading lifts its notes into the recall, and a deny
    on one note keeps that note out even though its collection is shared."""

    async def test_own_and_shared_are_found_and_the_denied_note_is_not(self, client, shared_world):
        _, ids = shared_world
        _as_user(ALICE)
        out = await _search(client, SHARED_TERM)
        assert {r["id"] for r in out["results"]} == {ids["own"], ids["shared"]}

    async def test_an_mcp_client_reaches_the_same_set(self, client, shared_world):
        _, ids = shared_world
        _as_mcp_client(ALICE)
        out = await _search(client, SHARED_TERM)
        assert {r["id"] for r in out["results"]} == {ids["own"], ids["shared"]}

    async def test_the_denied_note_is_indistinguishable_from_no_match(self, client, shared_world):
        _as_user(ALICE)
        denied = await _search(client, "review")
        nothing = await _search(client, "nosuchwordanywhere")
        assert denied["results"] == [] and _same_but_the_echo(denied, nothing)

    async def test_the_owner_still_finds_both_shelf_notes(self, client, shared_world):
        """The control: the deny is Alice's, so Bob's own recall is untouched."""
        _, ids = shared_world
        _as_user(BOB)
        out = await _search(client, SHARED_TERM)
        assert {r["id"] for r in out["results"]} == {ids["shared"], ids["denied"]}


# ── an anonymous call is refused ──────────────────────────────────────────────────────────────
@pytest.mark.anyio
class TestAnUnauthenticatedCallIsRefused:

    async def test_search_is_refused(self, client, world):
        _as_user(None)
        tool = _tool(await client.post("/mcp", json=_call("search", {"query": TERM})))
        assert tool["isError"] is True

    async def test_create_is_refused_and_writes_nothing(self, client, world):
        core, ids = world
        _as_user(None)
        tool = _tool(await client.post("/mcp", json=_call(
            "create_artifact", {"content": "x", "name": "anonymousquill"})))
        assert tool["isError"] is True
        assert core.session(ALICE).search("anonymousquill") == []
        assert core.session(BOB).search("anonymousquill") == []
