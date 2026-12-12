"""A caller reads its own ids: `GET /credentials/whoami` and the MCP tool `whoami` answer the principal
it acts as, that principal's kind and its user id.

A grant key authenticates as its own principal, but nothing answered that id to the key itself, so
a client holding one (the Board's, which writes the claimant's principal into a ticket's holder
field) could not learn what to write. A key acts for no person: its whoami names the key's own id
and no user id. A person's token names its user id. Nothing but the caller's own ids is answered.

The key here is minted on a real store and resolved by `resolve_auth`, as every request resolves it.
"""
from __future__ import annotations

import pytest

from mantle.routers import credentials_router, mcp_router
from mantle.services import grant_key_service
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext, resolve_auth

from .test_there_is_no_promotion_state import USER, real_node

COLLECTION = "application/vnd.agience.collection+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _key(db):
    with acting_as(USER, principal_type="user"):
        log = ws.create_container(db, USER, content_type=COLLECTION, name="Operations log").id
        grant, raw = grant_key_service.mint(db, user_id=USER, name="agent", resource_id=log,
                                            role="editor")
    return grant, resolve_auth(raw, db)


async def test_a_grant_key_s_whoami_is_its_own_id_and_no_user(db):
    grant, key = _key(db)
    got = await credentials_router.whoami(auth=key)
    assert got == {"principal_id": grant.id, "principal_type": "grant_key", "user_id": None}
    assert got["principal_id"] != USER, "a key is never its issuer"


async def test_a_person_s_whoami_is_their_user_id():
    person = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    assert await credentials_router.whoami(auth=person) == {
        "principal_id": USER, "principal_type": "user", "user_id": USER}


async def test_the_mcp_tool_answers_the_same_as_the_route(db):
    _, key = _key(db)
    person = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    for auth in (key, person):
        assert await mcp_router._call_tool("whoami", {}, auth=auth, store_db=db, request=None) \
            == await credentials_router.whoami(auth=auth)
    assert "whoami" in {t["name"] for t in mcp_router.TOOLS}


def test_an_agent_session_may_read_its_whoami():
    from mantle.services.dependencies import AGENT_ROUTES
    assert any(m == "GET" and rx.match("/credentials/whoami") for m, rx in AGENT_ROUTES)
