"""An agent's provider token reaches only the actions its scopes name, and never more than the person
in ``sub`` holds (B-7064: the token carried the person's full reach, the agent in ``act.sub`` only
recorded). A scope names one action: ``agience:read``, ``agience:update`` and so on. A token whose
scopes name no read reaches nothing, and is refused at sign-in.
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from mantle import config
from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import dependencies, oidc
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext, check_access, get_auth
from mantle.services import workspace_service as ws

from .test_one_contract_signs_in_people_from_any_issuer import AUDIENCE, _pair, _token
from .test_there_is_no_promotion_state import USER, real_node

ISSUER = "https://agents-idp.test/oauth2/default"
WRITES = ("create", "update", "delete")


def _agent(user, *actions):
    return AuthContext(principal_id=user, principal_type="user", user_id=user, actor="agent-7",
                       scope_actions=frozenset(actions))


@pytest.fixture
def issuer(monkeypatch):
    pem, jwk = _pair("agents-1")
    trusted = [{"issuer": ISSUER, "audience": AUDIENCE, "jwks": {"keys": [jwk]}}]
    monkeypatch.setenv("AGIENCE_TRUSTED_ISSUERS", json.dumps(trusted))
    monkeypatch.setattr(config, "TRUSTED_ISSUERS", trusted)
    oidc.reset_oidc_verifier()
    yield pem
    oidc.reset_oidc_verifier()


def _signed_in(pem, **claims):
    return dependencies.resolve_auth(_token(pem, ISSUER, AUDIENCE, "agents-1", sub="ann", **claims),
                                     MagicMock())


def test_sign_in_reads_an_agent_token_s_scopes(issuer):
    agent = _signed_in(issuer, act={"sub": "agent-7"}, scope="openid agience:read agience:update other:x")
    assert agent.actor == "agent-7" and agent.scope_actions == frozenset({"read", "update"})
    listed = _signed_in(issuer, act={"sub": "agent-7"}, scp=["agience:read"])
    assert listed.scope_actions == frozenset({"read"})
    person = _signed_in(issuer, scope="openid")
    assert person.actor is None and person.scope_actions is None, "a person's own token is not an agent's"


def test_an_agent_token_whose_scopes_name_no_read_reaches_nothing(issuer):
    for scope in ("openid profile", "agience:update", ""):
        with pytest.raises(HTTPException) as refused:
            _signed_in(issuer, act={"sub": "agent-7"}, scope=scope)
        assert refused.value.status_code == 401 and "agience:read" in refused.value.detail


def test_on_the_current_store_a_read_scope_reads_and_writes_nothing(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        box = ws.create_container(db, USER, content_type="application/vnd.agience.collection+json",
                                  name="Notes").id
        note = ws.create_workspace_artifact(db, USER, box, context=json.dumps({"title": "N"}),
                                            content="text").id
    person = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    reader = _agent(USER, "read")
    with acting_as(USER, principal_type="user"):
        for action in WRITES:
            check_access(person, note if action != "create" else box, action, db)
        check_access(reader, note, "read", db)
        for action in WRITES:
            with pytest.raises(HTTPException) as refused:
                check_access(reader, note if action != "create" else box, action, db)
            assert refused.value.status_code == 404
        with pytest.raises(HTTPException):
            check_access(_agent(USER), note, "read", db)


@pytest.fixture
def core_world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    who = {"auth": AuthContext(principal_id="ann", principal_type="user", user_id="ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    with TestClient(app) as client:
        yield client, who
    core.store.close()


def test_on_the_core_a_read_scope_reads_and_writes_nothing(core_world):
    client, who = core_world
    box = client.post("/core/nodes", json={"context": {"title": "Notes"}}).json()["id"]
    note = client.post("/core/nodes", json={"parent": box, "context": {"title": "N"}}).json()["id"]

    who["auth"] = _agent("ann", "read")
    assert client.get(f"/core/nodes/{note}").json()["context"]["title"] == "N"
    assert [m["id"] for m in client.get(f"/core/nodes/{box}/children").json()["items"]] == [note]
    assert client.post("/core/nodes", json={"parent": box, "context": {"title": "x"}}).status_code == 404
    assert client.put(f"/core/nodes/{note}", json={"context": {"title": "changed"}}).status_code == 404
    assert client.delete(f"/core/nodes/{note}").status_code == 404

    who["auth"] = _agent("ann")
    assert client.get(f"/core/nodes/{note}").status_code == 404, "scopes that name nothing reach nothing"

    who["auth"] = AuthContext(principal_id="ann", principal_type="user", user_id="ann")
    assert client.get(f"/core/nodes/{note}").json()["context"]["title"] == "N", "nothing was written"
