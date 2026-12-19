"""The core runs a type's field rules on its writes (`services.on_create`), so a Key made in the
core issues its token once and the token authenticates (`services.artifact_tokens`): the person
who made the Key, held to its collections and actions. A level stamp and an update's caller stamp
are set by the core, a value the caller supplies for them is not kept, an issued token's hash never
changes, and a rule that takes its value over a named link is refused when no container names
one."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import artifact_tokens, on_create, type_offers
from mantle.services.dependencies import AuthContext, get_auth

KEY = "application/vnd.example.key+json"
NOTE = "application/vnd.example.message+json"
ASK = "application/vnd.example.approval+json"
ITEM = "application/vnd.example.item+json"
RULE = {"stamp": "token", "prefix": "agk_", "hint": "hint", "acts": "agent",
        "reach": "collections", "actions": "actions", "ends": "expires_at", "seals_to": "sealed_to"}

#: The current store, holding none of the core's nodes.
NONE_HERE = NS(artifacts=NS(versions_of=lambda root_id: []))


@pytest.fixture
def world(tmp_path, monkeypatch):
    type_offers.set_definitions({
        KEY: {"content_type": KEY, "fields": {"token_hash": {"on_create": RULE}}},
        NOTE: {"content_type": NOTE, "fields": {"level": {"on_create": {"stamp": "level"}}}},
        ASK: {"content_type": ASK, "fields": {
            "decided_by": {"on_update": {"stamp": "caller", "when": "state"}}}},
        ITEM: {"content_type": ITEM, "fields": {
            "number": {"on_create": {"from_edge": "numbered_by", "key": "key"}}}},
    })
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    who = {"auth": AuthContext(principal_id="ann", principal_type="user", user_id="ann")}
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: who["auth"]
    with TestClient(app) as client:
        yield client, who, core
    core.store.close()
    type_offers.set_definitions({})


def _later(**delta):
    return (datetime.now(timezone.utc) + timedelta(**delta)).isoformat()


def _post(client, content_type, context, parent=None):
    return client.post("/core/nodes", json={"content_type": content_type, "context": context,
                                            "parent": parent})


def _key(client, ws, **over):
    ctx = {"title": "agent key", "agent": "agent-x", "collections": [ws],
           "actions": ["read", "create"], "expires_at": _later(days=1), **over}
    return _post(client, KEY, ctx, parent=ws)


def test_a_key_made_in_the_core_issues_its_token_once_and_it_authenticates(world):
    client, _, core = world
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    r = _key(client, ws, token_hash="forged", hint="xxxx")
    assert r.status_code == 201, r.text
    out = r.json()
    token = out["issued"]["token_hash"]
    assert token.startswith(f"agk_{out['id']}.")
    assert out["context"]["token_hash"] == on_create.token_hash(token)
    assert out["context"]["hint"] == token[-4:]
    assert token not in str(client.get(f"/core/nodes/{out['id']}").json())     # shown once

    auth = artifact_tokens.auth_of(NONE_HERE, token)
    assert auth is not None and auth.user_id == "ann" and auth.actor == "agent-x"
    assert auth.job_reach == (ws,) and auth.reach_actions == {"read", "create"}
    assert auth.token_artifact == out["id"]
    assert artifact_tokens.auth_of(NONE_HERE, token[:-3] + "zzz") is None
    held = NS(artifacts=NS(versions_of=lambda root_id: [{"state": "archived"}]))
    assert artifact_tokens.auth_of(held, token) is None    # the current store's word stands


def test_an_issued_token_s_hash_never_changes_and_a_rename_keeps_it(world):
    client, _, _ = world
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    out = _key(client, ws).json()
    token = out["issued"]["token_hash"]
    ctx = dict(out["context"], token_hash=on_create.token_hash("agk_mine.choose-my-own-secret"))
    assert client.put(f"/core/nodes/{out['id']}", json={"context": ctx}).status_code == 409
    renamed = {k: v for k, v in out["context"].items() if k != "token_hash"}
    r = client.put(f"/core/nodes/{out['id']}", json={"context": dict(renamed, title="renamed")})
    assert r.status_code == 200, r.text
    assert "issued" not in r.json() and artifact_tokens.auth_of(NONE_HERE, token) is not None


def test_only_a_person_s_own_token_issues_a_key(world):
    client, who, core = world
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    who["auth"] = AuthContext(principal_id="ann", principal_type="user", user_id="ann",
                              actor="agent-y")
    r = _key(client, ws)
    assert r.status_code == 403
    assert core.store.children(ws, after="", limit=10) == []


def test_the_core_stamps_the_level_and_the_caller_and_keeps_no_supplied_value(world):
    client, _, _ = world
    note = _post(client, NOTE, {"title": "hi", "level": "agent"}).json()
    assert note["context"]["level"] == "typed"
    ask = _post(client, ASK, {"title": "go?", "state": "open", "decided_by": "mallory"}).json()
    assert "decided_by" not in ask["context"]
    r = client.put(f"/core/nodes/{ask['id']}",
                   json={"context": {"title": "go?", "state": "approved", "decided_by": "mallory"}})
    assert r.json()["context"]["decided_by"] == "ann"


def test_a_rule_over_a_named_link_no_container_names_is_refused_and_nothing_is_written(world):
    client, _, core = world
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    r = _post(client, ITEM, {"title": "an item"}, parent=ws)
    assert r.status_code == 409 and "number" in r.json()["detail"]
    assert core.store.children(ws, after="", limit=10) == []


def test_a_key_made_in_the_core_authenticates_after_a_restart(world, tmp_path, monkeypatch):
    """A Key made on the core still authenticates once the node restarts: a new core on the
    same file and secret, opened as the server opens it."""
    client, _, core = world
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    token = _key(client, ws).json()["issued"]["token_hash"]
    assert artifact_tokens.auth_of(NONE_HERE, token) is not None
    secret = core.secret
    core.store.close()
    again = Core(Store(core.store.path), secret)
    monkeypatch.setattr(core_router, "_core", again)
    auth = artifact_tokens.auth_of(NONE_HERE, token)
    assert auth is not None and auth.user_id == "ann" and auth.actor == "agent-x"
    again.store.close()


# -- a token sealed to a persona: the person hands it to that persona's host unread on the way ----

def _persona_key(monkeypatch):
    import base64

    from cryptography.hazmat.primitives.asymmetric import rsa

    from mantle.services import credential_sealing
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nums = private.public_key().public_numbers()

    def b64(n):
        return base64.urlsafe_b64encode(n.to_bytes((n.bit_length() + 7) // 8, "big")).rstrip(
            b"=").decode()
    jwk = {"kty": "RSA", "kid": "iris-1", "n": b64(nums.n), "e": b64(nums.e)}
    monkeypatch.setattr(credential_sealing, "_jwk", lambda p: jwk if p == "iris" else None)
    return private


def test_a_key_sealed_to_a_persona_answers_its_token_sealed_to_that_persona_alone(
        world, monkeypatch):
    from prism.trust import sealing
    client, _, _ = world
    private = _persona_key(monkeypatch)
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    r = _key(client, ws, sealed_to="iris")
    assert r.status_code == 201, r.text
    out = r.json()
    token, sealed = out["issued"]["token_hash"], out["issued"]["sealed"]["token_hash"]
    assert list(sealed) == ["iris"] and token not in str(sealed)
    opened = sealing.open_sealed(sealed["iris"], private, kid="iris-1", context=out["id"])
    assert opened.decode() == token
    with pytest.raises(sealing.SealError):                  # bound to this key artifact
        sealing.open_sealed(sealed["iris"], private, kid="iris-1", context="another")
    stored = str(client.get(f"/core/nodes/{out['id']}").json())
    assert not [v for v in sealed["iris"].values() if len(str(v)) > 16 and str(v) in stored]


def test_a_key_sealed_to_no_known_persona_is_refused_and_nothing_is_written(world, monkeypatch):
    client, _, core = world
    _persona_key(monkeypatch)
    ws = _post(client, "text/markdown", {"title": "Board"}).json()["id"]
    assert _key(client, ws, sealed_to="mallory").status_code == 422
    assert _key(client, ws, sealed_to="lumen").status_code == 422     # no enrolled key
    assert _key(client, ws).json()["issued"].keys() == {"token_hash"}  # none named, none sealed
