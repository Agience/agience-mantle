"""A central MCP deployment: a gateway signs for the person, and Mantle's /mcp serves that person.

The gateway is a trusted issuer like any other (`AGIENCE_TRUSTED_ISSUERS`, or a system-owned issuer
artifact): its URL and audience, its keys by discovery. Its token names the person in `sub` and
itself in `act.sub` (RFC 8693), and the actions it may take in its scopes. Over `/mcp`:

- the transport is stateless: each POST is answered on its own, no session id is issued, and
  `GET /mcp` answers 405 because the server opens no stream;
- every tool runs as the person the gateway named, never as the gateway, so the person's own grants
  decide what it reaches, within the actions the token's scopes name;
- each call of a tool the current store answers (`list_grants`, `claim_next`, ...) is recorded as an
  observation whose principal is the person and whose actor is the gateway's client; the tools the
  core answers record none;
- search (`recall`) and link (`list_links`, `remove_links`) tools are offered;
- a token from an issuer Mantle does not trust reaches nothing.

The HTTP request goes through the real auth dependency; the tool dispatch (`_call_tool`) is replaced
by one that records whom it was called for, since the store is not what this file tests.
"""
from __future__ import annotations

import base64
import json
import time
import uuid
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from httpx import ASGITransport, AsyncClient
from jose import jwt

from mantle import config
from mantle.events import observation
from mantle.main import app
from mantle.routers import mcp_router
from mantle.services import oidc
from mantle.services.dependencies import get_auth, get_store_db

GATEWAY = "https://gateway.test/oauth2/default"
AUDIENCE = "api://agience-mantle"
AGENT = "gateway-agent-7"
#: What the gateway's token lets it do for the person (EXTERNAL-ISSUERS.md, Delegation).
SCOPES = "openid agience:read agience:create agience:update agience:delete"


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _keypair(kid: str):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()
    nums = key.public_key().public_numbers()
    jwk = {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
           "n": _b64u(nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")),
           "e": _b64u(nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big"))}
    return priv, jwk


def _token(priv, iss, kid, sub="alice", **extra):
    now = int(time.time())
    claims = {"sub": sub, "iss": iss, "aud": AUDIENCE, "iat": now, "exp": now + 600, **extra}
    return jwt.encode(claims, priv, "RS256", headers={"kid": kid})


class _Answer:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


@pytest.fixture
def gateway(monkeypatch):
    """The gateway as a trusted issuer, its keys served by discovery. Yields its signing key."""
    priv, jwk = _keypair("gw-key-1")

    def _get(url, timeout=None):
        if url == GATEWAY + "/.well-known/openid-configuration":
            return _Answer({"issuer": GATEWAY, "jwks_uri": GATEWAY + "/v1/keys"})
        if url == GATEWAY + "/v1/keys":
            return _Answer({"keys": [jwk]})
        raise AssertionError("unexpected fetch %s" % url)

    monkeypatch.setattr(oidc.httpx, "get", _get)
    raw = json.dumps([{"issuer": GATEWAY, "audience": AUDIENCE}])
    monkeypatch.setenv("AGIENCE_TRUSTED_ISSUERS", raw)
    monkeypatch.setattr(config, "TRUSTED_ISSUERS", json.loads(raw))
    oidc.reset_oidc_verifier()
    yield priv
    oidc.reset_oidc_verifier()


@pytest.fixture
def seen(monkeypatch):
    """Whom each tool ran for, and each observation recorded."""
    got = {"calls": [], "observed": []}

    async def _call_tool(name, args, *, auth, store_db, request):
        got["calls"].append((name, auth.user_id, auth.principal_id, auth.actor))
        return {"items": []}

    monkeypatch.setattr(mcp_router, "_call_tool", _call_tool)
    monkeypatch.setattr(observation, "record_observation", lambda **kw: got["observed"].append(kw))
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    yield got
    app.dependency_overrides.pop(get_store_db, None)


def _person(sub):
    return str(uuid.uuid5(oidc._USER_NS, f"{GATEWAY}\n{sub}"))


def _call(name, args, req_id=1):
    return {"jsonrpc": "2.0", "id": req_id, "method": "tools/call",
            "params": {"name": name, "arguments": args}}


async def _post(token, body):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/mcp", json=body, headers={"Authorization": "Bearer " + token})


@pytest.mark.asyncio
async def test_a_tool_runs_as_the_person_the_gateway_signed_for_and_is_recorded_with_the_gateway(
        gateway, seen):
    token = _token(gateway, GATEWAY, "gw-key-1", act={"sub": AGENT}, scope=SCOPES)
    r = await _post(token, _call("recall", {"query_text": "retry policy"}))
    assert r.status_code == 200, r.text
    assert "result" in r.json(), r.json()
    alice = _person("alice")
    assert seen["calls"] == [("recall", alice, alice, AGENT)], "the person, never the gateway"
    assert seen["observed"] == [], "the core's tools record no observation"
    r = await _post(token, _call("list_grants", {"resource_id": "a-1"}, req_id=2))
    assert "result" in r.json(), r.json()
    assert seen["calls"][-1] == ("list_grants", alice, alice, AGENT)
    [obs] = seen["observed"]
    assert (obs["principal_id"], obs["actor"], obs["tool"]) == (alice, AGENT, "list_grants")


@pytest.mark.asyncio
async def test_each_request_stands_alone_and_no_stream_is_opened(gateway, seen):
    token = _token(gateway, GATEWAY, "gw-key-1", act={"sub": AGENT}, scope=SCOPES)
    for sub in ("alice", "bob"):
        r = await _post(_token(gateway, GATEWAY, "gw-key-1", sub=sub, act={"sub": AGENT},
                               scope=SCOPES),
                        _call("list_links", {"artifact_id": "a-1"}))
        assert r.status_code == 200
        assert not any(h.lower() == "mcp-session-id" for h in r.headers), "no session is issued"
    assert [c[1] for c in seen["calls"]] == [_person("alice"), _person("bob")]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        g = await client.get("/mcp", headers={"Authorization": "Bearer " + token})
    assert g.status_code == 405 and g.headers["allow"] == "POST"


@pytest.mark.asyncio
async def test_search_and_link_tools_are_offered(gateway, seen):
    r = await _post(_token(gateway, GATEWAY, "gw-key-1"),
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {t["name"] for t in r.json()["result"]["tools"]}
    assert {"recall", "list_links", "remove_links", "create_artifact"} <= names


@pytest.mark.asyncio
async def test_a_token_from_an_issuer_mantle_does_not_trust_reaches_nothing(gateway, seen):
    rogue, _ = _keypair("rogue-1")
    r = await _post(_token(rogue, "https://rogue.test", "rogue-1", act={"sub": AGENT}),
                    _call("recall", {"query_text": "x"}))
    assert r.status_code == 401
    assert seen["calls"] == [] and seen["observed"] == []
