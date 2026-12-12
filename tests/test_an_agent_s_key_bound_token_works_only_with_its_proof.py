"""An agent's token bound to its key (`cnf.jkt`, RFC 9449) works only with a fresh DPoP proof from
that key, for this request and this token, used once.

The issuer exchanged the token for the agent (RFC 8693, `act.sub`) and bound it to the agent's key;
the node checks each proof itself (`prism.trust.identity.agent_credentials`) and spends it in the
store's challenge ledger, which every worker shares, so a replayed proof is refused on any worker.
"""
from __future__ import annotations

import base64
import json
import time
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from httpx import AsyncClient
from jose import jwt
from prism.trust.identity.agent_credentials import dpop_proof, jwk_thumbprint, public_jwk

from mantle import config
from mantle.main import app
from mantle.services import dependencies, oidc
from mantle.services.dependencies import get_auth, get_store_db

ISSUER = "https://oidc.test"
AUDIENCE = "api://agience-node"
NODE = "https://node.test"
PATH = "/grants/my-access"


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


@pytest.fixture
def issuer(monkeypatch):
    """A generic issuer the node trusts, found by discovery; the node declares its own address."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    n = key.public_key().public_numbers()
    jwk = {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": "k1",
           "n": _b64u(n.n.to_bytes((n.n.bit_length() + 7) // 8, "big")),
           "e": _b64u(n.e.to_bytes((n.e.bit_length() + 7) // 8, "big"))}

    class _Answer:
        def __init__(self, body):
            self._body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self._body

    def _get(url, timeout=None):
        if url == ISSUER + "/.well-known/openid-configuration":
            return _Answer({"issuer": ISSUER, "jwks_uri": ISSUER + "/jwks"})
        if url == ISSUER + "/jwks":
            return _Answer({"keys": [jwk]})
        raise AssertionError("unexpected fetch %s" % url)

    monkeypatch.setattr(oidc.httpx, "get", _get)
    trusted = [{"issuer": ISSUER, "audience": AUDIENCE}]
    monkeypatch.setenv("AGIENCE_TRUSTED_ISSUERS", json.dumps(trusted))
    monkeypatch.setattr(config, "TRUSTED_ISSUERS", trusted)
    monkeypatch.setenv("MANTLE_URI", NODE)
    oidc.reset_oidc_verifier()
    yield pem
    oidc.reset_oidc_verifier()


@pytest.fixture
def ledger(monkeypatch):
    """The store's challenge ledger: each digest spent once."""
    spent = set()

    def _spend(_store_db, digest, _until):
        if digest in spent:
            return False
        spent.add(digest)
        return True

    monkeypatch.setattr(dependencies, "_spend_challenge", _spend)
    return spent


def _agent_token(pem: str, agent_key) -> str:
    now = int(time.time())
    return jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "iat": now, "exp": now + 600, "sub": "ann",
                       "act": {"sub": "agent-1"}, "scope": "agience:read",
                       "cnf": {"jkt": jwk_thumbprint(public_jwk(agent_key))}},
                      pem, "RS256", headers={"kid": "k1"})


async def _call(client: AsyncClient, token: str, proof: str | None) -> int:
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    headers = {"Authorization": "DPoP " + token}
    if proof:
        headers["DPoP"] = proof
    try:
        r = await client.get(PATH, headers=headers)
    finally:
        app.dependency_overrides.pop(get_store_db, None)
    return r.status_code


@pytest.mark.asyncio
async def test_a_bound_token_with_its_proof_is_taken_and_the_proof_replayed_is_refused(
        client, issuer, ledger):
    agent_key = ec.generate_private_key(ec.SECP256R1())
    token = _agent_token(issuer, agent_key)
    proof = dpop_proof(agent_key, "GET", NODE + PATH, access_token=token)

    assert await _call(client, token, proof) != 401
    assert len(ledger) == 1
    assert await _call(client, token, proof) == 401


@pytest.mark.asyncio
async def test_a_bound_token_without_a_proof_or_with_another_key_s_is_refused(
        client, issuer, ledger):
    agent_key = ec.generate_private_key(ec.SECP256R1())
    token = _agent_token(issuer, agent_key)
    other = ec.generate_private_key(ec.SECP256R1())

    assert await _call(client, token, None) == 401
    assert await _call(client, token, dpop_proof(other, "GET", NODE + PATH, access_token=token)) == 401
    assert await _call(client, token, dpop_proof(agent_key, "GET", NODE + "/elsewhere",
                                                 access_token=token)) == 401


@pytest.mark.asyncio
async def test_a_token_bound_to_no_key_is_taken_as_before(client, issuer, ledger):
    now = int(time.time())
    token = jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "iat": now, "exp": now + 600, "sub": "ann"},
                       issuer, "RS256", headers={"kid": "k1"})
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    try:
        r = await client.get(PATH, headers={"Authorization": "Bearer " + token})
    finally:
        app.dependency_overrides.pop(get_store_db, None)
    assert r.status_code != 401
    assert not ledger
