"""One contract signs a person in from any issuer: Origin, a hosted identity service, or a generic
OIDC issuer. Each token goes through the same verifier (`services.oidc`) and the same auth
dependency, and names its person by a claim the node reads itself, so the node asks no identity
service who the caller is.

The hosted issuer is shaped as hosted identity services commonly are: keys inline, the person
named by a verified address, and groups in the token. The generic issuer is found by discovery and
names the person by `sub`.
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
from httpx import AsyncClient
from jose import jwt

from mantle import config
from mantle.main import app
from mantle.services import dependencies, oidc
from mantle.services.dependencies import get_auth, get_store_db

HOSTED = "https://hosted-idp.test/oauth2/default"
GENERIC = "https://oidc.test"
AUDIENCE = "api://agience-node"


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _pair(kid):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    n = key.public_key().public_numbers()
    return pem, {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
                 "n": _b64u(n.n.to_bytes((n.n.bit_length() + 7) // 8, "big")),
                 "e": _b64u(n.e.to_bytes((n.e.bit_length() + 7) // 8, "big"))}


def _token(key, iss, aud, kid, **claims):
    now = int(time.time())
    return jwt.encode({"iss": iss, "aud": aud, "iat": now, "exp": now + 600, **claims}, key,
                      "RS256", headers={"kid": kid})


class _Answer:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


@pytest.fixture
def issuers(monkeypatch):
    """The hosted and generic issuers, configured as `AGIENCE_TRUSTED_ISSUERS` names them."""
    hosted_pem, hosted_jwk = _pair("hosted-1")
    generic_pem, generic_jwk = _pair("generic-1")
    fetched = []

    def _get(url, timeout=None):
        fetched.append(url)
        if url == GENERIC + "/.well-known/openid-configuration":
            return _Answer({"issuer": GENERIC, "jwks_uri": GENERIC + "/jwks"})
        if url == GENERIC + "/jwks":
            return _Answer({"keys": [generic_jwk]})
        raise AssertionError("unexpected fetch %s" % url)

    monkeypatch.setattr(oidc.httpx, "get", _get)
    trusted = [{"issuer": HOSTED, "audience": AUDIENCE, "jwks": {"keys": [hosted_jwk]},
                "subject_claim": "email"},
               {"issuer": GENERIC, "audience": AUDIENCE}]
    monkeypatch.setenv("AGIENCE_TRUSTED_ISSUERS", json.dumps(trusted))
    monkeypatch.setattr(config, "TRUSTED_ISSUERS", trusted)
    oidc.reset_oidc_verifier()
    yield hosted_pem, generic_pem, fetched
    oidc.reset_oidc_verifier()


@pytest.fixture
def no_identity_service(monkeypatch):
    """Any call to an identity service fails the test: the node must not need one."""
    from mantle.services import person_service

    def refuse(*_a, **_k):
        raise AssertionError("the node asked an identity service who the caller is")

    monkeypatch.setattr(person_service, "get_user_by_id", refuse)
    monkeypatch.setattr(dependencies, "get_user_by_id", refuse)


@pytest.fixture
def signed_in(monkeypatch):
    seen = []
    real = dependencies.resolve_auth

    def _spy(*a, **k):
        auth = real(*a, **k)
        seen.append(auth)
        return auth

    monkeypatch.setattr(dependencies, "resolve_auth", _spy)
    return seen


async def _call(client: AsyncClient, token: str) -> int:
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    try:
        r = await client.get("/grants/my-access", headers={"Authorization": "Bearer " + token})
    finally:
        app.dependency_overrides.pop(get_store_db, None)
    return r.status_code


@pytest.mark.asyncio
async def test_origin_a_hosted_issuer_and_a_generic_issuer_sign_in_through_one_contract(
        client, issuers, no_identity_service, signed_in, _test_trust_keys):
    hosted_pem, generic_pem, fetched = issuers
    origin_pem = _test_trust_keys["origin"].private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()).decode()
    person = "22222222-2222-4222-8222-222222222222"
    tokens = [
        _token(origin_pem, config.AUTHORITY_ISSUER, "mantle", "origin-1", sub=person),
        _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-ann",
               email="Ann@Example.test", email_verified=True, groups=["editors"]),
        _token(generic_pem, GENERIC, AUDIENCE, "generic-1", sub="ann"),
    ]
    statuses = [await _call(client, token) for token in tokens]
    assert 401 not in statuses, statuses
    assert [a.user_id for a in signed_in] == [
        person,
        str(uuid.uuid5(oidc._USER_NS, f"{HOSTED}\nemail:ann@example.test")),
        str(uuid.uuid5(oidc._USER_NS, f"{GENERIC}\nann")),
    ]
    assert fetched == [GENERIC + "/.well-known/openid-configuration", GENERIC + "/jwks"]


@pytest.mark.asyncio
async def test_a_token_from_an_issuer_not_configured_is_refused(client, issuers, signed_in):
    stranger, _ = _pair("stranger-1")
    status = await _call(client, _token(stranger, "https://stranger.test", AUDIENCE, "stranger-1",
                                        sub="ann"))
    assert status == 401


@pytest.mark.asyncio
async def test_a_hosted_token_without_a_verified_address_names_no_one(client, issuers, signed_in):
    hosted_pem, _, _ = issuers
    status = await _call(client, _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-ann",
                                        email="ann@example.test", email_verified=False))
    assert status == 401


@pytest.mark.asyncio
async def test_an_agent_s_exchanged_token_acts_for_its_person_through_the_same_contract(
        client, issuers, signed_in):
    """An agent acting for a person presents the token its provider's RFC 8693 exchange issued:
    the person in `sub`, the agent in `act`. The node verifies it as it verifies a sign-in, and
    mints nothing of its own (it signs no delegation): the caller is the person, the agent its
    actor (B-4613). Its scopes name what it may do (B-7064): here, read."""
    hosted_pem, _, _ = issuers
    status = await _call(client, _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-ann",
                                        email="ann@example.test", email_verified=True,
                                        act={"sub": "wlp-agent-7"}, scope="agience:read"))
    assert status != 401
    ann = str(uuid.uuid5(oidc._USER_NS, f"{HOSTED}\nemail:ann@example.test"))
    assert [(a.user_id, a.principal_type, a.actor) for a in signed_in] == [(ann, "user", "wlp-agent-7")]
