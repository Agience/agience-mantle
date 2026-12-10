"""A local shard signs a person in with an external OIDC issuer's own short-lived token.

The issuer is configured as `AGIENCE_TRUSTED_ISSUERS` names it: its URL and audience only. Its keys
come by discovery (`/.well-known/openid-configuration`, then its `jwks_uri`), the token is signed by
the issuer's key alone, and no key of the node's mints it. The person is the id the issuer's
subject claim derives: `sub` by default, or a verified `email` when the issuer says so.

Each request goes through the real auth dependency over HTTP; the test reads who it resolved.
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


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _keypair_and_jwk(kid: str):
    """The issuer's own signing key, and its public half as a JWK."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                 serialization.NoEncryption()).decode()
    nums = key.public_key().public_numbers()
    jwk = {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
           "n": _b64u(nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")),
           "e": _b64u(nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big"))}
    return priv_pem, jwk


def _token(priv, iss, aud, kid, sub="user-123", **extra):
    """A short-lived token the issuer signs: one hour unless `exp` says otherwise."""
    now = int(time.time())
    claims = {"sub": sub, "iss": iss, "aud": aud, "iat": now, "exp": now + 3600, **extra}
    return jwt.encode(claims, priv, "RS256", headers={"kid": kid})

ISSUER = "https://idp.test/oauth2/default"
AUDIENCE = "api://agience-local"


class _Answer:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


@pytest.fixture
def issuer(monkeypatch):
    """The external issuer: a key pair of its own, served by discovery. Yields `configure`, which
    sets AGIENCE_TRUSTED_ISSUERS' entries and rebuilds the node's verifier."""
    priv, jwk = _keypair_and_jwk("idp-key-1")
    fetched = []

    def _get(url, timeout=None):
        fetched.append(url)
        if url == ISSUER + "/.well-known/openid-configuration":
            return _Answer({"issuer": ISSUER, "jwks_uri": ISSUER + "/v1/keys"})
        if url == ISSUER + "/v1/keys":
            return _Answer({"keys": [jwk]})
        raise AssertionError("unexpected fetch %s" % url)

    monkeypatch.setattr(oidc.httpx, "get", _get)

    def configure(**extra):
        raw = json.dumps([{"issuer": ISSUER, "audience": AUDIENCE, **extra}])
        monkeypatch.setenv("AGIENCE_TRUSTED_ISSUERS", raw)
        monkeypatch.setattr(config, "TRUSTED_ISSUERS", json.loads(raw))
        oidc.reset_oidc_verifier()

    yield priv, configure, fetched
    oidc.reset_oidc_verifier()


@pytest.fixture
def signed_in(monkeypatch):
    """Who each request was resolved as, by the real `resolve_auth`."""
    seen = []
    real = dependencies.resolve_auth

    def _spy(*a, **k):
        auth = real(*a, **k)
        seen.append(auth)
        return auth

    monkeypatch.setattr(dependencies, "resolve_auth", _spy)
    return seen


def _sub_id(sub):
    return str(uuid.uuid5(oidc._USER_NS, f"{ISSUER}\n{sub}"))


async def _call(client: AsyncClient, token: str) -> int:
    """One authenticated request through the real auth dependency; its status."""
    app.dependency_overrides.pop(get_auth, None)
    app.dependency_overrides[get_store_db] = lambda: MagicMock()
    try:
        r = await client.post("/artifacts", headers={"Authorization": "Bearer " + token},
                              json={"container_id": "container-1", "content": "hello",
                                    "content_type": "text/plain"})
    finally:
        app.dependency_overrides.pop(get_store_db, None)
    return r.status_code


@pytest.mark.asyncio
async def test_a_person_signs_in_with_the_issuers_own_token(client, issuer, signed_in):
    priv, configure, fetched = issuer
    configure()
    status = await _call(client, _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-person-1"))
    assert status != 401
    assert [a.user_id for a in signed_in] == [_sub_id("00u-person-1")]
    assert signed_in[0].authority == ISSUER, "the issuer is the person's tenant"
    assert fetched == [ISSUER + "/.well-known/openid-configuration", ISSUER + "/v1/keys"]
    manifest = oidc._read_authority_manifest() or {}
    anchored = [k.get("kid") for a in (manifest.get("trust_anchors") or {}).values()
                for k in ((a or {}).get("jwks") or {}).get("keys", [])]
    assert "idp-key-1" not in anchored, "no key of the node's signed the person's token"


@pytest.mark.asyncio
async def test_a_token_for_another_audience_or_an_expired_one_is_refused(client, issuer, signed_in):
    priv, configure, _ = issuer
    configure()
    assert await _call(client, _token(priv, ISSUER, "another-app", "idp-key-1")) == 401
    assert await _call(client, _token(priv, ISSUER, AUDIENCE, "idp-key-1", exp=1, iat=0)) == 401
    assert signed_in == []


@pytest.mark.asyncio
async def test_an_issuer_can_name_the_person_by_their_verified_email(client, issuer, signed_in):
    priv, configure, _ = issuer
    configure(subject_claim="email")
    first = _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-a",
                   email="Pat@Example.com", email_verified=True)
    again = _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-b",
                   email="pat@example.com", email_verified="true")
    assert await _call(client, first) != 401
    assert await _call(client, again) != 401
    by_email = str(uuid.uuid5(oidc._USER_NS, f"{ISSUER}\nemail:pat@example.com"))
    assert [a.user_id for a in signed_in] == [by_email, by_email], "one person, by address"

    unverified = _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-c", email="pat@example.com")
    assert await _call(client, unverified) == 401, "an unverified address names no one"


@pytest.mark.asyncio
async def test_an_exchanged_token_acts_as_the_person_and_records_the_client(client, issuer, signed_in):
    """RFC 8693 at the issuer: the person's token exchanged for one a client presents on their
    behalf (`sub` the person, `act.sub` the client). Access is the person's, within the actions
    its scopes name; the client is the actor on record."""
    priv, configure, _ = issuer
    configure()
    exchanged = _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-person-1",
                       act={"sub": "0oa-agent-client"}, scope="agience:read agience:update")
    assert await _call(client, exchanged) != 401
    assert signed_in[0].user_id == _sub_id("00u-person-1")
    assert signed_in[0].principal_type == "user"
    assert signed_in[0].actor == "0oa-agent-client"
    assert signed_in[0].scope_actions == frozenset({"read", "update"})
    unscoped = _token(priv, ISSUER, AUDIENCE, "idp-key-1", sub="00u-person-1",
                      act={"sub": "0oa-agent-client"})
    assert await _call(client, unscoped) == 401, "scopes that name no read reach nothing"


def test_the_configured_issuer_stays_trusted_once_the_shard_reads_its_store(issuer, tmp_path):
    """At startup the shard seeds each configured issuer as an issuer artifact, then rebuilds its
    trust from the store, where an issuer stays trusted only while a live artifact names it. On a
    fresh local store the configured issuer survives both steps, with its subject claim."""
    from unittest.mock import patch
    from mantle.db import lattice_api as store
    from mantle.services import issuers
    from mantle.services.system_identity import system_acting_context
    _, configure, _ = issuer
    configure(subject_claim="email")
    db = store.LatticeDatabase(str(tmp_path / "shard.db"), origin="local-shard")
    with patch("mantle.services.peer_signing.get_system_principal_id", return_value="system-1"), \
            system_acting_context(scope="platform.issuer-load"):
        assert issuers.seed_platform_issuer_artifacts(db) == 1
        v = oidc.get_oidc_verifier()
        v.refresh_from_db(db)
    assert v.is_trusted(ISSUER)
    claims = {"iss": ISSUER, "sub": "00u-a", "email": "pat@example.com", "email_verified": True}
    assert v.external_user_id(claims) == str(uuid.uuid5(oidc._USER_NS, f"{ISSUER}\nemail:pat@example.com"))


def test_an_unknown_subject_claim_trusts_nothing(issuer):
    _, configure, _ = issuer
    configure(subject_claim="preferred_username")
    assert not oidc.get_oidc_verifier().is_trusted(ISSUER)
