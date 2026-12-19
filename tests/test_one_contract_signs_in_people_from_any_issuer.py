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
from fastapi import HTTPException
from httpx import AsyncClient
from jose import jwt

from mantle import config
from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.main import app
from mantle.routers import grants_router
from mantle.services import dependencies, oidc
from mantle.services.dependencies import check_access, get_auth, get_store_db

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
    actor. Its scopes name what it may do: here, read."""
    hosted_pem, _, _ = issuers
    status = await _call(client, _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-ann",
                                        email="ann@example.test", email_verified=True,
                                        act={"sub": "wlp-agent-7"}, scope="agience:read"))
    assert status != 401
    ann = str(uuid.uuid5(oidc._USER_NS, f"{HOSTED}\nemail:ann@example.test"))
    assert [(a.user_id, a.principal_type, a.actor) for a in signed_in] == [(ann, "user", "wlp-agent-7")]


# A grant names a person by the name their issuer gives them: an address, for an issuer that names
# people by email, or a subject. The node turns it into the id that person's own sign-in derives
# (`oidc.OidcVerifier.person_id`, which the verifier calls too), so it asks no identity service and
# the grant reaches someone who has never signed in (B-9026).

CONTAINER, MEMO = "col-plans", "memo-plans"


def _store(tmp_path, owner):
    db = lattice_api.LatticeDatabase(str(tmp_path / "share.db"), origin="node-a")
    lattice_api.create_artifact(db, Artifact(id=CONTAINER, collection_id="", name="plans",
                                             content="", created_by=owner))
    lattice_api.create_artifact(db, Artifact(id=MEMO, root_id=MEMO, collection_id=CONTAINER,
                                             name="memo", content="", created_by=owner,
                                             modified_by=owner))
    lattice_api.add_artifact_to_collection(db, CONTAINER, MEMO)
    return db


def _reads(store, auth) -> bool:
    try:
        check_access(auth, MEMO, "read", store)
        return True
    except HTTPException:
        return False


@pytest.mark.usefixtures("content_keys")
@pytest.mark.asyncio
async def test_a_person_granted_by_email_before_they_ever_signed_in_reads_it_at_sign_in(
        client, issuers, no_identity_service, signed_in, tmp_path):
    hosted_pem, _, _ = issuers
    ann = _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-ann",
                 email="ann@example.test", email_verified=True)
    assert await _call(client, ann) != 401
    owner = signed_in[-1]
    store = _store(tmp_path, owner.user_id)

    # Ann shares with Bea by the address her issuer knows her by; Bea has never signed in.
    bea_id = grants_router._issued_person(HOSTED, "Bea@Example.test")
    lattice_api.create_grant(store, Grant(id="g-bea", resource_id=CONTAINER, grantee_type="user",
                                          grantee_id=bea_id, granted_by=owner.user_id,
                                          can_read=True, state="active"))

    bea = _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-bea",
                 email="bea@example.test", email_verified=True)
    assert await _call(client, bea) != 401
    assert signed_in[-1].user_id == bea_id, "the grant names the id Bea's sign-in derives"
    assert _reads(store, signed_in[-1])

    cy = _token(hosted_pem, HOSTED, AUDIENCE, "hosted-1", sub="00u-cy",
                email="cy@example.test", email_verified=True)
    assert await _call(client, cy) != 401
    assert not _reads(store, signed_in[-1]), "no one else reaches it"


@pytest.mark.asyncio
async def test_a_subject_issuer_s_person_is_named_by_their_subject(client, issuers, signed_in):
    _, generic_pem, _ = issuers
    assert await _call(client, _token(generic_pem, GENERIC, AUDIENCE, "generic-1", sub="dan")) != 401
    assert grants_router._issued_person(GENERIC, "dan") == signed_in[-1].user_id


def test_a_grant_refuses_an_issuer_this_node_does_not_trust_or_a_name_that_is_none_is_refused(issuers):
    for issuer, name in (("https://unknown.test", "bea@example.test"), (HOSTED, "not-an-address"),
                         (HOSTED, " ")):
        with pytest.raises(HTTPException) as e:
            grants_router._issued_person(issuer, name)
        assert e.value.status_code == 400
