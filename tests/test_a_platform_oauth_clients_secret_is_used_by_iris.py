"""A platform OAuth client's secret is released to Iris, on the platform's delegation, for the client.

A person connects a source through the platform's client: Iris reads the client's settings and has
its secret released, sealed to Iris, on the platform's `platform.credential.use` delegation
(`seed_provisioning/platform_oauth`). The release takes the caller's Invoke on the client and its
secret, and Iris's own Read on the secret (`artifacts_router.use_credential`). A grant to a persona
is made by an Admin in their Origin session, so the seed asks for Iris's Read as one grant request
(`grant_requests_router`) and grants nothing; once the operator approves it, the secret is released.

Runs the provisioner on a real store with the real grant check.
"""
from __future__ import annotations

import json

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from mantle.routers import artifacts_router as artifacts
from mantle.services.acting_principal import ForwardedCredential, acting_as
from mantle.services.dependencies import AuthContext
from mantle.services.seed_provisioning import platform_email as pe
from mantle.services.seed_provisioning import platform_oauth as po

from .test_there_is_no_promotion_state import real_node

OPERATOR = "u-operator"
SYSTEM = "u-platform-system"
IRIS_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
TOKEN_URL = "https://oauth.example/token"


def _jwk(key, kid):
    from prism.trust import sealing
    n = key.public_key().public_numbers()

    def b(i):
        return sealing._b64(i.to_bytes((i.bit_length() + 7) // 8, "big"))
    return {"kty": "RSA", "kid": kid, "n": b(n.n), "e": b(n.e)}


class _Manifest:
    def get_jwks(self, name):
        if name == "iris":
            return {"keys": [_jwk(IRIS_KEY, "iris-1")]}
        raise KeyError(name)


class _Origin:
    """Origin's part, which its own tests decide: a verdict for every use Mantle lets through."""

    def use_verdict(self, credential_id, card_id, nonce, *, credential):
        return f"verdict:{credential_id}:{card_id}"


@pytest.fixture
def db(tmp_path, monkeypatch):
    import prism.trust.authority_trust as at
    monkeypatch.setattr(at, "get_authority_manifest", lambda: _Manifest())
    monkeypatch.setattr(artifacts, "_use_verdict_custodian", lambda: _Origin())
    store = real_node(tmp_path, monkeypatch)
    monkeypatch.setenv("PLATFORM_OAUTH_CLIENTS", json.dumps([{
        "provider": "google", "client_id": "cid", "client_secret": "the-client-secret",
        "authorize_url": "https://oauth.example/authorize", "token_url": TOKEN_URL}]))
    monkeypatch.setattr(pe, "_operator_id", lambda _db: OPERATOR)
    monkeypatch.setattr("mantle.services.peer_signing.get_system_principal_id", lambda: SYSTEM)
    assert po.ensure_platform_oauth_clients(store) is True
    return store


def _iris_on_the_platforms_delegation():
    from mantle import config
    return AuthContext(principal_id=SYSTEM, principal_type="user", user_id=SYSTEM,
                       actor="agience-server-iris", actor_signer="iris",
                       authority=config.AUTHORITY_ISSUER)


def _requests(db, resource):
    from mantle.db import lattice_api as la
    return [g for g in la.get_grants_for_collection(db, resource)
            if g.grantee_id == "agience-server-iris" and g.state == "requested"]


def _approve(db, resource):
    from mantle.routers import grant_requests_router as gr
    (req,) = _requests(db, resource)
    operator = AuthContext(principal_id=OPERATOR, principal_type="user", user_id=OPERATOR)
    with acting_as(OPERATOR, principal_type="user", credential=ForwardedCredential("op-token")):
        return gr._answer(db, operator, req.id, approve=True)


async def _use(db, ids):
    with acting_as(SYSTEM, principal_type="user", credential=ForwardedCredential("the-delegation")):
        return await artifacts.use_credential(
            artifact_id=ids["client_secret"], store_db=db, auth=_iris_on_the_platforms_delegation(),
            body=artifacts.CredentialUseRequest(**{"for": ids["authorizer"], "nonce": "n" * 32}))


def test_the_seed_asks_once_for_iriss_read_and_grants_it_nothing(db):
    from mantle.db import lattice_api as la
    (ids,) = po.platform_oauth_ids()
    assert po.ensure_platform_oauth_clients(db) is True
    (req,) = _requests(db, ids["client_secret"])
    assert (req.can_read, req.can_invoke, req.can_update, req.can_admin) == (True, False, False, False)
    assert not la.get_active_grants_for_principal_resource(
        db, grantee_id="agience-server-iris", resource_id=ids["client_secret"])


async def test_connect_says_whose_approval_iriss_read_waits_for(db):
    from fastapi import HTTPException
    (ids,) = po.platform_oauth_ids()
    (req,) = _requests(db, ids["client_secret"])
    with pytest.raises(HTTPException) as refused:
        await _use(db, ids)
    assert refused.value.status_code == 403
    assert "has not approved iris's Read" in refused.value.detail and req.id in refused.value.detail


async def test_iris_has_the_clients_secret_released_once_the_operator_approves(db):
    (ids,) = po.platform_oauth_ids()
    assert _approve(db, ids["client_secret"]).state == "active"
    assert po.ensure_platform_oauth_clients(db) is True
    assert not _requests(db, ids["client_secret"]), "an approved Read is not asked for again"
    out = await _use(db, ids)
    assert out["endpoints"] == [TOKEN_URL]
    from prism.trust import sealing
    opened = json.loads(sealing.open_sealed(out["sealed"], IRIS_KEY, kid="iris-1",
                                            context=ids["client_secret"]).decode())
    assert "the-client-secret" in opened["material"] and opened["endpoints"] == [TOKEN_URL]


async def test_iris_holds_read_on_the_secret_and_nothing_wider(db):
    from mantle.db import lattice_api as la
    (ids,) = po.platform_oauth_ids()
    _approve(db, ids["client_secret"])
    mine = [g for g in la.get_active_grants_for_principal_resource(
        db, grantee_id="agience-server-iris", resource_id=ids["client_secret"])]
    assert [(g.can_read, g.can_invoke, g.can_update, g.can_admin) for g in mine] == [(True, False, False, False)]
    assert not la.get_active_grants_for_principal_resource(
        db, grantee_id="agience-server-iris", resource_id=ids["authorizer"])
