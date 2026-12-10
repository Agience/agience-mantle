"""An approval is an artifact whose decision only the node's authority makes (B-7084, B-6616): the move
to approved or declined is guarded by ``signed``, so its ``decision`` field must be a token the
authority signed for this artifact, over the request's digest and the state entered. Anything else
is refused and writes nothing."""
from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mantle import config
from mantle.core import router as core_router
from mantle.core.router import get_core, router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import oidc, type_offers, workflow
from mantle.services.dependencies import AuthContext, get_auth

from ..test_one_contract_signs_in_people_from_any_issuer import AUDIENCE, _pair, _token

APPROVAL = "application/vnd.agience.approval+json"
AUTHORITY = "https://origin.authority.test"
DECIDED = {"guard": {"signed": {"field": "decision", "binds": ["digest", "state"]}}}
FLOW = {
    "field": "state",
    "initial": "asked",
    "states": {"asked": {}, "approved": {"closes": True}, "declined": {"closes": True},
               "withdrawn": {"closes": True}},
    "transitions": [{"from": "asked", "to": "approved", **DECIDED},
                    {"from": "asked", "to": "declined", **DECIDED},
                    {"from": "asked", "to": "withdrawn", **DECIDED}],
}
DIGEST = "sha256:" + "a" * 64


@pytest.fixture
def world(tmp_path, monkeypatch):
    pem, jwk = _pair("authority-1")
    other_pem, _ = _pair("authority-1")
    # The authority signs with Origin's key, read from the authority manifest's origin anchor.
    monkeypatch.setattr(oidc, "_read_authority_manifest",
                        lambda: {"trust_anchors": {"origin": {"jwks": {"keys": [jwk]}}}})
    monkeypatch.setattr(config, "TRUSTED_ISSUERS", [])
    monkeypatch.setattr(config, "AUTHORITY_ISSUER", AUTHORITY)
    oidc.reset_oidc_verifier()
    assert not workflow.validate_workflow(FLOW)
    type_offers.set_definitions({APPROVAL: {"content_type": APPROVAL, "workflow": FLOW}})
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_core] = lambda: core
    app.dependency_overrides[get_auth] = lambda: AuthContext(principal_id="ann", principal_type="user",
                                                             user_id="ann")
    with TestClient(app) as client:
        nid = client.post("/core/nodes", json={"content_type": APPROVAL, "context": {
            "title": "Release 202612.08", "digest": DIGEST}}).json()["id"]
        yield client, nid, pem, other_pem
    core.store.close()
    type_offers.set_definitions({})
    oidc.reset_oidc_verifier()


def _signed(pem, **claims):
    return _token(pem, AUTHORITY, AUDIENCE, "authority-1", **claims)


def _decide(client, nid, state, decision):
    return client.put(f"/core/nodes/{nid}", json={"context": {
        "title": "Release 202612.08", "digest": DIGEST, "state": state, "decision": decision}})


def _state(client, nid):
    return client.get(f"/core/nodes/{nid}").json()["context"]["state"]


def test_the_authority_s_signed_decision_approves_it(world):
    client, nid, pem, _ = world
    assert _state(client, nid) == "asked"
    r = _decide(client, nid, "approved", _signed(pem, artifact=nid, digest=DIGEST, state="approved"))
    assert r.status_code == 200, r.text
    assert _state(client, nid) == "approved"


def test_a_decision_the_authority_did_not_sign_for_this_request_is_refused(world):
    client, nid, pem, other_pem = world
    refused = {
        "no signature": "approved",
        "another key": _signed(other_pem, artifact=nid, digest=DIGEST, state="approved"),
        "another digest": _signed(pem, artifact=nid, digest="sha256:" + "b" * 64, state="approved"),
        "another state": _signed(pem, artifact=nid, digest=DIGEST, state="declined"),
        "another artifact": _signed(pem, artifact="someone-else", digest=DIGEST, state="approved"),
    }
    for why, decision in refused.items():
        r = _decide(client, nid, "approved", decision)
        assert r.status_code >= 400 and "signed" in r.text, (why, r.text)
        assert _state(client, nid) == "asked", why


def test_a_signed_guard_names_its_field(world):
    bad = {**FLOW, "transitions": [{"from": "asked", "to": "approved", "guard": {"signed": {"binds": ["x"]}}}]}
    assert any("guard.signed" in p for p in workflow.validate_workflow(bad))
