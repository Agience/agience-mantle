"""The platform mail seed asks for the persona's Read on each of its secrets and grants it nothing.

A grant to a persona is made by an Admin in their Origin session, so the seed files one grant
request per secret (`grant_requests_router`), once while none waits, and the operator approves it.
Runs the provisioner on a real store.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as la
from mantle.services.acting_principal import ForwardedCredential, acting_as
from mantle.services.dependencies import AuthContext
from mantle.services.seed_provisioning import platform_email as pe

from .test_there_is_no_promotion_state import real_node

OPERATOR = "u-operator"
IRIS = "agience-server-iris"


@pytest.fixture
def db(tmp_path, monkeypatch):
    store = real_node(tmp_path, monkeypatch)
    for k, v in {"EMAIL_PROVIDER": "gmail", "GMAIL_OAUTH_CLIENT_ID": "cid",
                 "GMAIL_OAUTH_CLIENT_SECRET": "csecret", "GMAIL_OAUTH_REFRESH_TOKEN": "rtoken",
                 "PLATFORM_EMAIL_ADDRESS": "connect@example.com"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(pe, "_operator_id", lambda _db: OPERATOR)
    monkeypatch.setattr("mantle.services.peer_signing.get_system_principal_id", lambda: "")
    assert pe.ensure_platform_email_sender(store) is True
    return store


def _secrets():
    ids = pe.platform_mail_ids()
    return [ids["client_secret"], ids["refresh_token"]]


def _requests(db, resource):
    return [g for g in la.get_grants_for_collection(db, resource)
            if g.grantee_id == IRIS and g.state == "requested"]


def test_the_mail_seed_asks_once_for_the_personas_read_on_each_secret(db):
    assert pe.ensure_platform_email_sender(db) is True
    for secret in _secrets():
        (req,) = _requests(db, secret)
        assert (req.can_read, req.can_invoke, req.can_admin) == (True, False, False)
        assert not la.get_active_grants_for_principal_resource(db, grantee_id=IRIS,
                                                               resource_id=secret)


def test_an_approved_request_makes_the_personas_read_active(db):
    from mantle.routers import grant_requests_router as gr
    operator = AuthContext(principal_id=OPERATOR, principal_type="user", user_id=OPERATOR)
    for secret in _secrets():
        (req,) = _requests(db, secret)
        with acting_as(OPERATOR, principal_type="user", credential=ForwardedCredential("op")):
            assert gr._answer(db, operator, req.id, approve=True).state == "active"
    assert pe.ensure_platform_email_sender(db) is True
    for secret in _secrets():
        assert not _requests(db, secret)
        (g,) = la.get_active_grants_for_principal_resource(db, grantee_id=IRIS, resource_id=secret)
        assert (g.can_read, g.can_invoke, g.can_admin) == (True, False, False)
