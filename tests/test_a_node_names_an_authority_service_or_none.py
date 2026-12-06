"""A node names an authority service (agience-authority) by setting, or names none.

With none named and no Origin declared, the ledger is off: nothing is sent, nothing calls out, and a
change to reach is written as before. With a service named, the ledger is recorded there: its ledger
and share calls go to the service, signed for it, by the contract they already use with Origin,
while what only Origin answers still goes to Origin.
"""
from __future__ import annotations

import logging

import httpx
import pytest

from mantle import config
from mantle.clients import origin_key_share_client as oc
from mantle.db import reach_journal
from mantle.services import authority_ledger

SERVICE = "http://authority.test"
ORIGIN = "http://origin.test"


@pytest.fixture
def nothing_named(monkeypatch):
    for name in (config.AUTHORITY_SERVICE_SETTING, "ORIGIN_URI", "AUTHORITY_ISSUER",
                 authority_ledger.MODE_SETTING, "MANTLE_MASTER_KEY_CUSTODY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "ORIGIN_URI", config._ORIGIN_URI_PHASE1_DEFAULT)
    monkeypatch.setattr(config, "_AUTHORITY_DECLARED_IN_STORE", False)
    yield
    reach_journal.uninstall()


@pytest.fixture
def no_call_out(monkeypatch):
    calls = []

    def refuse(self, request, **kw):
        calls.append(str(request.url))
        raise AssertionError(f"a node with no authority named called out: {request.url}")

    monkeypatch.setattr(httpx.Client, "send", refuse)
    return calls


def test_with_nothing_named_the_ledger_is_off_and_nothing_calls_out(nothing_named, no_call_out,
                                                                    caplog):
    caplog.set_level(logging.WARNING)
    assert not config.authority_named()
    assert authority_ledger.mode() == "off"
    assert authority_ledger.install() == "off"
    assert authority_ledger.install_for_cli() == "off"
    assert no_call_out == []
    assert not [r for r in caplog.records if r.exc_info or r.levelno >= logging.ERROR]


def test_with_nothing_named_there_is_no_one_to_hold_a_share(nothing_named, no_call_out):
    with pytest.raises(ValueError, match="no Origin is configured"):
        oc.OriginShareCustodian()
    assert no_call_out == []


def test_naming_a_service_records_the_ledger_there(nothing_named, monkeypatch):
    monkeypatch.setenv(config.AUTHORITY_SERVICE_SETTING, SERVICE + "/")
    assert config.authority_service_uri() == SERVICE
    assert config.authority_named()
    assert authority_ledger.mode() == "record"


def _custodian(monkeypatch, seen):
    signed = []
    monkeypatch.setattr(oc.peer_signing, "sign_service_jwt",
                        lambda audience="mantle", ttl_seconds=0, additional_claims=None:
                        signed.append(audience) or f"jwt-for-{audience}")

    def handler(request):
        seen.append((request.url.host, request.headers["authorization"]))
        path = request.url.path
        if path.startswith("/internal/key-shares/") and request.method == "GET":
            return httpx.Response(200, json={"x": 2, "y": "AA==", "kcv": "0" * 32,
                                             "pending": False})
        if path == "/internal/authority/feed":
            return httpx.Response(200, json={"entries": []})
        if path == "/internal/authority/reach":
            return httpx.Response(200, json={"allowed": True})
        if path == "/internal/authority/verify":
            return httpx.Response(200, json={"match": True, "replica": {}})
        if path == "/internal/authority/bootstrap-done":
            return httpx.Response(200, json={"closed": True})
        return httpx.Response(200, json={"outcome": "stored", "seq": 1})

    return oc.OriginShareCustodian(ORIGIN, client=httpx.Client(
        transport=httpx.MockTransport(handler)), authority_uri=SERVICE)


def test_ledger_and_share_calls_go_to_the_named_service_signed_for_it(monkeypatch):
    seen: list = []
    c = _custodian(monkeypatch, seen)
    c.submit_entry({"kind": "edge.remove", "src": "a", "dst": "b"}, credential="person")
    c.put_share("p-1", {"x": 2, "y": "AA==", "kcv": "0" * 32})
    c.get_share("p-1", credential="person")
    c.activate_share("p-1", credential="person")
    c.confirm_entries([1])
    c.ledger_feed(0)
    assert c.verify_reach({"digest": "0" * 64, "grants": 0, "edges": 0})["match"] is True
    c.bootstrap_done("operator-window")
    assert seen == [("authority.test", "Bearer jwt-for-authority")] * 8


def test_what_only_origin_answers_still_goes_to_origin(monkeypatch):
    seen: list = []
    c = _custodian(monkeypatch, seen)
    assert c.reach_verdict("r-1", "read", credential="person") is True
    assert seen == [("origin.test", "Bearer jwt-for-origin")]


def test_with_no_service_named_the_ledger_stays_at_origin(monkeypatch):
    seen: list = []
    monkeypatch.delenv(config.AUTHORITY_SERVICE_SETTING, raising=False)
    signed = []
    monkeypatch.setattr(oc.peer_signing, "sign_service_jwt",
                        lambda audience="mantle", ttl_seconds=0, additional_claims=None:
                        signed.append(audience) or f"jwt-for-{audience}")
    c = oc.OriginShareCustodian(ORIGIN, client=httpx.Client(transport=httpx.MockTransport(
        lambda r: seen.append(r.url.host) or httpx.Response(200, json={"seq": 1}))))
    c.submit_entry({"kind": "edge.remove", "src": "a", "dst": "b"}, credential="person")
    assert seen == ["origin.test"] and signed == ["origin"]


def test_with_a_service_named_its_feed_verifies_under_its_own_anchor(nothing_named, monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from jose import jwk as jose_jwk

    def jwk(kid):
        pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key(
            ).public_bytes(serialization.Encoding.PEM,
                           serialization.PublicFormat.SubjectPublicKeyInfo)
        return {**jose_jwk.construct(pem, "RS256").to_dict(), "kid": kid}

    anchors = {"trust_anchors": {
        "origin": {"jwks": {"keys": [jwk("origin-1")]}},
        authority_ledger.SERVICE_ANCHOR: {"jwks": {"keys": [jwk("authority-1")]}}}}
    monkeypatch.setattr("mantle.services.oidc._read_authority_manifest", lambda: anchors)
    assert set(authority_ledger._origin_keys()) == {"origin-1"}
    monkeypatch.setenv(config.AUTHORITY_SERVICE_SETTING, SERVICE)
    assert set(authority_ledger._origin_keys()) == {"authority-1"}
