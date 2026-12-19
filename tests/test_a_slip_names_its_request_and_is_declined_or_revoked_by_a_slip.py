"""A permission slip names the one request it permits (`does`: the operation and its arguments'
digest) and when it starts (`from`); a decline and a revoke are slips too. A checker refuses a slip
for another request, one not yet started, one carrying a condition it cannot read, and one whose
revoke, signed by the slip's own grantor, it holds, with every slip handed on from it. What is
written while acting on a slip names its digest. Slips that name none of the new fields sign
exactly as before, so a slip signed today still verifies."""
from __future__ import annotations

from datetime import timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle import slip
from mantle.services.acting_principal import acting_as, acting_on_slip
from mantle.services.mint_context import mint

from .test_a_permission_slip_is_checked_offline_from_public_keys import (
    LATER, NOW, RP, SOONER, _public, passkey_sign)

DEPLOY = slip.does("deploy", {"commit": "c4c523ce", "to": "prod"})


@pytest.fixture
def keys():
    out = {who: Ed25519PrivateKey.generate() for who in ("deployment", "crystal", "mallory")}
    out["alice"] = ec.generate_private_key(ec.SECP256R1())
    return out


def _approval(keys, **kw):
    return passkey_sign(slip.make("alice", "deployment", "release-1", ["invoke"], LATER, 1, **kw),
                        keys["alice"])


def test_a_slip_for_one_request_permits_that_request_alone(keys):
    s = _approval(keys, does=DEPLOY)
    assert slip.allows([s], _public(keys), RP, "deployment", "invoke", "release-1", NOW, request=DEPLOY)
    other = slip.does("deploy", {"commit": "ffffffff", "to": "prod"})
    assert not slip.allows([s], _public(keys), RP, "deployment", "invoke", "release-1", NOW, request=other)
    assert not slip.allows([s], _public(keys), RP, "deployment", "invoke", "release-1", NOW)
    child = slip.hand_on(s, keys["deployment"], "crystal")
    assert child["does"] == DEPLOY
    widened = slip.sign({**slip.make("deployment", "crystal", "release-1", ["invoke"], SOONER, 1,
                                     slip.digest(s))}, keys["deployment"])
    with pytest.raises(slip.SlipRefused, match="request"):
        slip.verify([s, widened], _public(keys), RP, NOW)


def test_a_slip_holds_from_its_start(keys):
    s = _approval(keys, from_=SOONER)
    with pytest.raises(slip.SlipRefused, match="starts"):
        slip.verify([s], _public(keys), RP, NOW)
    assert slip.verify([s], _public(keys), RP, NOW + timedelta(hours=1, minutes=1)) == s


def test_a_condition_the_checker_cannot_read_refuses_the_slip(keys):
    s = _approval(keys)
    with pytest.raises(slip.SlipRefused, match="cannot read: near"):
        slip.verify([{**s, "near": "office"}], _public(keys), RP, NOW)


def test_a_slip_signed_without_the_new_fields_signs_as_before(keys):
    s = _approval(keys)
    assert set(s) == set(slip.FIELDS) | {"sig"}
    assert slip.challenge(s) == slip._b64url(__import__("hashlib").sha256(slip._canonical(
        {k: s[k] for k in slip.FIELDS})).digest())


def test_a_decline_permits_nothing_and_names_the_request(keys):
    no = passkey_sign(slip.decline("alice", "deployment", "release-1", DEPLOY, LATER), keys["alice"])
    assert slip.verify([no], _public(keys), RP, NOW)["does"] == DEPLOY
    assert not slip.allows([no], _public(keys), RP, "deployment", "invoke", "release-1", NOW, request=DEPLOY)
    with pytest.raises(slip.SlipRefused):
        slip.make("alice", "deployment", "release-1", (), LATER)
    asked = slip.make("alice", "deployment", "release-1", ["invoke"], LATER, 1)
    assert slip.declining(asked)["does"] == slip.does("sign", {k: asked[k] for k in slip.FIELDS})
    assert slip.declining({**asked, "does": DEPLOY})["does"] == DEPLOY


def test_a_revoke_by_the_grantor_ends_the_slip_and_what_was_handed_on(keys):
    s = _approval(keys)
    child = slip.hand_on(s, keys["deployment"], "crystal")
    end = passkey_sign(slip.revoke(s), keys["alice"])
    assert end["revokes"] == slip.digest(s)
    for chain in ([s], [s, child]):
        with pytest.raises(slip.SlipRefused, match="revoked"):
            slip.verify(chain, _public(keys), RP, NOW, revokes=[end])
    assert not slip.allows([s, child], _public(keys), RP, "crystal", "invoke", "release-1", NOW, revokes=[end])
    # A revoke by anyone else, or one that does not verify, ends nothing.
    not_theirs = slip.sign({**slip.revoke(s), "grantor": "mallory"}, keys["mallory"])
    forged = {**end, "sig": {"webauthn": {**end["sig"]["webauthn"], "signature": "AAAA"}}}
    assert slip.verify([s], _public(keys), RP, NOW, revokes=[not_theirs, forged]) == s
    # The holder ends what it handed on, and only that.
    ends_child = slip.sign(slip.revoke(child), keys["deployment"])
    with pytest.raises(slip.SlipRefused, match="revoked"):
        slip.verify([s, child], _public(keys), RP, NOW, revokes=[ends_child])
    assert slip.verify([s], _public(keys), RP, NOW, revokes=[ends_child]) == s


def test_what_is_written_on_a_slip_names_its_digest(keys):
    s = _approval(keys, does=DEPLOY)
    d = slip.digest(s)
    with acting_as("deployment", principal_type="service"):
        assert "slip" not in mint(artifact_id="a-1", content_type="text/plain")["minted"]
        with acting_on_slip(d):
            assert mint(artifact_id="a-2", content_type="text/plain")["minted"]["slip"] == d
            with acting_as("platform", principal_type="service"):
                assert mint(artifact_id="a-3", content_type="text/plain")["minted"]["slip"] == d
        assert "slip" not in mint(artifact_id="a-4", content_type="text/plain")["minted"]
