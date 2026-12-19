"""A permission slip (`mantle.slip`): a person signs what someone may do, on what and until when,
with their own passkey (a WebAuthn assertion over the slip); whoever acts on it checks the
signature from public keys alone, offline. A holder hands on only a narrower slip, signed by its
own key; a wider one, an ended one, a tampered one, one signed by the wrong key, one for another
site and one the person did not verify are refused. A passkey here is a P-256 key making the
assertion a browser would."""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mantle import slip

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
LATER = (NOW + timedelta(hours=2)).isoformat()
SOONER = (NOW + timedelta(hours=1)).isoformat()


RP = "my.agience.test"


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def passkey_sign(s, key, rp=RP, flags=0x05, challenge=None):
    """What a browser's passkey returns for slip s: the assertion over its challenge."""
    auth = hashlib.sha256(rp.encode()).digest() + bytes([flags]) + (1).to_bytes(4, "big")
    client = json.dumps({"type": "webauthn.get", "challenge": challenge or slip.challenge(s),
                         "origin": "https://" + rp}).encode()
    sig = key.sign(auth + hashlib.sha256(client).digest(), ec.ECDSA(hashes.SHA256()))
    return slip.attach(s, "cred-1", _b64(auth), _b64(client), _b64(sig))


@pytest.fixture
def keys():
    out = {who: Ed25519PrivateKey.generate() for who in ("deployment", "crystal", "mallory")}
    out["alice"] = ec.generate_private_key(ec.SECP256R1())
    return out


def _public(keys):
    """The checker's key lookup: a person's key by the passkey credential the slip names, as
    their Origin publishes it (`slip.published_keys`); a seat's by name alone."""
    def key_of(who, credential):
        if who == "alice":
            pem = keys["alice"].public_key().public_bytes(serialization.Encoding.PEM,
                                                         serialization.PublicFormat.SubjectPublicKeyInfo)
            return slip.published_keys({"keys": [{"credential_id": "cred-1",
                                                  "public_key_pem": pem.decode()}]})[credential]
        assert credential is None
        return keys[who].public_key()
    return key_of


def _johns(keys, actions=("read", "invoke"), uses=3):
    return passkey_sign(slip.make("alice", "deployment", "release-1", actions, LATER, uses), keys["alice"])


def test_a_slip_verifies_from_the_public_key_alone(keys):
    s = _johns(keys)
    assert slip.verify([s], _public(keys), RP, NOW) == s
    assert slip.allows([s], _public(keys), RP, "deployment", "invoke", "release-1", NOW)
    assert not slip.allows([s], _public(keys), RP, "deployment", "delete", "release-1", NOW)
    assert not slip.allows([s], _public(keys), RP, "mallory", "invoke", "release-1", NOW)
    assert not slip.allows([s], _public(keys), RP, "deployment", "invoke", "release-2", NOW)


def test_a_tampered_or_wrongly_signed_slip_is_refused(keys):
    s = _johns(keys)
    with pytest.raises(slip.SlipRefused):
        slip.verify([{**s, "actions": ["admin", "invoke", "read"]}], _public(keys), RP, NOW)
    mallorys = ec.generate_private_key(ec.SECP256R1())
    forged = passkey_sign(slip.make("alice", "mallory", "release-1", ["invoke"], LATER), mallorys)
    with pytest.raises(slip.SlipRefused):
        slip.verify([forged], _public(keys), RP, NOW)


def test_the_person_s_own_slip_is_their_passkey_s_and_for_this_site(keys):
    body = slip.make("alice", "deployment", "release-1", ["invoke"], LATER)
    with pytest.raises(slip.SlipRefused, match="passkey"):
        slip.verify([slip.sign(body, keys["deployment"])], _public(keys), RP, NOW)
    with pytest.raises(slip.SlipRefused, match="not for"):
        slip.verify([passkey_sign(body, keys["alice"], rp="evil.test")], _public(keys), RP, NOW)
    with pytest.raises(slip.SlipRefused, match="present and verified"):
        slip.verify([passkey_sign(body, keys["alice"], flags=0x01)], _public(keys), RP, NOW)
    other = slip.make("alice", "deployment", "release-2", ["invoke"], LATER)
    with pytest.raises(slip.SlipRefused, match="not for this slip"):
        slip.verify([passkey_sign(body, keys["alice"], challenge=slip.challenge(other))],
                    _public(keys), RP, NOW)


def test_an_ended_slip_is_refused(keys):
    s = _johns(keys)
    with pytest.raises(slip.SlipRefused, match="ended"):
        slip.verify([s], _public(keys), RP, NOW + timedelta(hours=3))


def test_a_holder_hands_on_a_narrower_slip(keys):
    s = _johns(keys)
    child = slip.hand_on(s, keys["deployment"], "crystal", actions=["invoke"], until=SOONER, uses=1)
    assert slip.verify([s, child], _public(keys), RP, NOW) == child
    assert slip.allows([s, child], _public(keys), RP, "crystal", "invoke", "release-1", NOW)
    assert not slip.allows([s, child], _public(keys), RP, "crystal", "read", "release-1", NOW)
    assert not slip.allows([child], _public(keys), RP, "crystal", "invoke", "release-1", NOW), \
        "a handed-on slip alone is not the person's approval"


@pytest.mark.parametrize("wider", [
    {"actions": ["invoke", "delete"]},
    {"until": (NOW + timedelta(hours=5)).isoformat()},
    {"uses": 4},
])
def test_a_wider_hand_on_is_refused(keys, wider):
    s = _johns(keys)
    with pytest.raises(slip.SlipRefused):
        slip.hand_on(s, keys["deployment"], "crystal", **wider)
    # Signed by hand, past hand_on's own check: every checker refuses it the same.
    body = {**slip.make("deployment", "crystal", "release-1", ["read", "invoke"], LATER, 3,
                        slip.digest(s)), **wider}
    with pytest.raises(slip.SlipRefused):
        slip.verify([s, slip.sign(body, keys["deployment"])], _public(keys), RP, NOW)


def test_only_the_grantee_hands_on_and_only_from_its_own_parent(keys):
    s = _johns(keys)
    stolen = slip.sign(slip.make("mallory", "crystal", "release-1", ["invoke"], SOONER, 1,
                                 slip.digest(s)), keys["mallory"])
    with pytest.raises(slip.SlipRefused, match="grantee"):
        slip.verify([s, stolen], _public(keys), RP, NOW)
    other = _johns(keys, actions=("read",))
    child = slip.hand_on(other, keys["deployment"], "crystal")
    with pytest.raises(slip.SlipRefused, match="digest"):
        slip.verify([s, child], _public(keys), RP, NOW)
