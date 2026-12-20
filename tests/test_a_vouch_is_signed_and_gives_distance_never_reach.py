"""A vouch is a person's passkey-signed statement that they know another (architecture section 59).
It verifies offline from the voucher's published keys, as a slip does. It gives trust distance per
reader (1, 2, or unknown), so there is no global score."""
from __future__ import annotations

import pytest

from mantle import vouch
from mantle.slip import SlipRefused

from .test_a_permission_slip_is_checked_offline_from_public_keys import RP, _public, keys, passkey_sign  # noqa: F401


def _signed(v, key, **kw):
    s = passkey_sign({"grantor": v["voucher"]}, key, challenge=vouch.challenge(v), **kw)
    w = s["sig"]["webauthn"]
    return vouch.attach(v, w["credential_id"], w["authenticator_data"], w["client_data_json"], w["signature"])


def _people(keys):  # noqa: F811 (the shared keys fixture)
    """A person's passkey keys by the credential the vouch names; anyone else has none published."""
    def key_of(who, credential):
        if who != "alice":
            raise KeyError(who)
        return _public(keys)(who, credential)
    return key_of


def test_a_vouch_verifies_from_the_voucher_s_passkey_alone(keys):  # noqa: F811
    v = _signed(vouch.make("alice", "person-bob", "met"), keys["alice"])
    assert vouch.verify(v, _people(keys), RP)["person"] == "person-bob"


@pytest.mark.parametrize("change", [{"person": "person-carol"}, {"how": "worked-with"}, {"voucher": "mallory"}])
def test_a_changed_vouch_is_refused(keys, change):  # noqa: F811
    v = _signed(vouch.make("alice", "person-bob", "met"), keys["alice"])
    with pytest.raises(SlipRefused):
        vouch.verify({**v, **change}, _people(keys), RP)


def test_an_unsigned_or_unreadable_vouch_is_refused(keys):  # noqa: F811
    with pytest.raises(SlipRefused):
        vouch.verify(vouch.make("alice", "person-bob", "met"), _people(keys), RP)
    with pytest.raises(SlipRefused):
        vouch.make("alice", "person-bob", "follows them")
    v = _signed(vouch.make("alice", "person-bob", "met"), keys["alice"])
    with pytest.raises(SlipRefused):
        vouch.verify({**v, "grants": ["read"]}, _people(keys), RP)


def test_distance_is_one_step_then_two_then_unknown_and_each_reader_s_own():
    vouched = {"alice": ["bob"], "bob": ["carol"], "carol": ["dave"], "erin": ["alice"]}
    d = vouch.trust_distance
    assert [d("alice", x, vouched) for x in ("alice", "bob", "carol", "dave")] == [0, 1, 2, None]
    assert d("bob", "alice", vouched) is None, "a vouch is one way"
    assert d("erin", "bob", vouched) == 2 and d("erin", "carol", vouched) is None
