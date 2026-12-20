"""Trust distance (architecture section 59) is read per reader from the vouches they can read: 1 for a
person they vouched for, 2 for one vouched for by those, unknown beyond. A vouch names a person, who
reaches the sign-ins the voucher's own joins give them. Only a vouch its voucher's passkey signed
counts, and a vouch never changes any grant or reach."""
from __future__ import annotations

import os

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mantle import vouch
from mantle.attenuation import Mask
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.services import person_share, vouches
from mantle.slip import SlipRefused

from ..test_a_permission_slip_is_checked_offline_from_public_keys import RP, passkey_sign
from .test_a_share_to_a_person_reaches_each_verified_sign_in_and_no_other import COLLECTION, PERSON, _handle, _join


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    yield core
    core.store.close()


@pytest.fixture
def passkeys():
    return {who: ec.generate_private_key(ec.SECP256R1()) for who in ("ann", "bob", "cy")}


def _keys_of(passkeys):
    def keys_of(who):
        pem = passkeys[who].public_key().public_bytes(serialization.Encoding.PEM,
                                                      serialization.PublicFormat.SubjectPublicKeyInfo)
        return {"rp_id": RP, "keys": [{"credential_id": "cred-1", "public_key_pem": pem.decode()}]}
    return keys_of


def _sign(passkeys, voucher, person, how="met"):
    v = vouch.make(voucher, person, how)
    w = passkey_sign({"grantor": voucher}, passkeys[voucher], challenge=vouch.challenge(v))["sig"]["webauthn"]
    return vouch.attach(v, w["credential_id"], w["authenticator_data"], w["client_data_json"], w["signature"])


def _person(session, box, name, sign_in, by):
    p = session.create(content_type=PERSON, parent=box, context={"title": name, "name": name})["id"]
    _join(session, box, _handle(session, box, "sign-in", sign_in, True), p, by)
    return p


def test_distance_is_one_then_two_then_unknown_for_each_reader(world, passkeys):
    core, keys_of = world, _keys_of(passkeys)
    ann, bob = core.session("ann"), core.session("bob")
    anns = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bobs = bob.create(content_type=COLLECTION, context={"title": "People"})["id"]
    vouches.record("ann", anns, _sign(passkeys, "ann", _person(ann, anns, "Bo", "bob", "ann")), keys_of=keys_of)
    vouches.record("bob", bobs, _sign(passkeys, "bob", _person(bob, bobs, "Cy", "cy", "bob"), "worked-with"),
                   keys_of=keys_of)
    core.store.put_grant(GrantRow("g-ann", "ann", bobs, Mask.of(["read"]).code, "active"))  # Bob shares his

    d = vouches.distance
    assert [d("ann", who, keys_of=keys_of) for who in ("ann", "bob", "cy", "dee")] == [0, 1, 2, None]
    assert d("cy", "ann", keys_of=keys_of) is None, "a vouch is one way, read in the reader's own graph"
    assert d("bob", "cy", keys_of=keys_of) == 1


def test_a_vouch_no_passkey_signed_counts_for_nothing(world, passkeys):
    core, keys_of = world, _keys_of(passkeys)
    ann = core.session("ann")
    anns = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = _person(ann, anns, "Bo", "bob", "ann")
    with pytest.raises(SlipRefused):
        vouches.record("ann", anns, vouch.make("ann", bo, "met"), keys_of=keys_of)
    with pytest.raises(SlipRefused):
        vouches.record("ann", anns, _sign(passkeys, "bob", bo), keys_of=keys_of)
    # Written past the service, as any artifact can be: it is read as nothing.
    forged = ann.create(content_type=vouch.VOUCH_CONTENT_TYPE, parent=anns, context={
        "title": "vouch", "asserted_by": "ann", "statement": vouch.make("ann", bo, "met")})["id"]
    ann.link(forged, "to", bo)
    assert vouches.distance("ann", "bob", keys_of=keys_of) is None


def _all_grants(core):
    return sorted(map(tuple, core.store.connect().execute("SELECT * FROM grants").fetchall()))


def test_a_vouch_never_changes_a_grant_or_reach(world, passkeys):
    core, keys_of = world, _keys_of(passkeys)
    ann = core.session("ann")
    anns = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = _person(ann, anns, "Bo", "bob", "ann")
    before = (sorted(core.session("bob").reach.visible([anns, bo])), person_share.signed_in_principals("ann", bo))
    grants = _all_grants(core)
    vouches.record("ann", anns, _sign(passkeys, "ann", bo), keys_of=keys_of)
    assert (sorted(core.session("bob").reach.visible([anns, bo])), person_share.signed_in_principals("ann", bo)) == before
    assert before[0] == [], "the person vouched for still reads nothing of the voucher's"
    assert _all_grants(core) == grants, "no grant is written, changed or removed"


def test_the_routes_record_a_signed_vouch_refuse_another_and_read_distance(world, passkeys, monkeypatch):
    from fastapi import HTTPException

    from mantle.core import router
    core = world
    monkeypatch.setattr(vouches, "_keys", _keys_of(passkeys))
    ann = core.session("ann")
    anns = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = _person(ann, anns, "Bo", "bob", "ann")
    with pytest.raises(HTTPException) as refused:
        router.record_vouch(router.VouchIn(parent=anns, statement=_sign(passkeys, "bob", bo)), s=ann)
    assert refused.value.status_code == 422
    assert router.trust_distance(of="bob", s=ann) == {"of": "bob", "distance": None}
    made = router.record_vouch(router.VouchIn(parent=anns, statement=_sign(passkeys, "ann", bo)), s=ann)
    assert made["content_type"] == vouch.VOUCH_CONTENT_TYPE
    assert router.trust_distance(of="bob", s=ann) == {"of": "bob", "distance": 1}
