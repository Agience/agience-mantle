"""A vouch (architecture section 59) names a person artifact, and counts only as the artifact its
voucher stored: a copy of the signed statement stored by anyone else counts for nothing, so the
voucher revokes it by deleting their own, and no one else can."""
from __future__ import annotations

import pytest

from mantle.attenuation import Mask
from mantle.core.service import NotFound
from mantle.core.store import GrantRow
from mantle.services import vouches
from mantle.slip import SlipRefused

from .test_a_share_to_a_person_reaches_each_verified_sign_in_and_no_other import COLLECTION
from .test_trust_distance_is_read_from_vouches_and_never_widens_reach import (  # noqa: F401
    _keys_of, _person, _sign, passkeys, world)


def _box(session):
    return session.create(content_type=COLLECTION, context={"title": "People"})["id"]


def test_a_vouch_naming_no_person_artifact_is_refused_and_nothing_is_stored(world, passkeys):  # noqa: F811
    core, keys_of = world, _keys_of(passkeys)
    ann = core.session("ann")
    anns = _box(ann)
    for not_a_person in ("no-such-artifact", anns):
        with pytest.raises(SlipRefused):
            vouches.record("ann", anns, _sign(passkeys, "ann", not_a_person), keys_of=keys_of)
    assert ann.visible([vouches._vouch.VOUCH_CONTENT_TYPE]) == []


def test_its_author_revokes_a_vouch_by_deleting_it_and_no_one_else_can(world, passkeys):  # noqa: F811
    core, keys_of = world, _keys_of(passkeys)
    ann, bob = core.session("ann"), core.session("bob")
    anns = _box(ann)
    made = vouches.record("ann", anns, _sign(passkeys, "ann", _person(ann, anns, "Cy", "cy", "ann")),
                          keys_of=keys_of)
    core.store.put_grant(GrantRow("g-bob", "bob", anns, Mask.of(["read"]).code, "active"))
    assert vouches.distance("ann", "cy", keys_of=keys_of) == 1
    with pytest.raises(NotFound):
        bob.delete(made["id"])
    ann.delete(made["id"])
    assert vouches.distance("ann", "cy", keys_of=keys_of) is None


def test_a_copy_of_a_signed_vouch_stored_by_another_counts_for_nothing(world, passkeys):  # noqa: F811
    core, keys_of = world, _keys_of(passkeys)
    ann, bob = core.session("ann"), core.session("bob")
    anns, bobs = _box(ann), _box(bob)
    statement = _sign(passkeys, "ann", _person(ann, anns, "Cy", "cy", "ann"))
    made = vouches.record("ann", anns, statement, keys_of=keys_of)
    core.store.put_grant(GrantRow("g-bob", "bob", anns, Mask.of(["read"]).code, "active"))
    copy = bob.create(content_type=vouches._vouch.VOUCH_CONTENT_TYPE, parent=bobs,
                      context=dict(made["context"]))["id"]
    bob.link(copy, "to", statement["person"])
    core.store.put_grant(GrantRow("g-ann", "ann", bobs, Mask.of(["read"]).code, "active"))
    ann.delete(made["id"])
    assert vouches.distance("ann", "cy", keys_of=keys_of) is None, "revoked, whoever kept a copy"
    assert vouches.graph("bob", keys_of=keys_of) == {}
