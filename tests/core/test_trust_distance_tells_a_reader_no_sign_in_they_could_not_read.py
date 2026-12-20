"""Trust distance (architecture section 59) names a person's sign-ins only through joins the reader
can read: a vouch for a person whose sign-in the voucher joined privately tells the reader nothing of
that sign-in, though the reader reads the vouch and the person."""
from __future__ import annotations

from mantle.attenuation import Mask
from mantle.core.store import GrantRow
from mantle.services import vouches

from .test_a_share_to_a_person_reaches_each_verified_sign_in_and_no_other import (
    COLLECTION, PERSON, _handle, _join)
from .test_trust_distance_is_read_from_vouches_and_never_widens_reach import (  # noqa: F401
    _keys_of, _sign, passkeys, world)


def test_a_reader_learns_no_sign_in_from_a_join_they_cannot_read(world, passkeys):  # noqa: F811
    core, keys_of = world, _keys_of(passkeys)
    ann = core.session("ann")
    shown = ann.create(content_type=COLLECTION, context={"title": "Shown"})["id"]
    private = ann.create(content_type=COLLECTION, context={"title": "Private"})["id"]
    cy = ann.create(content_type=PERSON, parent=shown, context={"title": "Cy", "name": "Cy"})["id"]
    _join(ann, private, _handle(ann, private, "sign-in", "cy", True), cy, "ann")
    vouches.record("ann", shown, _sign(passkeys, "ann", cy), keys_of=keys_of)
    core.store.put_grant(GrantRow("g-shown", "bob", shown, Mask.of(["read"]).code, "active"))

    assert vouches.graph("ann", keys_of=keys_of) == {"ann": {"cy"}}, "the voucher reads their own joins"
    assert vouches.graph("bob", keys_of=keys_of) == {"ann": set()}, "the reader sees the vouch, not the sign-in"
    core.store.put_grant(GrantRow("g-private", "bob", private, Mask.of(["read"]).code, "active"))
    assert vouches.graph("bob", keys_of=keys_of) == {"ann": {"cy"}}, "a join the reader reads names the sign-in"
