"""One person, many records (architecture §59): a join is a same-as artifact in its asserter's
collection, holding its evidence and who asserted it, with the core's named links `of` (the
handle) and `to` (the person). Removing it undoes the join and leaves both records as they were,
and someone who reads both records but not the link sees no join."""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import Mask
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store

COLLECTION = "application/vnd.agience.collection+json"
PERSON = "application/vnd.agience.person+json"
HANDLE = "application/vnd.agience.handle+json"
SAME_AS = "application/vnd.agience.same-as+json"


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    joins = ann.create(content_type=COLLECTION, context={"title": "Ann's joins"})["id"]
    person = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    handle = ann.create(content_type=HANDLE, parent=people, context={
        "title": "bo at example.org", "channel": "email", "value": "bo@example.org", "verified": True})["id"]
    yield core, ann, people, joins, person, handle
    core.store.close()


def _join(ann, joins, handle, person, relation="same-as"):
    link = ann.create(content_type=SAME_AS, parent=joins, context={
        "title": "Bo's email", "relation": relation, "evidence": "Bo added it, signed in", "asserted_by": "ann"})["id"]
    ann.link(link, "of", handle)
    ann.link(link, "to", person)
    return link


def _handles_of(session, person):
    """The handles joined to `person` that `session` reads: through each same-as link it reads."""
    found = []
    for end in session.links(person, "in"):
        if end["relationship"] == "to" and end.get("content_type") == SAME_AS:
            found += [o["id"] for o in session.links(end["id"], "out") if o["relationship"] == "of"]
    return found


def test_a_join_then_an_unjoin_leaves_both_records_as_they_were(world):
    core, ann, _people, joins, person, handle = world
    before = (ann.read(person), ann.read(handle))
    link = _join(ann, joins, handle, person)
    assert _handles_of(ann, person) == [handle]
    assert [e["id"] for e in ann.links(handle, "in")] == [link]
    ann.delete(link)
    assert _handles_of(ann, person) == []
    assert (ann.read(person), ann.read(handle)) == before


def test_a_join_in_one_person_s_store_is_not_readable_by_anyone_else(world):
    core, ann, people, joins, person, handle = world
    _join(ann, joins, handle, person)
    core.store.put_grant(GrantRow("g-bob", "bob", people, Mask.of(["read"]).code, "active"))
    bob = core.session("bob")
    assert bob.read(person)["id"] == person and bob.read(handle)["id"] == handle
    assert bob.links(person) == [] and bob.links(handle) == []
    assert _handles_of(bob, person) == []
