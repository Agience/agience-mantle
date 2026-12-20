"""A share to a person (architecture section 59) is resolved when it is written: one plain grant to
each principal the person's verified sign-in handles name, through the sharer's own same-as links,
each naming the person and the link it came through. Removing a link revokes the grants that came
only through it and leaves the rest. A join in someone else's collection adds no grantee."""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import Mask
from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import GrantRow, Store
from mantle.services import person_share

COLLECTION = "application/vnd.agience.collection+json"
PERSON = "application/vnd.agience.person+json"
HANDLE = person_share.HANDLE
SAME_AS = person_share.SAME_AS


@pytest.fixture
def world(tmp_path, monkeypatch):
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    db = la.LatticeDatabase(str(tmp_path / "store.db"), origin="s")
    la.create_grant(db, Grant(id="own", resource_id="doc-1", grantee_type="user", grantee_id="ann",
                              granted_by="ann", can_read=True, can_update=True, can_share=True,
                              can_admin=True))
    yield core, db
    core.store.close()


def _handle(session, box, channel, value, verified):
    return session.create(content_type=HANDLE, parent=box, context={
        "title": f"{channel} {value}", "channel": channel, "value": value, "verified": verified})["id"]


def _join(session, box, handle, person, by):
    link = session.create(content_type=SAME_AS, parent=box, context={
        "title": "same person", "relation": "same-as", "evidence": "said so", "asserted_by": by})["id"]
    session.link(link, "of", handle)
    session.link(link, "to", person)
    return link


def _active(db):
    from mantle.db import lattice_api as la
    return sorted((d["grantee_id"], d.get("via_link")) for d in la._grant_docs(db, state="active")
                  if d["resource_id"] == "doc-1" and d["id"] != "own")


def test_a_share_to_a_person_reaches_each_verified_sign_in_and_no_other(world):
    core, db = world
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    first = _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    second = _join(ann, people, _handle(ann, people, "sign-in", "bob-work", True), bo, "ann")
    _join(ann, people, _handle(ann, people, "sign-in", "carol", False), bo, "ann")   # not verified
    _join(ann, people, _handle(ann, people, "email", "bo@example.org", True), bo, "ann")  # no sign-in

    # Someone who reads the person joins their own handle to it, in their own collection.
    core.store.put_grant(GrantRow("g-eve", "eve", people, Mask.of(["read"]).code, "active"))
    eve = core.session("eve")
    hers = eve.create(content_type=COLLECTION, context={"title": "Eve's"})["id"]
    _join(eve, hers, _handle(eve, hers, "sign-in", "mallory", True), bo, "eve")

    made = person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                          flags={"can_read": True})
    assert {g.via_person for g in made} == {bo}
    assert _active(db) == sorted([("bob", first), ("bob-work", second)])


def test_removing_a_join_revokes_only_the_grants_that_came_through_it(world):
    core, db = world
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    first = _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    second = _join(ann, people, _handle(ann, people, "sign-in", "bob-work", True), bo, "ann")
    person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                   flags={"can_read": True})
    revoked = person_share.revoke_through(db, link_id=first, principals=["bob", "bob-work"],
                                          by="ann")
    assert [g.grantee_id for g in revoked] == ["bob"]
    assert _active(db) == [("bob-work", second)]


def test_a_share_passes_on_no_more_than_the_sharer_holds(world):
    core, db = world
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    made = person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                          flags={"can_read": True, "can_delete": True})
    assert [(g.can_read, g.can_delete) for g in made] == [(True, False)]


def test_deleting_the_join_on_the_core_revokes_what_came_through_it(world, monkeypatch):
    from mantle.services import authority_ledger
    core, db = world
    monkeypatch.setattr(authority_ledger, "_store_db", lambda: db)
    core.before_erase = core_router.before_erase
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    first = _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    second = _join(ann, people, _handle(ann, people, "sign-in", "bob-work", True), bo, "ann")
    person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                   flags={"can_read": True})
    ann.delete(first)
    assert _active(db) == [("bob-work", second)]


def test_a_revoke_that_fails_refuses_the_unjoin_and_the_person_keeps_no_more_than_before(world,
                                                                                         monkeypatch):
    from mantle.services import authority_ledger
    core, db = world
    monkeypatch.setattr(authority_ledger, "_store_db", lambda: db)
    core.before_erase = core_router.before_erase
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    link = _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                   flags={"can_read": True})

    def locked(*_a, **_k):
        raise RuntimeError("the store is locked")
    with monkeypatch.context() as m:
        m.setattr(person_share, "update_grant", locked)
        with pytest.raises(RuntimeError):
            ann.delete(link)
    assert ann.read(link)["id"] == link and _active(db) == [("bob", link)]
    ann.delete(link)
    assert _active(db) == []

def test_the_web_reads_whom_a_share_reaches_and_each_grant_must_name_its_own_join(world):
    import asyncio

    from fastapi import HTTPException

    from mantle.routers import grants_router
    from mantle.services.dependencies import AuthContext
    core, db = world
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    link = _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    as_ann = AuthContext(principal_id="ann", principal_type="user", user_id="ann")
    answer = asyncio.run(grants_router.to_person_endpoint(bo, as_ann, db))
    assert answer == {"person": bo, "grantees": [{"principal": "bob", "via_link": link}],
                      "invitable": [], "owed": []}
    # An address no proof has verified is where an invite goes; a verified one is not offered.
    mail = _join(ann, people, _handle(ann, people, "email", "bo@x.test", False), bo, "ann")
    _join(ann, people, _handle(ann, people, "email", "bo@work.test", True), bo, "ann")
    answer = asyncio.run(grants_router.to_person_endpoint(bo, as_ann, db))
    assert answer["invitable"] == [{"channel": "email", "value": "bo@x.test", "via_link": mail}]

    def body(grantee, via_link):
        return grants_router.CreateGrantRequest(resource_id="doc-1", grantee_type="user",
                                                grantee_id=grantee, via_person=bo, via_link=via_link)
    grants_router._require_through_person(as_ann, body("bob", link), "bob")
    for grantee, via in (("mallory", link), ("bob", "some-other-link"), ("bob", None)):
        with pytest.raises(HTTPException) as refused:
            grants_router._require_through_person(as_ann, body(grantee, via), grantee)
        assert refused.value.status_code == 400


def test_a_sign_in_joined_after_a_share_is_owed_that_share(world):
    core, db = world
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    _join(ann, people, _handle(ann, people, "sign-in", "bob", True), bo, "ann")
    person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                   flags={"can_read": True})
    assert person_share.owed(db, sharer="ann", person_id=bo) == []
    later = _join(ann, people, _handle(ann, people, "sign-in", "bob-phone", True), bo, "ann")
    assert person_share.owed(db, sharer="ann", person_id=bo) == [
        {"resource_id": "doc-1", "principal": "bob-phone", "via_link": later, "flags": {"can_read": True}}]
    assert person_share.owed(db, sharer="eve", person_id=bo) == []


def test_a_claimed_invite_to_a_persons_address_joins_the_claimants_sign_in_to_them(world):
    from mantle.services import grant_service
    core, db = world
    ann = core.session("ann")
    people = ann.create(content_type=COLLECTION, context={"title": "People"})["id"]
    bo = ann.create(content_type=PERSON, parent=people, context={"title": "Bo", "name": "Bo"})["id"]
    by_mail = _join(ann, people, _handle(ann, people, "email", "bo-at-home", False), bo, "ann")
    assert person_share.signed_in_principals("ann", bo) == []

    def invite(via_link):
        _, token = grant_service.create_invite(db, user_id="ann", resource_id="doc-1",
                                               flags={"can_read": True}, via_person=bo,
                                               via_link=via_link)
        return token
    claimed = grant_service.claim_invite(db, "bob", invite(by_mail))
    [(joined, principal)] = person_share.signed_in_principals("ann", bo)
    assert principal == "bob" and claimed.via_person == bo and claimed.via_link == joined
    assert joined in {link for link, _ in person_share.joined_handles("ann", bo)}
    # The next share to the person finds the sign-in the claim joined.
    [made] = person_share.share_with_person(db, sharer="ann", resource_id="doc-1", person_id=bo,
                                            flags={"can_read": True})
    assert (made.grantee_id, made.via_link) == ("bob", joined)

    # An invite that names a link not the sharer's own join grants and joins nothing.
    stray = grant_service.claim_invite(db, "eve", invite("not-a-join"))
    assert stray.via_link is None and person_share.signed_in_principals("ann", bo) == [(joined, "bob")]
