"""A sharing zone (architecture section 60) grants by rule when an object is made: each object made
in its scope that meets its conditions gets one plain grant per receiver, naming the zone. The
narrowest zone decides, and one with no receivers stops wider ones. A zone grants as its maker
through the one grant path, so a zone by someone who does not administer the object grants nothing
and stops nothing, and an agent writes one only on the person's slip. A source's items are outside
every zone their source does not name, and an object opted out gets none. Changing the zone revokes
or narrows what it no longer owes and only that; deleting it revokes what it made."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import Response
from starlette.requests import Request

from mantle.db import lattice_api as api
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.services import person_share, zones
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from .test_there_is_no_promotion_state import USER as OWNER, real_node

ANN, BOB, CAL = "ann-1", "bob-1", "cal-1"
COLLECTION = "application/vnd.agience.collection+json"


@pytest.fixture()
def world(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    # People are reached through their verified sign-ins; here each person is their own principal.
    monkeypatch.setattr(person_share, "signed_in_principals", lambda owner, person: [(f"link-{person}", person)])
    with acting_as(OWNER, principal_type="user"):
        home = ws.create_container(db, OWNER, content_type="application/vnd.agience.workspace+json", name="Home").id
    places = {"home": home}

    async def made(aid=None, content_type="text/plain", where="home", **ctx):
        body = {"container_id": places.get(where, where), "content_type": content_type,
                "context": json.dumps(dict(title=aid or content_type, **ctx))}
        with acting_as(OWNER, principal_type="user"):
            out = await artifacts.create_artifact(
                request=Request({"type": "http", "method": "POST", "headers": [], "path": "/", "query_string": b""}),
                response=Response(), auth=AuthContext(principal_id=OWNER, principal_type="user", user_id=OWNER),
                store_db=db, body=artifacts.CreateArtifactRequest(**body))
        if aid:
            places[aid] = out["id"]
        return out["id"]
    return db, places, made


def _zone_ctx(scope, receivers, members=(), actions=("read",), **conditions):
    return dict(scope=scope, receivers=list(receivers), members=list(members), actions=list(actions),
                **({"conditions": conditions} if conditions else {}))


def _zone_grants(db, resource):
    return sorted((d["grantee_id"], d["via_zone"]) for d in api._grant_docs_by(db, "resource_id", resource)
                  if d.get("via_zone") and d.get("state") == Grant.STATE_ACTIVE)


def _changed(db, zone_id, **ctx):
    doc = db.artifacts.get_artifact(zone_id)
    return dict(doc, context=json.dumps(dict(json.loads(doc["context"]), **ctx)))


async def test_an_object_made_in_a_family_zone_is_granted_to_each_member_naming_the_zone(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"members": True}], members=[ANN, BOB]))
    photo = await made("photo", where="family")
    assert _zone_grants(db, photo) == [(ANN, zone), (BOB, zone)]
    (one,) = [d for d in api._grant_docs_by(db, "grantee_id", ANN) if d["resource_id"] == photo]
    assert one["can_read"] and not one["can_update"] and one["granted_by"] == OWNER


async def test_removing_a_member_revokes_their_zone_grants_and_no_other(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"members": True}], members=[ANN, BOB]))
    photo = await made("photo", where="family")
    api.create_grant(db, Grant(id="by-hand", resource_id=photo, grantee_type=Grant.GRANTEE_USER,
                               grantee_id=BOB, granted_by=OWNER, can_read=True))
    added, revoked = zones.reapply(db, _changed(db, zone, members=[ANN]), by=OWNER)
    assert added == [] and [(g.grantee_id, g.via_zone) for g in revoked] == [(BOB, zone)]
    assert _zone_grants(db, photo) == [(ANN, zone)]
    assert api.get_grant_by_id(db, "by-hand").state == Grant.STATE_ACTIVE, "a grant made by hand stays"


async def test_a_member_added_gains_what_the_zone_granted_except_one_revoked_by_hand(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"members": True}], members=[ANN]))
    photo = await made("photo", where="family")
    recipe = await made("recipe", where="family")
    (on_recipe,) = [d for d in api._grant_docs_by(db, "resource_id", recipe) if d.get("via_zone")]
    zones._revoke(db, [on_recipe], by=OWNER)                     # Ann's recipe grant, revoked by hand
    added, _ = zones.reapply(db, _changed(db, zone, members=[ANN, CAL]), by=OWNER)
    assert sorted((g.resource_id, g.grantee_id) for g in added) == sorted([(photo, CAL), (recipe, CAL)])
    assert _zone_grants(db, recipe) == [(CAL, zone)], "the revoke by hand sticks"


async def test_deleting_a_zone_revokes_what_it_made(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"principal": ANN}]))
    photo = await made("photo", where="family")
    assert [g.grantee_id for g in zones.dropped(db, zone, by=OWNER)] == [ANN]
    assert _zone_grants(db, photo) == []


async def test_a_collection_zone_with_no_receivers_stops_the_authoritys_zone_inside_it(world):
    db, places, made = world
    await made("loud-place", COLLECTION)
    quiet = await made("quiet", COLLECTION)
    everyone = await made(None, zones.ZONE, **_zone_ctx({"authority": True}, [{"principal": ANN}]))
    await made(None, zones.ZONE, **_zone_ctx({"collection": quiet}, []))
    loud = await made("loud", where="loud-place")
    hush = await made("hush", where="quiet")
    assert _zone_grants(db, loud) == [(ANN, everyone)]
    assert _zone_grants(db, hush) == []


async def test_a_sources_mail_is_granted_by_no_zone_until_its_owner_names_one_on_the_source(world):
    db, places, made = world
    inbox = await made("inbox", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": inbox}, [{"principal": ANN}]))
    gmail = await made("gmail", "application/vnd.agience.source+json", where="inbox")
    mail = await made("mail-1", "application/vnd.agience.message+json", where="inbox", source=gmail)
    assert _zone_grants(db, mail) == []
    db.artifacts.put_artifact(_changed(db, gmail, zones=[zone]))
    mail = await made("mail-2", "application/vnd.agience.message+json", where="inbox", source=gmail)
    assert _zone_grants(db, mail) == [(ANN, zone)]
    cred = await made("cred", zones.CREDENTIAL, where="inbox")
    assert _zone_grants(db, cred) == [], "a credential is outside every zone"


async def test_an_object_opted_out_at_write_gets_no_zone_grant(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"principal": ANN}]))
    diary = await made("diary", where="family", outside_zones=True)
    assert _zone_grants(db, diary) == []


async def test_a_condition_decides_and_one_this_node_cannot_read_applies_nothing(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"principal": ANN}],
                                                     content_types=["image/jpeg"]))
    note = await made("note", where="family")
    pic = await made("pic", "image/jpeg", where="family")
    assert _zone_grants(db, note) == [] and _zone_grants(db, pic) == [(ANN, zone)]
    quiet = await made("quiet", COLLECTION)
    await made(None, zones.ZONE, **_zone_ctx({"collection": quiet}, [{"principal": BOB}], mood="sunny"))
    assert _zone_grants(db, await made("q", where="quiet")) == []


async def test_the_store_reapplies_a_zone_it_writes_and_revokes_one_it_erases(world):
    from mantle.services.artifact_erasure import erase_artifact
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"members": True}], members=[ANN, BOB]))
    photo = await made("photo", where="family")
    with acting_as(OWNER, principal_type="user"):
        held = api.get_artifact(db, zone)
        held.context = json.dumps(dict(json.loads(held.context), members=[ANN]))
        held.modified_by = OWNER
        api.update_artifact(db, held)
    assert _zone_grants(db, photo) == [(ANN, zone)]
    with acting_as(OWNER, principal_type="user"):
        erase_artifact(db, zone)
    assert _zone_grants(db, photo) == []


def _zone_of(db, maker, **ctx):
    """A zone written straight to the store, made by `maker`."""
    zid = f"zone-of-{maker}-{len(zones.zones(db))}"
    db.artifacts.put_artifact({"id": zid, "root_id": zid, "content_type": zones.ZONE, "state": "live",
                               "created_by": maker, "context": json.dumps(ctx)})
    return zid


async def test_a_zone_by_a_reader_of_the_collection_grants_nothing_and_stops_no_zone(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    api.create_grant(db, Grant(id="cal-reads", resource_id=family, grantee_type=Grant.GRANTEE_USER,
                               grantee_id=CAL, granted_by=OWNER, can_read=True))
    _zone_of(db, CAL, **_zone_ctx({"collection": family}, [{"principal": ANN}]))
    photo = await made("photo", where="family")
    assert _zone_grants(db, photo) == [], "a reader does not administer what is made there"
    _zone_of(db, CAL, **_zone_ctx({"collection": family}, []))
    owners = await made(None, zones.ZONE, **_zone_ctx({"store": OWNER}, [{"principal": BOB}]))
    note = await made("note", where="family")
    assert _zone_grants(db, note) == [(BOB, owners)], "a reader's exclusion stops none of the owner's zones"


async def test_an_exclusion_among_the_narrowest_zones_decides_that_nothing_is_granted(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"principal": ANN}]))
    await made(None, zones.ZONE, **_zone_ctx({"collection": family}, []))
    assert _zone_grants(db, await made("photo", where="family")) == []


async def test_an_agent_writes_a_zone_only_on_the_persons_slip(world, monkeypatch):
    from fastapi import HTTPException
    from mantle.services import agent_slip
    db, places, made = world
    family = await made("family", COLLECTION)
    body = {"container_id": places["home"], "content_type": zones.ZONE,
            "context": json.dumps(_zone_ctx({"collection": family}, [{"principal": ANN}]))}

    async def by_agent(slip=None):
        agent = AuthContext(principal_id=OWNER, principal_type="delegation", user_id=OWNER,
                            actor="some-agent", permission_slip=slip)
        with acting_as(OWNER, principal_type="user"):
            return (await artifacts.create_artifact(
                request=Request({"type": "http", "method": "POST", "headers": [], "path": "/", "query_string": b""}),
                response=Response(), auth=agent, store_db=db, body=artifacts.CreateArtifactRequest(**body)))["id"]

    with pytest.raises(HTTPException) as refused:
        await by_agent()
    assert refused.value.status_code == 403 and refused.value.detail["error"] == "slip_required"
    assert zones.zones(db) == []
    assert _zone_grants(db, await made("photo", where="family")) == []
    monkeypatch.setattr(agent_slip, "permits", lambda db, auth, on, op, args, given, **kw:
                        given == "signed" and on == places["home"] and op == "zone")
    zone = await by_agent("signed")
    assert _zone_grants(db, await made("note", where="family")) == [(ANN, zone)]


async def test_narrowing_a_zone_narrows_what_it_granted(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    elsewhere = await made("elsewhere", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"principal": ANN}],
                                                     actions=["read", "update"]))
    photo = await made("photo", where="family")
    (granted,) = [d for d in api._grant_docs_by(db, "resource_id", photo) if d.get("via_zone")]
    assert granted["can_read"] and granted["can_update"]
    zones.reapply(db, _changed(db, zone, actions=["read"]), by=OWNER)
    held = api.get_grant_by_id(db, granted["id"])
    assert held.state == Grant.STATE_ACTIVE and held.can_read and not held.can_update
    _, revoked = zones.reapply(db, _changed(db, zone, scope={"collection": elsewhere}), by=OWNER)
    assert [g.id for g in revoked] == [granted["id"]] and _zone_grants(db, photo) == []


async def test_an_editor_widens_a_zone_with_their_own_standing_not_its_maker_s(world):
    db, places, made = world
    family = await made("family", COLLECTION)
    zone = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"members": True}], members=[ANN]))
    photo = await made("photo", where="family")
    widened = dict(_changed(db, zone, receivers=[{"members": True}, {"principal": CAL}]), modified_by=BOB)
    zones.reapply(db, widened, by=BOB)
    # The editor administers nothing here: the zone, now theirs, grants nothing and covers nothing.
    assert _zone_grants(db, photo) == []
    zones.reapply(db, dict(widened, modified_by=OWNER), by=OWNER)
    assert _zone_grants(db, photo) == [(CAL, zone)]
