"""The release step that applies every sharing zone again (`mantle.system.reapply_zones`): a zone
written before its grants went through the grant path, by someone who does not administer the objects
in its scope, loses the grants it made there; an owner's zone keeps what it granted; a second run
changes nothing. It is one of the migrations this build declares."""
from __future__ import annotations

import json
import uuid

from mantle import release
from mantle.db import lattice_api as api
from mantle.entities.grant import Grant
from mantle.services import zones
from mantle.system import reapply_zones as step

from .test_a_sharing_zone_grants_what_is_made_in_it import (  # noqa: F401,F811  (the fixture)
    ANN, BOB, CAL, COLLECTION, _zone_ctx, _zone_grants, world)


def _written_before(db, like: str, maker: str, resource: str, grantee: str) -> str:
    """A zone by `maker` and a grant it made on `resource`, written straight to the store as a zone
    was before its grants went through the grant path."""
    zone = dict(db.artifacts.get_artifact(like), id=str(uuid.uuid4()), created_by=maker, modified_by=maker)
    db.artifacts.put_artifact(zone)
    api.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=resource, grantee_type=Grant.GRANTEE_USER,
                               grantee_id=grantee, granted_by=maker, via_zone=zone["id"], can_read=True))
    return zone["id"]


async def test_a_reader_s_zone_loses_its_grants_and_an_owner_s_keeps_them(world):  # noqa: F811
    db, places, made = world
    family = await made("family", COLLECTION)
    owners = await made(None, zones.ZONE, **_zone_ctx({"collection": family}, [{"members": True}], members=[ANN]))
    photo = await made("photo", where="family")
    readers = _written_before(db, owners, BOB, photo, CAL)
    assert _zone_grants(db, photo) == sorted([(ANN, owners), (CAL, readers)])

    counts = step.reapply_zones(db, by="system")
    assert counts["revoked"] == 1 and counts["made"] == 0
    assert _zone_grants(db, photo) == [(ANN, owners)]
    assert step.reapply_zones(db, by="system") == dict(counts, revoked=0)


def test_it_is_a_migration_this_build_declares():
    assert release.MIGRATIONS[-1] == "mantle.system.reapply_zones"
    assert json.loads(json.dumps(release.MIGRATIONS))[-1].split()[0] == step.__name__
