"""The admin user list reads the authority collection's admin holders once a page, and reads the
grants only of a listed user who holds one (`system_router._platform_user_page`)."""
from __future__ import annotations

import pytest

from mantle.db.lattice_api import LatticeDatabase
from mantle.entities.grant import Grant as GrantEntity
from mantle.routers import system_router
from mantle.search.mantle import lightcone
from mantle.services import dependencies

AUTHORITY = "authority-collection"
OPERATOR = "user-operator"
ADMIN = "user-admin"


class _Origin:
    def __init__(self, ids):
        self.ids = ids

    def platform_users(self, *, credential, limit, offset):
        return {"users": [{"id": i, "email": "", "name": i} for i in self.ids],
                "total": len(self.ids)}


def _grant(db, grantee, grantee_type=GrantEntity.GRANTEE_USER):
    from mantle.db.backend import create_grant
    create_grant(db, GrantEntity(
        id="g-" + grantee, resource_id=AUTHORITY, grantee_type=grantee_type, grantee_id=grantee,
        granted_by=OPERATOR, state=GrantEntity.STATE_ACTIVE, effect="allow", can_admin=True))


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(system_router, "_authority_id", lambda _db: AUTHORITY)
    monkeypatch.setattr(system_router, "resolve_operator_id", lambda *a, **k: OPERATOR)
    monkeypatch.setattr(dependencies, "get_id", lambda slug: AUTHORITY)
    return LatticeDatabase(str(tmp_path / "plat.db"), origin="test-node")


def _counted(monkeypatch):
    seeds, holders = [], []
    real_seeds, real_holders = lightcone.LightConeResolver.seeds, lightcone.LightConeResolver.holders

    def counted_seeds(self, principal_id, *a, **k):
        seeds.append(principal_id)
        return real_seeds(self, principal_id, *a, **k)

    def counted_holders(self, *a, **k):
        holders.append(a)
        return real_holders(self, *a, **k)

    monkeypatch.setattr(lightcone.LightConeResolver, "seeds", counted_seeds)
    monkeypatch.setattr(lightcone.LightConeResolver, "holders", counted_holders)
    return seeds, holders


def _page(db, ids):
    users, _total = system_router._platform_user_page(db, 1000, 0, credential="c",
                                                      custodian=_Origin(ids))
    return {u.id: u.is_platform_admin for u in users}


def test_fifty_non_admins_are_listed_without_reading_their_grants(db, monkeypatch):
    _grant(db, ADMIN)
    people = ["user-%d" % i for i in range(50)]
    seeds, holders = _counted(monkeypatch)

    page = _page(db, people + [ADMIN])

    assert page[ADMIN] is True and not any(page[p] for p in people)
    assert seeds == [ADMIN]
    assert len(holders) == 1


def test_a_group_holder_falls_back_to_each_user_s_check(db, monkeypatch):
    _grant(db, "group-admins", GrantEntity.GRANTEE_GROUP)
    seeds, holders = _counted(monkeypatch)

    page = _page(db, ["user-a", "user-b"])

    assert page == {"user-a": False, "user-b": False}
    assert sorted(seeds) == ["user-a", "user-b"] and len(holders) == 1


def test_with_no_admin_the_operator_is_admin_and_no_one_else_is_read(db, monkeypatch):
    seeds, holders = _counted(monkeypatch)

    page = _page(db, [OPERATOR, "user-a"])

    assert page == {OPERATOR: True, "user-a": False}
    assert seeds == [] and len(holders) == 1
