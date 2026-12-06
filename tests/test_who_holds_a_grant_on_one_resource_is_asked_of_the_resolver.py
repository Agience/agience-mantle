"""Who holds a grant on one resource is asked of the resolver.

`LightConeResolver.holders(resource, action, effect)` names the grantees of the active, unexpired
grants on that one resource whose effect matches and that carry the action. The bootstrap window
asks it whether an admin exists on the authority collection, and the restore check asks it who is
denied a version. A deny, a revoked grant, an expired grant or a grant without the action names
nobody, so the bootstrap window stays open until a real admin allow exists.
"""
from __future__ import annotations

import pytest

from mantle.db.lattice_api import LatticeDatabase
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle.lightcone import LightConeResolver

AUTHORITY = "authority-collection"
OPERATOR = "user-operator"
ALICE = "user-alice"
BOB = "user-bob"


@pytest.fixture()
def db(tmp_path):
    return LatticeDatabase(str(tmp_path / "holders.db"), origin="test-node")


def _grant(db, grantee, gid, *, effect="allow", state=GrantEntity.STATE_ACTIVE,
           resource=AUTHORITY, **flags):
    from mantle.db.backend import create_grant
    return create_grant(db, GrantEntity(
        id=gid, resource_id=resource, grantee_type=GrantEntity.GRANTEE_USER, grantee_id=grantee,
        granted_by=OPERATOR, state=state, effect=effect, **flags))


@pytest.fixture()
def authority(monkeypatch):
    from mantle.services import dependencies
    monkeypatch.setattr(dependencies, "get_id", lambda slug: AUTHORITY)
    return dependencies._authority_bootstrap_complete


def test_holders_names_the_active_allows_that_carry_the_action(db):
    _grant(db, ALICE, "g-alice", can_admin=True)
    _grant(db, BOB, "g-bob", can_read=True)
    resolver = LightConeResolver(db)
    assert resolver.holders(AUTHORITY, "admin") == [(ALICE, "user")]
    assert sorted(resolver.holders(AUTHORITY, "read")) == [(ALICE, "user"), (BOB, "user")]


def test_holders_names_a_deny_only_when_asked_for_denies(db):
    _grant(db, ALICE, "g-deny", effect="deny", can_read=True)
    resolver = LightConeResolver(db)
    assert resolver.holders(AUTHORITY, "read") == []
    assert resolver.holders(AUTHORITY, "read", "deny") == [(ALICE, "user")]


def test_holders_skips_a_revoked_or_expired_grant(db):
    _grant(db, ALICE, "g-revoked", state=GrantEntity.STATE_REVOKED, can_admin=True)
    _grant(db, BOB, "g-expired", can_admin=True, expires_at="2000-01-01T00:00:00+00:00")
    assert LightConeResolver(db).holders(AUTHORITY, "admin") == []


def test_the_bootstrap_stays_open_while_the_only_admin_grant_is_a_deny(db, authority):
    _grant(db, ALICE, "g-deny", effect="deny", can_admin=True, can_read=False)
    assert authority(db) is False


def test_the_bootstrap_stays_open_while_the_only_admin_grant_is_revoked(db, authority):
    _grant(db, ALICE, "g-revoked", state=GrantEntity.STATE_REVOKED, can_admin=True)
    assert authority(db) is False


def test_the_bootstrap_closes_on_an_active_admin_allow(db, authority):
    _grant(db, ALICE, "g-admin", can_admin=True)
    assert authority(db) is True


def test_the_bootstrap_tool_asks_the_same_question(db):
    from mantle.system.manage_bootstrap import _admin_grant_exists
    _grant(db, ALICE, "g-editor", can_read=True, can_update=True)
    assert _admin_grant_exists(db, AUTHORITY) is False
    _grant(db, BOB, "g-admin", can_admin=True)
    assert _admin_grant_exists(db, AUTHORITY) is True
