"""A grant the current store commits reaches the core's grants table: the grantee of a share made
in the app reads the node on the core, a revoke ends that, and a grant write that rolls back
(Origin refused to co-sign it) leaves the core as it was. A share that expires stays off the core,
which cannot end it on time."""
from __future__ import annotations

import os

import pytest

from mantle.attenuation import ACTIONS
from mantle.core import router as core_router
from mantle.core.service import Core, NotFound
from mantle.core.store import Store
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant


class _Refused(Exception):
    pass


@pytest.fixture
def world(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "_core", core)
    node = core.session("ann").create(content_type="text/markdown", context={"title": "Plan"})["id"]
    db = la.LatticeDatabase(str(tmp_path / "lattice.db"), origin="t")
    yield db, core, node
    core.store.close()


def _share(node, gid="g-bob", **kw):
    return Grant(id=gid, resource_id=node, grantee_type="user", grantee_id="bob",
                 granted_by="ann", **{f"can_{a}": a == "read" for a in ACTIONS}, **kw)


def _bob_reads(core, node) -> bool:
    try:
        core.session("bob").read(node)
        return True
    except NotFound:
        return False


def test_a_share_lets_its_grantee_read_on_the_core_and_a_revoke_ends_it(world):
    db, core, node = world
    assert not _bob_reads(core, node)
    grant = la.create_grant(db, _share(node))
    assert _bob_reads(core, node)
    grant.state = Grant.STATE_REVOKED
    la.update_grant(db, grant)
    assert not _bob_reads(core, node)


def test_a_grant_write_that_rolls_back_reaches_nothing(world):
    db, core, node = world
    with pytest.raises(_Refused):
        with db.artifacts.db.write():
            la.create_grant(db, _share(node))
            raise _Refused                       # Origin refused to co-sign it
    assert not _bob_reads(core, node)


def test_a_share_that_expires_stays_off_the_core(world):
    db, core, node = world
    la.create_grant(db, _share(node, expires_at="2999-01-01T00:00:00Z"))
    assert not _bob_reads(core, node)


def test_a_share_given_an_expiry_later_is_taken_off(world):
    db, core, node = world
    grant = la.create_grant(db, _share(node))
    assert _bob_reads(core, node)
    grant.expires_at = "2999-01-01T00:00:00Z"
    la.update_grant(db, grant)
    assert not _bob_reads(core, node)


def test_a_grant_to_anyone_but_a_person_is_not_copied(world):
    db, core, node = world
    la.create_grant(db, Grant(id="g-inv", resource_id=node, grantee_type="invite",
                              grantee_id="bob", granted_by="ann",
                              **{f"can_{a}": a == "read" for a in ACTIONS}))
    assert not _bob_reads(core, node)
