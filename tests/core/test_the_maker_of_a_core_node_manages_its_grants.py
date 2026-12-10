"""The person who made a node on the core manages who else has it.

The web makes a workspace on the core, where it is its maker's own root. Grants are still made and
listed through `/grants`, whose checks read the grant ledger, which holds no grant for a node's
maker: the core's answer is the one that knows the node. Read alone, the ledger refused the share
dialog its list of members, so its Role stayed disabled (B-7068).
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

from mantle.core import router as core_router
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.services import grant_service


@pytest.fixture
def made(tmp_path, monkeypatch):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    monkeypatch.setattr(core_router, "open_core", lambda: core)
    # The ledger holds no grant for either person.
    monkeypatch.setattr(grant_service, "user_has_any_action", lambda *a, **k: False)
    monkeypatch.setattr(grant_service, "_direct", lambda *a, **k: (set(), set()))
    node = core.session("ann").create(content_type=WORKSPACE_CONTENT_TYPE,
                                      context={"title": "Desk"})
    yield node["id"]
    core.store.close()


def test_its_maker_administers_and_shares_it(made):
    db = MagicMock()
    assert grant_service.can_admin(db, "ann", made)
    assert grant_service.can_share(db, "ann", made)
    flags = grant_service.effective_flags(db, "ann", made)
    assert flags["can_admin"] and flags["can_share"] and flags["can_read"]


def test_another_person_manages_nothing_on_it(made):
    db = MagicMock()
    assert not grant_service.can_admin(db, "bob", made)
    assert not grant_service.can_share(db, "bob", made)
    assert not any(grant_service.effective_flags(db, "bob", made).values())


def test_a_node_the_core_does_not_hold_is_the_ledger_s_alone(made):
    db = MagicMock()
    assert not grant_service.can_admin(db, "ann", "not-a-node")
    assert not any(grant_service.effective_flags(db, "ann", "not-a-node").values())
