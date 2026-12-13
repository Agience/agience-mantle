"""A person's own first request on the core provisions their account.

The web signs in through the core, so a person who never listed through `/artifacts` was first
provisioned under a persona's delegation, which Origin refuses: no Inbox grants and no platform
operators, so a workflow's step menu offered none. Their own first core request provisions them,
once; a persona, an agent, a key or a job acting for them never does.
"""
from __future__ import annotations

import pytest

from mantle.core import router as core_router
from mantle.services import seed_provisioning
from mantle.services.dependencies import AuthContext


@pytest.fixture
def world(monkeypatch):
    made, accounts = [], set()
    monkeypatch.setattr(core_router, "_provisioned", set())
    monkeypatch.setattr(seed_provisioning, "provision_user",
                        lambda db, user_id, **kw: (made.append(user_id), accounts.add(user_id)))
    monkeypatch.setattr(seed_provisioning, "account_made", lambda db, user_id: user_id in accounts)

    import mantle.db.backend as backend
    monkeypatch.setattr(backend, "store_handle", lambda: object())
    return made, accounts


def _person(who, **over):
    return AuthContext(principal_id=who, principal_type="user", user_id=who, **over)


def test_their_own_first_request_provisions_them_once(world):
    made, _ = world
    core_router.provisioned(_person("ann"))
    core_router.provisioned(_person("ann"))
    assert made == ["ann"]


def test_a_person_already_provisioned_is_left_as_they_are(world):
    made, accounts = world
    accounts.add("bob")
    core_router.provisioned(_person("bob"))
    assert made == []


def test_no_one_acting_for_them_provisions_them(world):
    made, _ = world
    core_router.provisioned(_person("ann", actor="agience-server-lumen", host_id="host-1"))
    core_router.provisioned(_person("ann", actor="agent-x"))
    core_router.provisioned(_person("ann", token_artifact="key-1"))
    assert made == []
