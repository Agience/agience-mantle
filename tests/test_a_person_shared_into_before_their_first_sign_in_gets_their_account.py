"""A person shared into before their first sign-in is still made an account on their first list.

Whether an account is made is read from its own record, its Inbox (`seed_provisioning.account_made`),
not from what it can read. A collection shared with a person who has never signed in puts something
in their cone, and their first list must still make their Inbox and the rest of their account.
Runs on a real node: real store, real light cone, real sealing.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api
from mantle.services import grant_service
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext
from mantle.services.seed_provisioning import account_made
from mantle.services.seed_provisioning.user_provisioning import inbox_of, person_artifact_id

from .test_there_is_no_promotion_state import OTHER, USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _auth(user):
    return AuthContext(principal_id=user, principal_type="user", user_id=user)


async def _visible(db, user):
    from mantle.routers import artifacts_router as artifacts
    with acting_as(user, principal_type="user"):
        page = await artifacts.list_visible(content_type=WORKSPACE_CT, action="read", limit=100,
                                            offset=0, auth=_auth(user), store_db=db)
    return {item["id"] for item in page["items"]}


async def test_a_person_shared_into_first_gets_their_inbox_and_account_on_their_first_list(db):
    with acting_as(USER, principal_type="user"):
        shared = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Team").id
        _, token = grant_service.create_invite(db, user_id=USER, resource_id=shared, role="viewer")
    grant_service.claim_invite(db, OTHER, token, "")         # shared in before they ever list
    assert not account_made(db, OTHER)

    listed = await _visible(db, OTHER)

    with acting_as(OTHER, principal_type="user"):
        inbox = inbox_of(db, OTHER)
        assert inbox, "no Inbox: the account was not made because its cone was not empty"
        assert lattice_api.get_artifact(db, person_artifact_id(OTHER), strict=False) is not None
    assert {inbox, shared} <= listed
    assert account_made(db, OTHER)


async def test_a_made_account_is_not_made_again(db, monkeypatch):
    await _visible(db, OTHER)
    from mantle.services import seed_provisioning
    calls = []
    monkeypatch.setattr(seed_provisioning, "provision_user", lambda *a, **kw: calls.append(a))
    await _visible(db, OTHER)
    assert calls == []
