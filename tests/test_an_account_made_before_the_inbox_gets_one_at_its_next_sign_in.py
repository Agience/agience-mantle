"""An account made before the Inbox existed gets an Inbox at its next sign-in.

Such an account has workspaces of its own, none of them its Inbox. Its oldest is named something
else or nothing at all, so it has no Inbox (`inbox_of`), it is not made (`account_made`), and its
next list makes its derived Inbox (`inbox_workspace_id`), leaving its own workspaces as they are.
An account with a workspace of its own named Inbox, under any id, already has one and gets no
second.
Runs on a real node: real store, real light cone, real sealing.
"""
from __future__ import annotations

import pytest

from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext
from mantle.services.seed_provisioning import account_made
from mantle.services.seed_provisioning import user_provisioning as up

from .test_there_is_no_promotion_state import USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    up._made.discard(USER)
    return real_node(tmp_path, monkeypatch)


def _make(db, name):
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=WORKSPACE_CT, name=name).id


async def _listed(db):
    from mantle.routers import artifacts_router as artifacts
    auth = AuthContext(principal_id=USER, principal_type="user", user_id=USER)
    with acting_as(USER, principal_type="user"):
        page = await artifacts.list_visible(content_type=WORKSPACE_CT, action="read",
                                            order="created", limit=100, offset=0, auth=auth,
                                            store_db=db)
    return [item["id"] for item in page["items"]]


@pytest.mark.parametrize("first", ["Projects", ""])
async def test_an_account_with_only_other_workspaces_gets_an_inbox_and_keeps_them(db, first):
    projects = _make(db, first)
    notes = _make(db, "Notes")
    assert up.inbox_of(db, USER) is None
    assert not account_made(db, USER)

    listed = await _listed(db)

    inbox = up.inbox_workspace_id(USER)
    assert up.inbox_of(db, USER) == inbox
    assert account_made(db, USER)
    assert listed[:2] == [projects, notes] and inbox in listed
    with acting_as(USER, principal_type="user"):
        assert up.db_get_collection_by_id(db, inbox).name == "Inbox"
        assert (up.db_get_collection_by_id(db, projects).name or "") == first
    up._made.discard(USER)
    assert await _listed(db) == listed                        # a later sign-in makes no second


async def test_an_account_whose_oldest_workspace_is_its_inbox_gets_no_second(db):
    inbox = _make(db, "Inbox")
    _make(db, "Projects")
    assert up.inbox_of(db, USER) == inbox
    assert account_made(db, USER)
    assert up.inbox_workspace_id(USER) not in await _listed(db)


async def test_an_account_whose_inbox_is_not_its_oldest_gets_no_second(db):
    _make(db, "")
    inbox = _make(db, "Inbox")
    assert up.inbox_of(db, USER) == inbox
    assert account_made(db, USER)
    assert up.inbox_workspace_id(USER) not in await _listed(db)
