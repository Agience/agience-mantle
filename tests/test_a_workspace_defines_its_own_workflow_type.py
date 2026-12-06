"""A workspace's owner defines a content type for that workspace alone, workflow block included,
as a type artifact in the workspace. No persona is enrolled and no platform definition changes.

An artifact of that type in the workspace moves its state only by the workspace type's
transitions; the same content type in another workspace is untouched. Only a person who holds
admin on the workspace defines one, a malformed workflow is refused, and a type the platform
defines (builtin or a persona's) is not redefined. Runs on a real node."""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from mantle.services import type_offers, workflow
from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE

from .test_a_type_s_workflow_guards_its_state import (
    FLOW, _create, _refused, _space, _status, _update)
from .test_there_is_no_promotion_state import OTHER, real_node

TICKET = "application/vnd.example.ticket+json"
PLATFORM = "application/vnd.example.platform-note+json"


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({PLATFORM: {"content_type": PLATFORM}})
    yield database
    type_offers.set_definitions({})


async def _define(db, space, target=TICKET, flow=FLOW, user=None):
    from .test_there_is_no_promotion_state import USER
    return await _create(db, space, user=user or USER, content_type=TYPE_DEFINITION_CONTENT_TYPE,
                         target_content_type=target,
                         definition={"content_type": target, "workflow": flow})


async def _status_error(call):
    with pytest.raises(HTTPException) as e:
        await call
    return e.value.status_code, str(e.value.detail)


async def test_the_workspace_type_guards_its_artifacts_and_no_other_workspace(db):
    mine, theirs = _space(db), _space(db)
    await _define(db, mine)
    t = (await _create(db, mine))["id"]
    assert _status(db, t) == "open", "a create takes the workspace type's initial state"
    await _refused(_update(db, t, status="working"), "it needs assignee")
    await _refused(_update(db, t, status="done"), "no transition")
    await _update(db, t, status="working", assignee="sam")
    assert _status(db, t) == "working"

    other = (await _create(db, theirs, status="anything"))["id"]
    await _update(db, other, status="done")
    assert _status(db, other) == "done", "the same content type in another workspace is free"


async def test_a_collection_inside_the_workspace_keeps_its_type(db):
    space = _space(db)
    await _define(db, space)
    inner = (await _create(db, space, content_type="application/vnd.agience.collection+json"))["id"]
    t = (await _create(db, inner))["id"]
    await _refused(_update(db, t, status="done"), "no transition")


async def test_only_an_admin_of_the_workspace_defines_its_type(db):
    """OTHER may create, read and update in the workspace, but holds no admin there."""
    import uuid

    from mantle.attenuation import ACTIONS
    from mantle.db import lattice_api as la
    from mantle.entities.grant import Grant
    from mantle.services.acting_principal import acting_as
    from mantle.services.grant_service import effective_flags
    from .test_there_is_no_promotion_state import USER
    space = _space(db)
    with acting_as(USER, principal_type="user"):
        la.create_grant(db, Grant(id=str(uuid.uuid4()), resource_id=space, grantee_type="user",
                                  grantee_id=OTHER, granted_by=USER, effect="allow",
                                  state=Grant.STATE_ACTIVE,
                                  **{f"can_{a}": a in ("create", "read", "update") for a in ACTIONS}))
    assert effective_flags(db, OTHER, space).get("can_create")
    assert not effective_flags(db, OTHER, space).get("can_admin")
    status, detail = await _status_error(_define(db, space, user=OTHER))
    assert status == 403 and "admin" in detail, detail
    await _create(db, space, user=OTHER, status="anything")


async def test_a_malformed_workflow_is_refused(db):
    space = _space(db)
    status, detail = await _status_error(
        _define(db, space, flow={**FLOW, "initial": "nowhere"}))
    assert status == 422 and "initial" in detail, detail


async def test_a_platform_type_is_not_redefined(db):
    space = _space(db)
    status, detail = await _status_error(_define(db, space, target=PLATFORM))
    assert status == 409 and "platform" in detail, detail
    assert workflow.workflow_of(PLATFORM) is None
