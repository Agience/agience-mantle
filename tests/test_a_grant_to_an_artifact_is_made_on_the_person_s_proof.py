"""A grant to an artifact is made here on the person's proof, as any direct grant is.

An artifact's grant on another (the child is the resource, the parent the grantee) goes through
`POST /grants/prepare`, the person's proof and `POST /grants` with `grantee_type` `artifact`
unchanged, and by the ledger's own rule: allow only, of create, read, update, invoke or add, by one
who holds each on the child and update on the parent. Admin on the child is not what it asks. The
parent is never a principal: a person granted on the parent gains nothing on the child through it.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.entities.grant import Grant
from mantle.routers import grants_router
from mantle.routers.grants_router import CreateGrantRequest
from .test_a_grant_change_carries_the_person_s_proof import _Authority
from .test_grants_are_managed_through_mcp import (  # noqa: F401  (fixtures)
    ARTIFACT, CONTAINER, OWNER, READER, _allowed, _user, ledger, store)

pytestmark = pytest.mark.usefixtures("content_keys")

PARENT = "artifact-parent"
EDITOR = "user-editor"


@pytest.fixture
def world(store):
    lattice_api.create_artifact(store, Artifact(
        id=PARENT, root_id=PARENT, collection_id=CONTAINER, name="agent", content="",
        created_by=OWNER, modified_by=OWNER))
    lattice_api.add_artifact_to_collection(store, CONTAINER, PARENT)
    # The editor holds read and update on the child and update on the parent, and no admin.
    for gid, res in (("g-ed-child", ARTIFACT), ("g-ed-parent", PARENT)):
        lattice_api.create_grant(store, Grant(
            id=gid, resource_id=res, grantee_type="user", grantee_id=EDITOR, granted_by=OWNER,
            can_read=True, can_update=True, state="active"))
    return store


def _body(**kw):
    kw.setdefault("can_read", True)
    return CreateGrantRequest(resource_id=ARTIFACT, grantee_id=PARENT,
                              grantee_type="artifact", **kw)


def _make(store, authority, who=EDITOR, **kw):
    prepared = asyncio.run(grants_router.prepare_grant_endpoint(_body(**kw), _user(who), store))
    assert prepared["entry"]["grantee_type"] == "artifact"
    return asyncio.run(grants_router.create_grant_endpoint(
        _body(grant_id=prepared["grant_id"], proof=authority.prove(prepared["entry"]), **kw),
        _user(who), store))


@pytest.mark.parametrize("mode", ["record", "enforce"])
def test_an_artifact_grant_is_made_on_the_proof_without_admin(world, ledger, mode):
    authority = ledger(_Authority(), mode)
    made = _make(world, authority, can_update=True)
    sent, proof = authority.entries[-1]
    assert sent["grantee_type"] == "artifact" and sent["grantee_id"] == PARENT
    assert sent["resource_id"] == ARTIFACT and proof == {"person": "proof-0"}
    assert made["grantee_type"] == "artifact"


@pytest.mark.parametrize("action", ["delete", "evict", "share", "admin"])
def test_the_caps_refuse_what_an_artifact_never_holds(world, ledger, action):
    ledger(_Authority(), "enforce")
    with pytest.raises(HTTPException) as e:
        asyncio.run(grants_router.prepare_grant_endpoint(
            _body(**{f"can_{action}": True}), _user(OWNER), world))
    assert e.value.status_code == 400


def test_an_artifact_deny_is_refused(world, ledger):
    ledger(_Authority(), "enforce")
    with pytest.raises(HTTPException) as e:
        asyncio.run(grants_router.prepare_grant_endpoint(_body(effect="deny"), _user(OWNER), world))
    assert e.value.status_code == 400


def test_one_who_lacks_the_action_on_the_child_or_update_on_the_parent_makes_none(world, ledger):
    ledger(_Authority(), "enforce")
    with pytest.raises(HTTPException) as e:
        asyncio.run(grants_router.prepare_grant_endpoint(
            _body(can_invoke=True), _user(EDITOR), world))
    assert e.value.status_code == 403 and "child" in e.value.detail
    with pytest.raises(HTTPException) as e:
        asyncio.run(grants_router.prepare_grant_endpoint(_body(), _user(READER), world))
    assert e.value.status_code == 403


def test_a_person_granted_on_the_parent_gains_nothing_on_the_child(world, ledger):
    lattice_api.create_grant(world, Grant(
        id="g-other-parent", resource_id=PARENT, grantee_type="user", grantee_id="user-other",
        granted_by=OWNER, can_read=True, can_update=True, state="active"))
    authority = ledger(_Authority(), "record")
    assert not _allowed(world, _user("user-other"), "read", ARTIFACT)
    _make(world, authority, can_update=True)
    assert not _allowed(world, _user("user-other"), "read", ARTIFACT)
    assert not _allowed(world, _user(PARENT), "read", ARTIFACT)


@pytest.mark.parametrize("mode", ["record", "enforce"])
def test_one_who_reaches_the_child_and_parent_through_their_container_makes_it(world, ledger, mode):
    """A person's actions on the artifacts in their workspace come from their grant on the
    workspace, not from a grant on each artifact. Holding invoke on the child and update on the
    parent that way is holding them, as Origin's rule reads it (`rc.reaches`), and the grant keeps
    every action asked: a workflow saved in a workspace holds invoke on each step's operator."""
    authority = ledger(_Authority(), mode)
    from mantle.services import grant_service
    # No grant on the artifact itself: invoke is held through the workspace (architecture §51).
    assert grant_service.effective_flags(world, OWNER, ARTIFACT)["can_invoke"]
    made = _make(world, authority, who=OWNER, can_invoke=True, can_read=False)
    sent, _proof = authority.entries[-1]
    assert sent["actions"] == ["invoke"]
    assert made["can_invoke"] is True and made["grantee_type"] == "artifact"
