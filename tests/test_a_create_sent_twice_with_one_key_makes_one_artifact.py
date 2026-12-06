"""A create sent twice with one `create_key` makes one artifact, titled as a keyless create is.

The id is derived from the caller and the key, so a second caller with the same key gets an
artifact of its own, and a key that is not a UUID is refused with 422.
"""
from __future__ import annotations

import json
import uuid

import pytest
from fastapi.responses import Response

from mantle.db import lattice_api as la
from mantle.routers import artifacts_router as artifacts
from mantle.services.acting_principal import acting_as

from .test_a_card_shared_alone_opens_for_its_reader import _auth, _req
from . import test_a_card_shared_alone_opens_for_its_reader as _card
from .test_there_is_no_promotion_state import OTHER, USER

#: The card test's node: a real store with the light-cone verifier.
db = _card.db

COLLECTION = "application/vnd.agience.collection+json"


async def _create(db, user, key):
    response = Response()
    with acting_as(user, principal_type="user"):
        made = await artifacts.create_artifact(
            request=_req(), response=response, auth=_auth(user), store_db=db,
            body=artifacts.CreateArtifactRequest(create_key=key))
    return made, response.status_code


def _title(made):
    context = made.get("context") or "{}"
    context = json.loads(context) if isinstance(context, str) else context
    return made.get("name") or context.get("title") or ""


def _owned(db, user):
    with acting_as(user, principal_type="user"):
        return la.get_collections_by_owner_and_type(db, user, COLLECTION)


async def test_the_same_key_twice_is_one_artifact_titled_untitled(db):
    key = str(uuid.uuid4())
    first, _ = await _create(db, USER, key)
    again, status = await _create(db, USER, key)

    assert again["id"] == first["id"]
    assert status == 200, "a repeat made nothing, so it answers 200"
    assert _title(first).startswith("Untitled"), first
    assert _title(again) == _title(first)
    assert [c.id for c in _owned(db, USER)] == [first["id"]]


async def test_another_caller_with_the_same_key_gets_its_own_artifact(db):
    key = str(uuid.uuid4())
    mine, _ = await _create(db, USER, key)
    theirs, _ = await _create(db, OTHER, key)

    assert theirs["id"] != mine["id"]
    assert [c.id for c in _owned(db, USER)] == [mine["id"]]
    assert [c.id for c in _owned(db, OTHER)] == [theirs["id"]]


@pytest.mark.parametrize("body", [
    {"create_key": "not-a-uuid"},
    {"create_key": str(uuid.uuid4()), "identity": "note:one"},
])
async def test_a_key_that_is_not_a_uuid_or_comes_with_an_identity_is_422(client, body):
    resp = await client.post("/artifacts", json=body)
    assert resp.status_code == 422, resp.text
