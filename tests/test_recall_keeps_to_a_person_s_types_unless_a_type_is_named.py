"""A type says who its artifacts are for (`"audience": "person"` or `"platform"`), inherited
through its lineage. A recall keeps to a person's types unless the query names a type with
`type:`, and `GET /type-definitions` hands each type's audience to the app, so the create list and
the Type filter read the same answer as recall.

A Markdown note and an Operator both carry the word searched for: the recall returns the note
alone, and returns the Operator when the query names its type. A node whose types declare no
audience recalls both, as it always has.
"""
from __future__ import annotations

import json

import pytest
from fastapi import Response

from mantle.routers import artifacts_router as artifacts
from mantle.routers import type_definitions_router as types_router
from mantle.services import type_offers
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _auth, _found
from .test_an_artifact_may_hold_its_content_by_reference import _req
from .test_there_is_no_promotion_state import USER, real_node

WORKSPACE_CT = "application/vnd.agience.workspace+json"
OPERATOR_CT = "application/vnd.agience.operator+json"
MARKDOWN_CT = "text/markdown"

DEFINITIONS = {
    "text/*": {"audience": "person", "ui": {"label": "Text"}},
    MARKDOWN_CT: {"inherits": ["text/*"], "ui": {"label": "Markdown"}},
    OPERATOR_CT: {"audience": "platform", "ui": {"label": "Operator"}},
    WORKSPACE_CT: {"audience": "person"},
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


@pytest.fixture
def typed():
    saved = dict(type_offers._definitions)
    type_offers.set_definitions({**saved, **DEFINITIONS})
    yield
    type_offers.set_definitions(saved)


async def _make(db, home, content_type, title):
    with acting_as(USER, principal_type="user"):
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(
                container_id=home, content_type=content_type, content="kumquat ledger " + title,
                context=json.dumps({"title": title})))
    return made["id"]


async def _two(db):
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Inbox").id
    note = await _make(db, home, MARKDOWN_CT, "Kumquat note")
    operator = await _make(db, home, OPERATOR_CT, "Kumquat operator")
    return note, operator


async def test_recall_returns_the_note_and_leaves_out_the_operator(db, typed):
    note, operator = await _two(db)
    found = await _found(db, "kumquat")
    assert note in found
    assert operator not in found, "a platform type's artifact came back in a person's recall"


async def test_naming_the_operator_s_type_returns_it(db, typed):
    note, operator = await _two(db)
    found = await _found(db, "kumquat type:" + OPERATOR_CT)
    assert operator in found and note not in found


async def test_the_recall_says_it_kept_to_a_person_s_types(db, typed):
    await _two(db)
    with acting_as(USER, principal_type="user"):
        result = await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text="kumquat"), auth=_auth(), store_db=db)
    applied = result["applied_filters"] if isinstance(result, dict) else result.applied_filters
    assert any(a.startswith("audience:person") for a in applied), applied


async def test_a_node_whose_types_declare_no_audience_recalls_both(db):
    note, operator = await _two(db)
    assert not type_offers.audiences_declared()
    assert {note, operator} <= await _found(db, "kumquat")


async def test_the_type_offers_mark_each_type_s_audience(typed):
    listed = await types_router.list_type_definitions(auth=_auth())
    by_type = {t.content_type: t for t in listed.types}
    assert by_type[MARKDOWN_CT].audience == "person", "Markdown inherits text/*'s audience"
    assert by_type[MARKDOWN_CT].label == "Markdown"
    assert by_type[OPERATOR_CT].audience == "platform"


def test_an_audience_that_is_not_one_is_refused():
    assert any("audience must be one of" in p
               for p in type_offers.validate_shape({"audience": "everyone"}))
    assert not type_offers.validate_shape({"audience": "person"})
