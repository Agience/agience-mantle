"""A persona edits a document's body on the person's behalf (Astra's `write_document`).

A narrowed delegation is given no content key, so its new body is sealed to the collection's drop
key, as a create by one is. The edit is stored, marked as a drop, carries no plaintext, and reads
back for the person, whose read re-keys it.
"""
from __future__ import annotations

import json

import pytest

from mantle.db import lattice_api
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import KeyPurpose, KeyRequest
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node

COLLECTION = "application/vnd.agience.collection+json"
ASTRA = "agience-server-astra"


@pytest.fixture
def db(tmp_path, monkeypatch):
    return real_node(tmp_path, monkeypatch)


def _document(db):
    with acting_as(USER, principal_type="user"):
        box = ws.create_container(db, USER, content_type=COLLECTION, name="Notes")
        wiring._build_oracle().get_or_create_collection_key(
            USER, box.id, KeyRequest(requester_id=USER, purpose=KeyPurpose.GRANT,
                                     requester_type="user", action="read", may_create=True))
        doc = ws.create_workspace_artifact(db, USER, box.id, context=json.dumps({"title": "Essay"}),
                                           content="first draft", content_type="text/markdown")
    return box, doc


def test_a_persona_s_edit_is_a_drop_and_reads_back_for_the_person(db):
    box, doc = _document(db)

    with acting_as(USER, principal_type="user", actor=ASTRA, narrowed=ASTRA, scope="persona:astra",
                   source="request"):
        ws.update_artifact(db, USER, box.id, doc.id, content="typed by the person")

    raw = db.artifacts.get_artifact(doc.id)
    assert raw.get("content_dropped") is True
    assert "typed by the person" not in json.dumps(raw)

    with acting_as(USER, principal_type="user"):
        assert lattice_api.get_artifact(db, doc.id).content == "typed by the person"


def test_the_person_s_own_edit_is_not_a_drop(db):
    box, doc = _document(db)

    with acting_as(USER, principal_type="user"):
        ws.update_artifact(db, USER, box.id, doc.id, content="second draft")

    assert not db.artifacts.get_artifact(doc.id).get("content_dropped")
