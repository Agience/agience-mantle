"""A type says what its artifacts hold, and every create, update and link is checked against it.

Each field key (``type``, ``required``, ``immutable``, ``values``, ``min``, ``max``) comes from the
nearest type in the lineage that declares it; ``closed`` refuses a field the lineage does not name;
``edges`` names the links an artifact may make. A refusal names the field. A type that declares
none of it writes as it always did. Runs on a real node.
"""
from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api as store
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.services import type_offers
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node

TASK = "application/vnd.example.task+json"
BUG = "application/vnd.example.bug+json"
PERSON = "application/vnd.example.person+json"
NOTE = "application/vnd.example.note+json"

DEFINITIONS = {
    TASK: {"content_type": TASK, "closed": True,
           "fields": {"status": {"type": "enum", "values": ["open", "done"], "required": True},
                      "points": {"type": "int", "min": 0, "max": 13},
                      "ref": {"type": "text", "immutable": True},
                      "tags": {"type": "list"}},
           "edges": {"assigned_to": [PERSON], "see": []}},
    BUG: {"content_type": BUG, "inherits": [TASK],
          "fields": {"severity": {"type": "enum", "values": ["low", "high"]}}},
    PERSON: {"content_type": PERSON},
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions(DEFINITIONS)
    yield database
    type_offers.set_definitions({})


@pytest.fixture
def col(db):
    with acting_as(USER, principal_type="user"):
        return ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Work").id


def _create(db, col, content_type, title="t", **fields):
    ctx = {"content_type": content_type, "title": title, **fields}
    with acting_as(USER, principal_type="user"):
        return ws.create_workspace_artifact(db, USER, col, context=json.dumps(ctx), content=title,
                                            content_type=content_type)


def _refused(fn, *args, **kwargs) -> str:
    with pytest.raises(HTTPException) as refused:
        fn(*args, **kwargs)
    assert refused.value.status_code == 422
    return str(refused.value.detail)


def _update(db, artifact_id, **changes):
    with acting_as(USER, principal_type="user"):
        entity = store.get_artifact(db, artifact_id)
        ctx = json.loads(entity.context) if isinstance(entity.context, str) else dict(entity.context)
        for k, v in changes.items():
            if v is None:
                ctx.pop(k, None)
            else:
                ctx[k] = v
        entity.context = json.dumps(ctx)
        store.update_artifact(db, entity)


def _ctx(db, artifact_id):
    with acting_as(USER, principal_type="user"):
        entity = store.get_artifact(db, artifact_id)
    return json.loads(entity.context) if isinstance(entity.context, str) else dict(entity.context)


def test_a_child_type_keeps_its_parents_required_field(db, col):
    assert "status is required" in _refused(_create, db, col, BUG, severity="high")
    bug = _create(db, col, BUG, status="open", severity="high")
    assert _ctx(db, bug.id)["status"] == "open"


def test_each_declared_rule_refuses_naming_the_field(db, col):
    assert "colour is not a field" in _refused(_create, db, col, TASK, status="open", colour="red")
    assert "status must be one of open, done" in _refused(_create, db, col, TASK, status="later")
    assert "points must be at most 13" in _refused(_create, db, col, TASK, status="open", points=21)
    assert "points must be at least 0" in _refused(_create, db, col, TASK, status="open", points=-1)
    assert "points must be a whole number" in _refused(_create, db, col, TASK, status="open",
                                                       points="3")
    assert "tags must be a list" in _refused(_create, db, col, TASK, status="open", tags="x")
    assert "severity must be one of low, high" in _refused(_create, db, col, BUG, status="open",
                                                           severity="mid")


def test_an_immutable_field_does_not_change_and_is_kept_when_left_out(db, col):
    task = _create(db, col, TASK, status="open", ref="T-1")
    assert "ref does not change once set" in _refused(_update, db, task.id, ref="T-2")
    _update(db, task.id, ref=None, status="done")
    ctx = _ctx(db, task.id)
    assert (ctx["ref"], ctx["status"]) == ("T-1", "done")
    assert "status is required" in _refused(_update, db, task.id, status="")
    assert "points must be at most 13" in _refused(_update, db, task.id, points=99)


def test_an_edge_the_type_does_not_allow_is_refused(db, col):
    task = _create(db, col, TASK, status="open")
    person = _create(db, col, PERSON, "Ann")
    note = _create(db, col, NOTE, "n")
    store.add_artifact_to_collection(db, task.root_id, person.root_id, relationship="assigned_to",
                                     origin=False)
    store.add_artifact_to_collection(db, task.root_id, note.root_id, relationship="see", origin=False)
    assert "points to " + PERSON in _refused(store.add_artifact_to_collection, db, task.root_id,
                                             note.root_id, relationship="assigned_to", origin=False)
    assert "makes no blocks edge" in _refused(store.add_artifact_to_collection, db, task.root_id,
                                              person.root_id, relationship="blocks", origin=False)
    store.add_artifact_to_collection(db, note.root_id, task.root_id, relationship="blocks",
                                     origin=False)   # an untyped source links as it always did


def test_an_untyped_artifact_writes_as_before(db, col):
    note = _create(db, col, NOTE, "n", anything="goes", points="many")
    _update(db, note.id, anything=None, more=[1, 2])
    ctx = _ctx(db, note.id)
    assert ctx["points"] == "many" and ctx["more"] == [1, 2] and "anything" not in ctx


def test_a_definition_with_a_malformed_rule_is_refused_on_publish():
    assert type_offers.validate_field_rules({"s": {"type": "enum"}})
    assert type_offers.validate_field_rules({"n": {"type": "int", "min": 5, "max": 1}})
    assert type_offers.validate_field_rules({"n": {"type": "text", "values": ["a"]}})
    assert type_offers.validate_field_rules({"n": {"type": "colour"}})
    assert type_offers.validate_shape({"edges": {"to": "x"}, "closed": "yes"}) == [
        "closed must be true or false", "edges.to must list the content types it may point to"]
    assert type_offers.validate_field_rules(DEFINITIONS[TASK]["fields"]) == []
