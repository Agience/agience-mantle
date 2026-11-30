"""The work-tracking type pack Crystal ships (`crystal/types/WORK-TRACKING.md`) runs a collection the
way a tracker runs a project: loaded into an empty collection it numbers each work item from the
collection's provider, takes one of each kind and each comment subtype, and refuses a bug without its
steps, a subtask without its parent, an edited comment and a changed reporter. Runs on a real node.

The pack is read from a Crystal checkout: `AGIENCE_CRYSTAL_TYPES`, else `agience-crystal` beside this
repo; with neither, the test is skipped.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api as store
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.services import type_offers
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_there_is_no_promotion_state import USER, real_node

TYPES = Path(os.environ.get("AGIENCE_CRYSTAL_TYPES")
             or Path(__file__).resolve().parents[2] / "agience-crystal" / "src" / "crystal" / "types")
PROVIDER = "application/vnd.agience.number-provider+json"


def ct(name):
    return f"application/vnd.agience.{name}+json"


WI, COMMENT = ct("work-item"), ct("comment")
KINDS = ("epic", "story", "task", "bug", "subtask")
BUG_FIELDS = {"steps": "open the board", "expected": "it loads", "actual": "it hangs", "where": "web"}
SUBTYPES = {"progress": {"done": "wrote the pack"}, "handoff": {"to": "tester", "next": "run it"},
            "blocker": {"blocked_on": "a review"}, "question": {"ask": "where does it live?"},
            "answer": {"answers": None}, "decision": {"decided": "Crystal builtins", "by": "lead"},
            "check": {"check": "tests", "outcome": "pass"}, "run": {"command": "pytest", "outcome": "pass"},
            "system": {"event": "state changed"}, "resolution": {"resolution": "done"},
            "correction": {"corrects": None}}


def _pack():
    if not TYPES.is_dir():
        pytest.skip(f"no Crystal types at {TYPES}")
    out = {}
    for path in TYPES.glob("application/vnd.agience.*/type.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        name = d["content_type"][len("application/vnd.agience."):-len("+json")]
        if name.split(".")[0] in ("work-item", "comment", "change", "workflow", "rule", "rule-run"):
            out[d["content_type"]] = d
    return out


@pytest.fixture
def db(tmp_path, monkeypatch):
    pack = _pack()
    for d in pack.values():
        assert not (type_offers.validate_field_rules(d.get("fields")) + type_offers.validate_shape(d)), \
            d["content_type"]
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({**pack, PROVIDER: {"content_type": PROVIDER, "on_create": {"does": "number"}}})
    yield database
    type_offers.set_definitions({})


def _create(db, col, content_type, title="t", **fields):
    ctx = {"content_type": content_type, "title": title, **fields}
    with acting_as(USER, principal_type="user"):
        return ws.create_workspace_artifact(db, USER, col, context=json.dumps(ctx), content=title,
                                            content_type=content_type)


def _ctx(db, artifact_id):
    with acting_as(USER, principal_type="user"):
        entity = store.get_artifact(db, artifact_id)
    return json.loads(entity.context) if isinstance(entity.context, str) else dict(entity.context)


def _update(db, artifact_id, **changes):
    with acting_as(USER, principal_type="user"):
        entity = store.get_artifact(db, artifact_id)
        ctx = json.loads(entity.context) if isinstance(entity.context, str) else dict(entity.context)
        ctx.update(changes)
        entity.context = json.dumps(ctx)
        store.update_artifact(db, entity)


def _refused(fn, *args, **kwargs) -> str:
    with pytest.raises(HTTPException) as refused:
        fn(*args, **kwargs)
    assert refused.value.status_code == 422
    return str(refused.value.detail)


def _edge(db, source, target, label):
    store.add_artifact_to_collection(db, source, target, relationship=label, origin=False)


@pytest.fixture
def col(db):
    with acting_as(USER, principal_type="user"):
        col = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Project").id
    provider = _create(db, col, PROVIDER, "WORK", prefix="WORK", width=0, last=0)
    _edge(db, col, provider.root_id, "numbered_by")
    return col


def _item(db, col, kind, **fields):
    extra = {**(BUG_FIELDS if kind == "bug" else {}), **fields}
    return _create(db, col, ct(f"work-item.{kind}"), kind, kind=kind, state="open", reporter="lead", **extra)


def test_the_pack_runs_an_empty_collection(db, col):
    epic = _item(db, col, "epic")
    items = {"epic": epic}
    for kind in KINDS[1:]:
        items[kind] = _item(db, col, kind, **({"parent": epic.root_id} if kind == "subtask" else {}))
    _edge(db, items["subtask"].root_id, epic.root_id, "parent")
    _edge(db, items["story"].root_id, epic.root_id, "in-epic")
    _edge(db, items["bug"].root_id, items["task"].root_id, "blocks")
    assert [_ctx(db, items[k].id)["number"] for k in KINDS] == [1, 2, 3, 4, 5]
    assert _ctx(db, items["bug"].id)["key"] == "WORK-4"

    first = None
    for name, fields in SUBTYPES.items():
        fields = {k: (v if v is not None else first.root_id) for k, v in fields.items()}
        c = _create(db, col, ct(f"comment.{name}"), name, body=name, author="lead",
                    created="2026-11-23T12:00:00Z", **fields)
        _edge(db, c.root_id, items["task"].root_id, "on")
        first = first or c
    change = _create(db, col, ct("change"), "state", field="state", **{"from": "open", "to": "done"},
                     author="lead", at="2026-11-23T12:00:00Z")
    _edge(db, change.root_id, items["task"].root_id, "on")
    _create(db, col, ct("workflow"), "flow", statuses=[{"name": "open", "category": "todo"}],
            transitions=[{"name": "finish", "from": "open", "to": "done"}])
    rule = _create(db, col, ct("rule"), "rule", trigger="ticket.opened", actions=[{"notify": "role"}])
    _create(db, col, ct("rule-run"), "run", rule=rule.root_id, at="2026-11-23T12:00:00Z", outcome="done")


def test_the_pack_refuses_what_a_tracker_refuses(db, col):
    assert "steps is required" in _refused(_item, db, col, "bug", steps="")
    assert "parent is required" in _refused(_item, db, col, "subtask")
    task = _item(db, col, "task")
    note = _create(db, col, ct("comment.progress"), "p", body="first", author="lead",
                   created="2026-11-23T12:00:00Z", done="x")
    assert "points to" in _refused(_edge, db, task.root_id, note.root_id, "parent")
    assert "body does not change once set" in _refused(_update, db, note.id, body="rewritten")
    assert "reporter does not change once set" in _refused(_update, db, task.id, reporter="someone")
    assert "kind must be one of bug" in _refused(_create, db, col, ct("work-item.bug"), "b", kind="task",
                                                 state="open", **BUG_FIELDS)
