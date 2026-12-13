"""The core runs a type's timed workflow rules (`Core.fire_rules`), as the store path does: a stall
check is a ``stays`` rule on the held state that hands an item back once it has been held and
unchanged past its limit, and a dated wait is a ``due`` rule that reopens an item at the time in its
own field. A write that keeps the state starts the stall clock again, so only a stalled holder
loses the item. The clock the rules read is the test's own."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import type_offers, workflow

ITEM = "application/vnd.example.work-item+json"
LIMIT = 3600
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "waiting": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "open", "name": "hand back"},
        {"from": "working", "to": "waiting"},
        {"from": "waiting", "to": "open"},
        {"from": "working", "to": "done"},
    ],
    "rules": [
        {"on": "stays", "stays": {"state": "working", "seconds": LIMIT, "set": {"state": "open"}}},
        {"on": "due", "due": {"field": "wake_at", "to": "open"}},
    ],
}
DEFINITION = {"content_type": ITEM, "workflow": FLOW, "fields": {
    "holder": {"on_update": {"stamp": "caller", "when": "state", "to": ["working"]}}}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    type_offers.set_definitions({ITEM: DEFINITION})
    clock = [1_800_000_000.0]
    monkeypatch.setattr(workflow, "_now", lambda: clock[0])
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    nid = ann.create(content_type=ITEM, context={"title": "t"})["id"]
    yield core, ann, nid, clock
    core.store.close()
    type_offers.set_definitions({})


def _ctx(ann, nid):
    return ann.read(nid)["context"]


def _write(ann, nid, **fields):
    ann.update(nid, context={**_ctx(ann, nid), **fields})


def _iso(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat()


def test_a_held_item_unchanged_past_its_limit_is_handed_back_and_not_before(world):
    core, ann, nid, clock = world
    _write(ann, nid, state="working")
    assert _ctx(ann, nid)["holder"] == "ann"
    clock[0] += LIMIT - 1
    assert core.fire_rules() == {"stays": 0, "due": 0}
    assert _ctx(ann, nid)["state"] == "working"
    clock[0] += 2
    assert core.fire_rules() == {"stays": 1, "due": 0}
    assert _ctx(ann, nid)["state"] == "open"
    assert core.fire_rules() == {"stays": 0, "due": 0}


def test_a_write_while_held_starts_the_stall_clock_again(world):
    core, ann, nid, clock = world
    _write(ann, nid, state="working")
    clock[0] += LIMIT - 600
    _write(ann, nid, note="still at it")
    clock[0] += 601
    assert core.fire_rules()["stays"] == 0
    assert _ctx(ann, nid)["state"] == "working"
    clock[0] += LIMIT
    assert core.fire_rules()["stays"] == 1
    assert _ctx(ann, nid)["state"] == "open"


def test_a_dated_wait_reopens_its_item_at_its_time_and_clears_the_time(world):
    core, ann, nid, clock = world
    _write(ann, nid, state="working")
    _write(ann, nid, state="waiting", wake_at=_iso(clock[0] + 600))
    clock[0] += 599
    assert core.fire_rules()["due"] == 0
    assert _ctx(ann, nid)["state"] == "waiting"
    clock[0] += 2
    assert core.fire_rules()["due"] == 1
    ctx = _ctx(ann, nid)
    assert ctx["state"] == "open" and not ctx.get("wake_at")


def test_an_item_that_leaves_the_held_state_is_not_handed_back(world):
    core, ann, nid, clock = world
    _write(ann, nid, state="working")
    _write(ann, nid, state="done")
    clock[0] += LIMIT + 1
    assert core.fire_rules()["stays"] == 0
    assert _ctx(ann, nid)["state"] == "done"
