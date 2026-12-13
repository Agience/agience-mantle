"""The core runs a workflow's ``closes`` rules, as the store path does: once an item moves into a
state that closes, each item linked to it by the rule's edge is written as the rule says. A waiter
that keeps nothing goes back to the queue's open state, one that kept its holder's state returns to
it, and an item that waits on something still open stays waiting."""
from __future__ import annotations

import os

import pytest

from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import type_offers

ITEM = "application/vnd.example.work-item+json"
FLOW = {
    "field": "state",
    "initial": "open",
    "states": {"open": {}, "working": {}, "waiting": {}, "done": {"closes": True}},
    "transitions": [
        {"from": "open", "to": "working"},
        {"from": "working", "to": "waiting"},
        {"from": "waiting", "to": "open"},
        {"from": "waiting", "to": "working"},
        {"from": "working", "to": "done"},
    ],
    "rules": [{"on": "closes", "wake": {"edge": "waits-on", "set": {"state": "open"}}}],
}


@pytest.fixture
def world(tmp_path):
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "workflow": FLOW}})
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    yield core, ann
    core.store.close()
    type_offers.set_definitions({})


def _item(ann, title):
    return ann.create(content_type=ITEM, context={"title": title})["id"]


def _move(ann, nid, *states):
    for state in states:
        ann.update(nid, context={**ann.read(nid)["context"], "state": state})


def _state(ann, nid):
    return ann.read(nid)["context"]["state"]


def test_an_item_waiting_on_another_opens_when_that_one_closes(world):
    _, ann = world
    a, b = _item(ann, "the fix"), _item(ann, "the check")
    ann.link(b, "waits-on", a)
    _move(ann, b, "working", "waiting")
    _move(ann, a, "working")
    assert _state(ann, b) == "waiting", "a move into a state that does not close wakes nothing"
    _move(ann, a, "done")
    assert _state(ann, b) == "open"


def test_only_what_waits_on_the_closed_item_wakes(world):
    _, ann = world
    a, other, b, c = (_item(ann, t) for t in ("a", "other", "b", "c"))
    ann.link(b, "waits-on", a)
    ann.link(c, "waits-on", other)
    for waiter in (b, c):
        _move(ann, waiter, "working", "waiting")
    _move(ann, a, "working", "done")
    assert (_state(ann, b), _state(ann, c)) == ("open", "waiting")
