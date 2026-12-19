"""Every write that keeps a version prunes the node's History, whoever writes it: an update, and a
rule that changes the node in another node's create (a counter that numbers each item made). The
number kept is the node's own setting, its context's ``keep_versions`` (0 keeps every version),
and the core's default for a node that sets none."""
from __future__ import annotations

import os

import pytest

from mantle.core import history
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import type_offers

ITEM = "application/vnd.example.backlog-item+json"
NUMBERS = "application/vnd.example.number-provider+json"


@pytest.fixture
def world(tmp_path):
    type_offers.set_definitions({
        ITEM: {"content_type": ITEM, "fields": {
            "number": {"on_create": {"from_edge": "numbered_by", "key": "key"}}}},
        NUMBERS: {"content_type": NUMBERS, "on_create": {"does": "number"}},
    })
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield core, core.session("ann")
    core.store.close()
    type_offers.set_definitions({})


def _rows(core, nid):
    return core.store.connect().execute(
        "SELECT count(*) FROM chain WHERE node_id = ?", (nid,)).fetchone()[0]


def _keeps(core, nid, n):
    """The node keeps its newest ``n`` versions and at most one more, the whole one they are
    taken against, and nothing past them."""
    return n <= _rows(core, nid) <= n + 1 and core.store.versions_past(nid, n) == []


def _edits(ann, nid, n):
    for i in range(n):
        ann.update(nid, content=f"draft {i}")


def test_a_node_changed_only_by_rules_keeps_no_more_than_its_number(world, monkeypatch):
    core, ann = world
    monkeypatch.setattr(history, "KEEP", 3)
    ws = ann.create(content_type="text/markdown", context={"title": "Board"})["id"]
    counter = ann.create(content_type=NUMBERS, context={"prefix": "W", "width": 3, "last": 0},
                         parent=ws)["id"]
    ann.link(ws, "numbered_by", counter)
    for n in range(10):
        ann.create(content_type=ITEM, context={"title": f"item {n}"}, parent=ws)
    assert ann.read(counter)["context"]["last"] == 10
    assert _keeps(core, counter, 3)
    assert ann.chain(counter)                          # a pruned History still verifies


def test_a_node_keeps_its_own_number_of_versions(world, monkeypatch):
    core, ann = world
    monkeypatch.setattr(history, "KEEP", 1000)
    few = ann.create(content_type="text/markdown", context={"title": "Few", "keep_versions": 2})["id"]
    _edits(ann, few, 8)
    assert _keeps(core, few, 2)
    monkeypatch.setattr(history, "KEEP", 2)
    every = ann.create(content_type="text/markdown",
                       context={"title": "Every", "keep_versions": 0})["id"]
    plain = ann.create(content_type="text/markdown", context={"title": "Plain"})["id"]
    _edits(ann, every, 8)
    _edits(ann, plain, 8)
    assert _rows(core, every) == 8
    assert _keeps(core, plain, 2)


@pytest.mark.parametrize("setting", [-1, "3", True, 2.5])
def test_a_setting_that_is_not_a_whole_number_keeps_the_default(world, monkeypatch, setting):
    core, ann = world
    monkeypatch.setattr(history, "KEEP", 2)
    nid = ann.create(content_type="text/markdown",
                     context={"title": "Odd", "keep_versions": setting})["id"]
    _edits(ann, nid, 5)
    assert _keeps(core, nid, 2)
