"""A node moved to another home is resealed under that home's root whole: its record, every kept
version (whole or delta) and its stream's segments. So after the move it updates, its History reads
and verifies, and its stream reads, takes appends and finalises, as before the move."""
from __future__ import annotations

import os

import pytest

from mantle.core.service import Core
from mantle.core.store import Store

DESK = "application/vnd.agience.collection+json"
BODY = "\n".join(f"Line {i} of the plan." for i in range(200))


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    ann = core.session("ann")
    a = ann.create(content_type=DESK, context={"title": "A"})["id"]
    b = ann.create(content_type=DESK, context={"title": "B"})["id"]
    yield core, ann, a, b
    core.store.close()


def _move(ann, node, a, b):
    ann.place(b, node)
    ann.unplace(a, node)                   # its home was a: it moves to b, and is resealed


def test_a_moved_node_with_history_updates_and_reads_every_version(world):
    core, ann, a, b = world
    nid = ann.create(content_type="text/markdown", context={"title": "v1"}, content=BODY,
                     parent=a)["id"]
    ann.update(nid, context={"title": "v2"}, content=BODY + "\nmore")
    ann.update(nid, context={"title": "v3"}, content=BODY + "\nmore again")
    assert any(base for _, _, base in core.store.kept_versions(nid))   # a delta is kept
    before = [(v["version"], ann.version(nid, v["version"])["content"]) for v in ann.versions(nid)]
    _move(ann, nid, a, b)
    assert core.store.node(nid).root_id == core.store.node(b).root_id
    assert [(v, ann.version(nid, v)["content"]) for v, _ in before] == before
    ann.update(nid, context={"title": "v4"}, content=BODY + "\nafter the move")
    assert [v["title"] for v in ann.versions(nid)][:1] == ["v3"]
    assert len(ann.chain(nid)) == 4


def test_a_moved_open_stream_reads_appends_and_finalises(world):
    core, ann, a, b = world
    nid = ann.create(content_type="text/plain", context={"title": "Log"}, parent=a)["id"]
    ann.append(nid, "first line")
    ann.append(nid, "second line")
    was = ann.read(nid)["content"]
    _move(ann, nid, a, b)
    assert ann.read(nid)["content"] == was
    ann.append(nid, "third line")
    grown = ann.read(nid)["content"]
    assert grown.startswith(was) and grown.endswith("third line")
    ann.finalise(nid)
    assert ann.read(nid)["content"] == grown

