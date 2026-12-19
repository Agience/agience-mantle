"""A node's file is sealed under its root (Pharos §24), so a node moved to another home has its
file resealed under the new root with the rest of it: the file the node holds and the file each
kept version names. After the move both read, a kept version restores with its own file, the
chain still verifies, and the blobs sealed under the old root are erased once nothing names them."""
from __future__ import annotations

import os

import pytest

from mantle.core.service import Core
from mantle.core.store import Store
from mantle.db.content_cache import FileContentCache
from mantle.db.content_tier import TieredContentStore

DESK = "application/vnd.agience.collection+json"


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    cas = tmp_path / "cas"
    tier = TieredContentStore(FileContentCache(str(cas), key=os.urandom(32)))
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret, blobs=lambda: tier)
    ann = core.session("ann")
    a = ann.create(content_type=DESK, context={"title": "A"})["id"]
    b = ann.create(content_type=DESK, context={"title": "B"})["id"]
    yield core, ann, a, b, cas
    core.store.close()


def _blobs(cas) -> int:
    return sum(len(files) for _, _, files in os.walk(cas)) if cas.exists() else 0


def _move(ann, node, a, b):
    ann.place(b, node)
    ann.unplace(a, node)                   # its home was a: it moves to b, and is resealed


def test_a_moved_node_reads_its_file_and_restores_a_kept_version_s_file(world):
    core, ann, a, b, cas = world
    nid = ann.upload(a, filename="plan.pdf", content_type="application/pdf")["id"]
    ann.put_bytes(nid, b"the first take")
    ann.put_bytes(nid, b"the second take")
    held = _blobs(cas)
    assert held == 2
    old_refs = core.store.content_refs([nid])
    _move(ann, nid, a, b)
    assert core.store.node(nid).root_id == core.store.node(b).root_id
    assert ann.bytes_of(nid)[0] == b"the second take"
    assert not old_refs & core.store.content_refs([nid]), "every file is held at a new address"
    assert _blobs(cas) == held, "the blobs sealed under the old root are erased"
    first_take = ann.versions(nid)[0]["version"]
    ann.restore(nid, first_take)
    assert ann.bytes_of(nid)[0] == b"the first take"
    assert len(ann.chain(nid)) == 4


def test_a_moved_node_with_no_file_moves_as_before(world):
    core, ann, a, b, cas = world
    nid = ann.create(content_type="text/plain", context={"title": "Note"}, content="words",
                     parent=a)["id"]
    _move(ann, nid, a, b)
    assert ann.read(nid)["content"] == "words"
    assert _blobs(cas) == 0
