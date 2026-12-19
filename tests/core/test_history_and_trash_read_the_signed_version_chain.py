"""History, Trash and restore read a node's signed version chain on the core, and the core keeps no
side table of replaced records or of what is archived: History walks the chain from the head, a
restore writes a new version whose parent is the head, and putting a node in Trash, keeping it
archived or taking it back out is a version too, whose record says who did it and when. A core
file from before the chain is folded into it when it opens, and the release migration signs and
links what it folded."""
from __future__ import annotations

import os
import sqlite3

import pytest

from mantle.core.seal import Seal, digest
from mantle.core.service import Core
from mantle.core.store import Store
from mantle.system.sign_core_versions import CUSTODIAN, sign_core_versions


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    path = str(tmp_path / "core.db")
    core = Core(Store(path), lambda: secret)
    yield core, path, secret
    core.store.close()


def _head(core, node_id):
    n = core.store.node(node_id)
    return Seal(core.secret).open(n.root_id, n.id, n.sealed)


def _tables(path):
    cx = sqlite3.connect(path)
    try:
        return {r for (r,) in cx.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    finally:
        cx.close()


def test_history_lists_the_chain_and_a_restore_names_the_head(world):
    core, path, _ = world
    ann = core.session("ann")
    nid = ann.create(content_type="text/plain", context={"title": "v1"}, content="one")["id"]
    first = ann.read(nid)["version"]
    ann.update(nid, context={"title": "v2"}, content="two")
    ann.update(nid, context={"title": "v3"}, content="three")

    items = ann.versions(nid)
    assert [(i["title"], i["signed_by"]) for i in items] == [("v2", "ann"), ("v1", "ann")]
    assert items[-1]["version"] == first, "a version keeps the id it was read under"

    head = _head(core, nid)
    ann.restore(nid, first)
    restored = _head(core, nid)
    assert (restored["content"], restored["parent"], restored["signed_by"]) == \
        ("one", digest(head), "ann"), "a restore is a new version whose parent is the head"
    assert [i["title"] for i in ann.versions(nid)] == ["v3", "v2", "v1"]
    assert len(ann.chain(nid)) == 4
    assert not {"versions", "archived"} & _tables(path), "no side table is left"


def test_trash_and_archive_are_versions_of_the_chain(world):
    core, _, _ = world
    ann = core.session("ann")
    desk = ann.create(content_type="application/vnd.agience.workspace+json",
                      context={"title": "Desk"})["id"]
    nid = ann.create(content_type="text/plain", context={"title": "note"}, content="x",
                     parent=desk)["id"]

    ann.trash(nid)
    trashed = _head(core, nid)
    assert trashed["archived"]["by"] == "ann" and trashed["archived"]["kept"] is False
    assert trashed["signed_by"] == "ann"
    assert [t["id"] for t in ann.trashed()] == [nid], "Trash is read from the chain's head"
    assert core.store.archived_before(trashed["archived"]["at"] + 1) == [(nid, "ann")]

    ann.update(nid, context={"title": "still in Trash"})
    assert _head(core, nid)["archived"] == trashed["archived"], "a write keeps the node in Trash"
    assert [t["id"] for t in ann.trashed()] == [nid]

    ann.untrash(nid)
    assert "archived" not in _head(core, nid)
    assert ann.trashed() == []
    ann.archive(nid)
    assert _head(core, nid)["archived"]["kept"] is True
    assert [i["id"] for i in ann.list(desk, archived=True)["items"]] == [nid]
    ann.unarchive(nid)
    assert "archived" not in _head(core, nid)
    titles = [i["title"] for i in ann.versions(nid)]
    assert len(titles) == 5, "each move in and out of Trash or the archive is a version"
    assert len(ann.chain(nid)) == 6


def test_a_core_file_from_before_the_chain_is_folded_in_and_signed(world):
    core, path, secret = world
    seal = Seal(core.secret)
    core.store.close()
    cx = sqlite3.connect(path, isolation_level=None)
    cx.executescript("""
        DROP TABLE chain;
        CREATE TABLE versions (node_id TEXT NOT NULL, version TEXT NOT NULL, at REAL NOT NULL,
                               sealed BLOB, content_ref TEXT, PRIMARY KEY (node_id, version));
        CREATE TABLE archived (node_id TEXT PRIMARY KEY, at REAL NOT NULL, by TEXT NOT NULL,
                               kept INTEGER NOT NULL DEFAULT 0);
    """)
    rec = lambda title: {"context": {"title": title}, "content": title, "created_by": "ann"}  # noqa: E731
    cx.execute("INSERT INTO nodes (id, root_id, content_type, created_at, updated_at, sealed) "
               "VALUES ('old', 'old', 'text/plain', 1, 3, ?)", (seal.seal("old", "old", rec("c")),))
    cx.executemany("INSERT INTO versions VALUES ('old', ?, ?, ?, NULL)",
                   [("va", 1.0, seal.seal("old", "old", rec("a"))),
                    ("vb", 2.0, seal.seal("old", "old", rec("b")))])
    cx.execute("INSERT INTO archived VALUES ('old', 5.0, 'ann', 0)")
    cx.execute("INSERT INTO grants VALUES ('own:old', 'ann', 'old', 1023, 'active')")
    cx.close()

    core = Core(Store(path), lambda: secret)
    try:
        assert not {"versions", "archived"} & _tables(path)
        assert core.store.archived_by("ann") == ["old"], "what was in Trash still is"
        assert core.session("ann").versions("old") == [], "nothing lists until it is signed"

        assert sign_core_versions(core) == {"signed": 1, "versions": 2, "detached": 0, "kept": 0}
        ann = core.session("ann")
        assert [(i["version"], i["title"], i["signed_by"]) for i in ann.versions("old")] == \
            [("vb", "b", CUSTODIAN), ("va", "a", CUSTODIAN)]
        head = _head(core, "old")
        assert head["archived"] == {"by": "ann", "at": 5.0, "kept": False}
        assert len(ann.chain("old")) == 3
        assert sign_core_versions(core) == {"signed": 0, "versions": 0, "detached": 0, "kept": 1}
    finally:
        core.store.close()
