"""A lineage's current version is read as one row, however many versions its edits left behind.

Every content edit writes a new version and keeps the one before it, archived, so a long-lived
artifact holds hundreds of versions. Each read of "the current version" (`head_of`, the newest by
root, the current one in a collection or the first of several, the light cone's lookup by root and
the type a create checks) asks the store for the newest live version, narrowed in SQL to the
collections it asks about, and parses that one doc: a page of roots costs one parsed doc per root.
"""
from __future__ import annotations

import json

import pytest

from mantle.db import backend
from mantle.db import lattice_api as api
from mantle.db import vertex
from mantle.entities.artifact import Artifact

pytestmark = pytest.mark.usefixtures("content_keys")

VERSIONS = 200


class _Counted:
    """`json` as the store module sees it, counting each doc it parses."""

    def __init__(self):
        self.count = 0

    def __getattr__(self, name):
        return getattr(json, name)

    def loads(self, *a, **k):
        self.count += 1
        return json.loads(*a, **k)


@pytest.fixture
def db(tmp_path):
    return api.open_database(str(tmp_path / "lineage.db"), origin="test-mantle")


@pytest.fixture
def parsed(monkeypatch):
    counted = _Counted()
    monkeypatch.setattr(vertex, "json", counted)
    return counted


def _lineage(db, root: str, collection: str) -> str:
    """A root edited `VERSIONS - 1` times; returns its live head's id."""
    api.create_artifact(db, Artifact(id=root, root_id=root, collection_id=collection,
                                     content="v0", content_type="text/plain", state="live",
                                     name=root, created_by="test-mantle"))
    head = root
    for i in range(1, VERSIONS):
        head = db.artifacts.revise(head, {"id": "%s-v%d" % (root, i), "name": "%s %d" % (root, i)})["id"]
    return head


@pytest.fixture
def roots(db):
    return {"root-a": _lineage(db, "root-a", "col-1"), "root-b": _lineage(db, "root-b", "col-2")}


def _once_each(parsed, read, n=1):
    parsed.count = 0
    got = read()
    assert parsed.count == n, parsed.count
    return got


def test_the_head_and_the_newest_by_root_parse_one_doc_per_root(db, roots, parsed):
    assert _once_each(parsed, lambda: db.artifacts.head_of("root-a"))["id"] == roots["root-a"]
    assert _once_each(parsed, lambda: backend.find_newest_by_root(db, "root-a"))["id"] == roots["root-a"]
    both = _once_each(parsed, lambda: backend.find_newest_by_roots(db, ["root-a", "root-b"]), 2)
    assert {r: d["id"] for r, d in both.items()} == roots


def test_the_current_version_in_a_collection_parses_one_doc_per_root(db, roots, parsed):
    in_one = _once_each(parsed, lambda: api.get_current_in_collection_many(db, "col-1", ["root-a", "root-b"]))
    assert {r: a.id for r, a in in_one.items()} == {"root-a": roots["root-a"]}
    first = _once_each(parsed, lambda: api.get_current_in_any_collection_many(
        db, ["root-a", "root-b"], ["col-2", "col-1"]), 2)
    assert {r: a.id for r, a in first.items()} == roots
    one = _once_each(parsed, lambda: api.get_current_in_any_collection(db, "root-b", ["col-9", "col-2"]))
    assert one.id == roots["root-b"]


def test_the_light_cone_and_a_create_read_the_current_version_as_one_doc(db, roots, parsed):
    from mantle.search.mantle.lightcone import _resolve_roots
    from mantle.services.on_create import _live_type
    out = {}
    _once_each(parsed, lambda: _resolve_roots(db, ["root-a", "root-b"], out), 2)
    assert {r: d["id"] for r, d in out.items()} == roots
    assert _once_each(parsed, lambda: _live_type(db, "root-a")) == "text/plain"


def test_a_lineage_whose_every_version_is_archived_has_no_current_version(db, roots):
    for row in db.artifacts.versions_of("root-b"):
        row["state"] = "archived"
        db.artifacts.put_artifact(row)
    assert db.artifacts.head_of("root-b") is None
    assert backend.find_newest_by_roots(db, ["root-a", "root-b"]).keys() == {"root-a"}
