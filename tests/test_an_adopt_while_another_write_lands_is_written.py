"""`on_create.adopt` writes its numbers in one transaction, co-signed as one store call
(`lattice_api.cosigned_write`). With an authority installed, an adopt whose writes change reach is
asked of Origin with no lock held: another writer landing anywhere in the store meanwhile neither
refuses it nor makes it ask again, and the numbers, the stripped titles and the provider's counter
are written once.

Runs on the real node of `test_a_number_comes_from_its_provider`; Origin is the stand-in of
`test_reach_changes_go_to_origin`.
"""
from __future__ import annotations

import pytest

from mantle.db import lattice_api as store
from mantle.db import reach_journal
from mantle.services import on_create, type_offers
from mantle.services.acting_principal import ForwardedCredential, acting_as

from .test_a_number_comes_from_its_provider import (
    ITEM, PATTERN, PLAIN, PROVIDER, RULE, USER, _ctx, _imported)
from .test_reach_changes_go_to_origin import OriginWithAWriterMeanwhile, _install
from .test_there_is_no_promotion_state import real_node

SHELF = "shelf-1"


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({
        ITEM: {"content_type": ITEM, "fields": {"number": RULE}},
        PLAIN: {"content_type": PLAIN},
        PROVIDER: {"content_type": PROVIDER, "on_create": {"does": "number"}},
    })
    yield database
    type_offers.set_definitions({})


def _files_each_update_on_a_shelf(monkeypatch, db):
    """Each update adopt makes also files the item on a shelf: a containment edge, a change to
    reach."""
    real = store.update_artifact

    def update_and_file(_db, entity):
        out = real(_db, entity)
        _db.graph.add_edges([(SHELF, entity.root_id, "contains", {"is_origin": 0})])
        return out

    monkeypatch.setattr(store, "update_artifact", update_and_file)


def _on_shelf(db, root):
    return any(e.get("src") == SHELF for e in db.graph.edges_of(root, direction="in") or [])


def test_an_adopt_that_changes_reach_while_another_write_lands_is_written(db, monkeypatch):
    col, provider, items = _imported(db, ["ISSUE-3: one", "ISSUE-12: two", "TASK-4: theirs"])
    db.artifacts.put_artifact({"id": SHELF, "state": "live"})
    _files_each_update_on_a_shelf(monkeypatch, db)
    origin = _install(OriginWithAWriterMeanwhile(db, lambda n: db.artifacts.put_artifact(
        {"id": f"plain-{n}", "state": "live"})), "enforce")

    with acting_as(USER, principal_type="user", source="request",
                   credential=ForwardedCredential("user-token")):
        report = on_create.adopt(db, provider, col, PATTERN, dry_run=False)

    assert db.artifacts.get_artifact("plain-1"), "the other writer landed during the ask"
    assert sorted(c["key"] for c in report["changes"]) == ["ISSUE-12", "ISSUE-3"]
    one, two = _ctx(db, items[0].id), _ctx(db, items[1].id)
    assert (one["number"], one["key"], one["title"]) == (3, "ISSUE-3", "one")
    assert (two["number"], two["key"], two["title"]) == (12, "ISSUE-12", "two")
    assert "number" not in _ctx(db, items[2].id)
    assert _ctx(db, provider)["last"] == 12, "the counter moved once, with the numbers"
    assert _on_shelf(db, items[0].root_id) and _on_shelf(db, items[1].root_id)
    assert not _on_shelf(db, items[2].root_id)
    assert [e["kind"] for e in origin.entries] == ["edge.add", "edge.add"], "asked once"
    assert origin.compensations == []
    for it in items[:2]:
        assert reach_journal.receipt_of_row(
            db.graph.db.read(), f"edge:{SHELF} {it.root_id}") is not None
