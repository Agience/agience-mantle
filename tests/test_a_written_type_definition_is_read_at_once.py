"""A type definition written to the store is the one the rules read next, whatever path wrote it:
the store's write path tells `type_offers` a type artifact changed (`vertex.on_commit_of`), and the
next reader loads the definitions again. A write this process did not see (another worker, a raw
update) is caught by the type's mark within `MARK_S`."""
from __future__ import annotations

import json

import pytest

from mantle.db import open_lattice
from mantle.services import type_offers
from mantle.services.bootstrap_types import TYPE_DEFINITION_CONTENT_TYPE

ITEM = "application/vnd.example.ticket+json"
RULE = {"on_create": {"from_edge": "numbered_by", "key": "key"}}


@pytest.fixture
def db(tmp_path, monkeypatch):
    lattice = open_lattice(str(tmp_path / "lattice.db"), origin="test")

    def stored(db, _system):
        docs, _ = db.artifacts.list_by_content_type(TYPE_DEFINITION_CONTENT_TYPE)
        return [(None, d["context"]) for d in docs]
    monkeypatch.setattr(type_offers, "_system_principal_id", lambda: "system")
    monkeypatch.setattr(type_offers, "_stored", stored)
    yield lattice
    type_offers.set_definitions({})


def _definition(fields):
    return {"id": "typedef-ticket", "content_type": TYPE_DEFINITION_CONTENT_TYPE,
            "context": {"content_type": TYPE_DEFINITION_CONTENT_TYPE, "target_content_type": ITEM,
                        "source": "persona",
                        "definition": {"content_type": ITEM, "fields": fields}}}


def test_a_definition_put_straight_into_the_store_changes_the_rules_at_once(db):
    db.artifacts.put_artifact(_definition({}))
    type_offers.load_definitions(db)
    assert type_offers.on_create_rules(ITEM) == {}

    db.artifacts.put_artifact(_definition({"number": RULE}))   # no load_definitions call
    assert type_offers.on_create_rules(ITEM) == {"number": RULE["on_create"]}


def test_a_write_this_process_did_not_see_is_read_within_the_mark_interval(db, monkeypatch):
    db.artifacts.put_artifact(_definition({}))
    type_offers.load_definitions(db)
    monkeypatch.setattr(type_offers, "MARK_S", 0.0)
    changed = _definition({"number": RULE})
    with db.artifacts.db.write() as cur:      # a raw update: no write hook runs
        cur.execute("UPDATE vertex SET doc = ?, _seq = _seq + 1000 WHERE id = ?",
                    (json.dumps(changed), changed["id"]))
    assert type_offers.on_create_rules(ITEM) == {"number": RULE["on_create"]}


def test_definitions_set_directly_are_not_replaced_by_a_store(db):
    db.artifacts.put_artifact(_definition({}))
    type_offers.load_definitions(db)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "fields": {"number": RULE}}})
    db.artifacts.put_artifact(_definition({}))
    assert type_offers.on_create_rules(ITEM) == {"number": RULE["on_create"]}
