"""A type's lineage is walked, and its field rules validated, once per definition set
(`set_definitions`), never on a write: an update reaches the rules several times (rules_for,
stamps_for, guard_types, context_problems), and each read is a lookup."""
from __future__ import annotations

import pytest

from mantle.services import type_offers

from .test_a_number_comes_from_its_provider import (ITEM, _create, _ctx, _numbered,  # noqa: F401
                                                    db)


@pytest.fixture
def spied(monkeypatch):
    calls = {"validate": 0, "walk": 0}
    validate, walk = type_offers.validate_field_rules, type_offers._walk_lineage

    def counting_validate(fields):
        calls["validate"] += 1
        return validate(fields)

    def counting_walk(ct):
        calls["walk"] += 1
        return walk(ct)
    monkeypatch.setattr(type_offers, "validate_field_rules", counting_validate)
    monkeypatch.setattr(type_offers, "_walk_lineage", counting_walk)
    return calls


def test_an_update_validates_no_rule_and_walks_no_lineage_again(db, spied):
    col, _provider = _numbered(db)
    item = _create(db, col, ITEM, "first")                     # rules resolved here, once
    assert _ctx(db, item.id)["number"] == 114
    spied.update(validate=0, walk=0)
    for i in range(3):
        _create(db, col, ITEM, "again %d" % i)
    assert spied == {"validate": 0, "walk": 0}, spied


def test_a_new_definition_set_is_resolved_afresh(spied):
    rule = {"on_create": {"from_edge": "numbered_by", "key": "key"}}
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "fields": {"number": rule}}})
    try:
        assert type_offers.on_create_rules(ITEM) == {"number": rule["on_create"]}
        type_offers.set_definitions({ITEM: {"content_type": ITEM, "fields": {}}})
        assert type_offers.on_create_rules(ITEM) == {}
        first = type_offers.typed_fields(ITEM)
        first["mutated"] = {"x": 1}                            # a caller's copy, not the record
        assert "mutated" not in type_offers.typed_fields(ITEM)
    finally:
        type_offers.set_definitions({})
