"""A field stamped ``on_update: {"stamp": "caller", "when": "state", "to": [...]}`` names whoever moved
``state`` to one of those values, and keeps that name through every later write.

A work item's ``holder`` is the person who claimed it (``state`` to ``working``). Closing the item,
editing it, or writing ``holder`` by hand never changes it; a later claim names its new taker.
"""
from __future__ import annotations

import pytest

from mantle.services import type_offers

from .test_a_create_makes_its_part_from_the_edged_artifact import (
    _container, _create, _ctx, _grant, _update,
)
from .test_there_is_no_promotion_state import OTHER, USER, real_node

ITEM = "application/vnd.example.work-item+json"
HOLDER = {"on_update": {"stamp": "caller", "when": "state", "to": ["working"]}}


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = real_node(tmp_path, monkeypatch)
    type_offers.set_definitions({ITEM: {"content_type": ITEM, "fields": {"holder": HOLDER}}})
    yield database
    type_offers.set_definitions({})


def _queue(db):
    queue = _container(db, "Queue")
    _grant(db, queue, OTHER, {"read", "update"})
    return queue, _create(db, queue, ITEM, "fix it", state="open").root_id


def test_a_claim_names_its_taker(db):
    queue, item = _queue(db)
    _update(db, queue, item, OTHER, state="working")
    assert _ctx(db, item)["holder"] == OTHER


def test_closing_the_item_keeps_who_claimed_it(db):
    queue, item = _queue(db)
    _update(db, queue, item, OTHER, state="working")
    _update(db, queue, item, USER, state="done")
    ctx = _ctx(db, item)
    assert (ctx["state"], ctx["holder"]) == ("done", OTHER)


def test_a_hand_written_holder_never_sticks(db):
    queue, item = _queue(db)
    _update(db, queue, item, USER, holder="someone else")
    assert "holder" not in _ctx(db, item)
    _update(db, queue, item, OTHER, state="working")
    _update(db, queue, item, USER, body="more detail", holder="someone else")
    assert _ctx(db, item)["holder"] == OTHER


def test_a_later_claim_names_its_new_taker(db):
    queue, item = _queue(db)
    _update(db, queue, item, OTHER, state="working")
    _update(db, queue, item, OTHER, state="open")
    assert _ctx(db, item)["holder"] == OTHER
    _update(db, queue, item, USER, state="working")
    assert _ctx(db, item)["holder"] == USER


@pytest.mark.parametrize("to", [[], "working", [{"a": 1}]])
def test_a_to_that_is_not_a_list_of_values_is_refused(to):
    rule = {"holder": {"on_update": {"stamp": "caller", "when": "state", "to": to}}}
    assert "fields.holder.on_update.to must be a non-empty list of values" in \
        type_offers.validate_field_rules(rule)


def test_a_to_list_of_values_is_accepted():
    assert type_offers.validate_field_rules({"holder": HOLDER}) == []
