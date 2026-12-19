"""A finalised stream is searched as its content is now. Finalising joins the segments into the
content and drops them, and the content takes the place of their search entries; each later
update indexes it again, so a sentence edited out no longer finds the node and one written in
does. An open stream is searched by its segments as they arrive."""
from __future__ import annotations

import os

import pytest

from mantle.core.service import Core
from mantle.core.store import Store


@pytest.fixture
def world(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield core, core.session("ann")
    core.store.close()


def _finds(ann, words):
    return [h["id"] for h in ann.search(words)]


def test_a_finalised_stream_drops_its_segments_and_search_follows_its_edits(world):
    core, ann = world
    nid = ann.create(content_type="text/plain", context={"title": "Call"},
                     content="Agenda: budget")["id"]
    for line in ("the harbour crane is late", "the lighthouse keeper signs off"):
        ann.append(nid, line)
    assert _finds(ann, "harbour") == [nid]                # an open stream, by its segments
    ann.finalise(nid)
    assert core.store.segments(nid) == []
    node = ann.read(nid)
    assert node["content"] == "Agenda: budget\nthe harbour crane is late\nthe lighthouse keeper signs off"
    assert _finds(ann, "lighthouse") == [nid] and _finds(ann, "budget") == [nid]
    ann.update(nid, content="Agenda: budget\nthe lighthouse keeper signs off\nthe ferry sails at noon")
    assert _finds(ann, "harbour") == []                   # edited out
    assert _finds(ann, "ferry") == [nid]                  # written in
    assert _finds(ann, "lighthouse") == [nid]
    assert ann.read(nid)["stream"]["state"] == "final"


def test_a_context_edit_keeps_a_finalised_stream_s_words(world):
    _, ann = world
    nid = ann.create(content_type="text/plain", context={"title": "Call"})["id"]
    ann.append(nid, "the orchard harvest")
    ann.finalise(nid)
    ann.update(nid, context={"title": "Call, renamed"})
    assert _finds(ann, "orchard") == [nid] and _finds(ann, "renamed") == [nid]


def test_a_node_that_was_never_a_stream_is_searched_by_its_body_as_any_text_node(world):
    _, ann = world
    nid = ann.create(content_type="text/plain", context={"title": "Plain"},
                     content="the quarry road")["id"]
    assert _finds(ann, "quarry") == [nid]
    ann.update(nid, content="the river path")
    assert _finds(ann, "quarry") == [] and _finds(ann, "river") == [nid]
