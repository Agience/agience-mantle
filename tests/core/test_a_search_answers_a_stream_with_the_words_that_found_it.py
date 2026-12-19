"""A stream found by a word only one of its segments holds is answered with that word in its text:
a search reads each stream hit as `read` gives it, so an agent sees why the hit was found, through
the session and through the MCP search tool alike. A hit with a vector names the model, dimension
and space of its embedding, never the vector itself
(test_a_hybrid_search_finds_what_the_words_miss)."""
from __future__ import annotations

import os

import pytest

from mantle.core import artifacts
from mantle.core.service import Core
from mantle.core.store import Store


@pytest.fixture
def ann(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    yield core.session("ann")
    core.store.close()


def test_a_stream_found_by_an_appended_word_has_that_word_in_its_text(ann):
    nid = ann.create(content_type="text/plain", context={"title": "Call transcript"})["id"]
    ann.append(nid, "the team met at nine")
    ann.append(nid, "they chose the heliotrope design")

    hits = ann.search("heliotrope")
    assert [h["id"] for h in hits] == [nid]
    assert "heliotrope" in hits[0]["content"], hits[0].get("content")
    assert hits[0]["content"] == ann.read(nid)["content"]
    assert hits[0]["stream"] == {"state": "open", "segments": 2}

    out = artifacts.call(ann, "search", {"query": "heliotrope"})
    assert [r["id"] for r in out["results"]] == [nid]
    assert "heliotrope" in out["results"][0]["text"]
    assert not any(isinstance(v, list) for r in out["results"] for v in r.values())


def test_a_node_that_is_no_stream_is_answered_as_before(ann):
    nid = ann.create(content_type="text/plain", context={"title": "Heliotrope note"},
                     content="the heliotrope sample came back")["id"]
    (hit,) = ann.search("heliotrope")
    assert hit["id"] == nid and hit["content"] == "the heliotrope sample came back"
    assert "stream" not in hit
