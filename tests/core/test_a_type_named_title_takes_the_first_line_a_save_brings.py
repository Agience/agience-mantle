"""A title named after the type is a placeholder: the first save that brings a content line takes it.

A new Markdown artifact is named "Untitled Markdown N" and marked `titled_by: "type"`. Every save
on the core settles it, whichever path the save takes (the editor's content save sends no context;
a card save sends the context it read): the first content line becomes the title and the mark goes.
A title the writer names is kept, and data content names no title.
"""
from __future__ import annotations

import json
import os

import pytest

from mantle.core.service import Core
from mantle.core.store import Store
from mantle.services import new_titles

WORKSPACE = "application/vnd.agience.workspace+json"
PLACEHOLDER = {"title": "Untitled Markdown 2", new_titles.TITLED_BY: new_titles.TITLED_BY_TYPE}


@pytest.fixture
def ann(tmp_path):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path / "core.db")), lambda: secret)
    s = core.session("ann")
    desk = s.create(content_type=WORKSPACE, context={"title": "Desk"})["id"]
    yield s, desk
    core.store.close()


def _new(s, desk, content_type="text/markdown"):
    return s.create(content_type=content_type, context=dict(PLACEHOLDER), parent=desk)["id"]


def _ctx(s, nid):
    return s.read(nid)["context"]


def test_a_content_save_with_no_context_names_it_by_its_first_line(ann):
    s, desk = ann
    nid = _new(s, desk)
    s.update(nid, content="# Trip plan\nday one")
    ctx = _ctx(s, nid)
    assert ctx["title"] == "Trip plan"
    assert new_titles.TITLED_BY not in ctx


def test_a_save_that_sends_the_context_it_read_names_it_too(ann):
    s, desk = ann
    nid = _new(s, desk)
    s.update(nid, context=_ctx(s, nid), content="Groceries\nmilk")
    assert _ctx(s, nid)["title"] == "Groceries"


def test_the_title_stays_a_placeholder_until_a_line_comes_and_then_no_longer_follows(ann):
    s, desk = ann
    nid = _new(s, desk)
    s.update(nid, content="  \n")
    assert _ctx(s, nid)["title"] == "Untitled Markdown 2"
    assert _ctx(s, nid)[new_titles.TITLED_BY] == new_titles.TITLED_BY_TYPE
    s.update(nid, content="First\n")
    s.update(nid, content="Second\n")
    assert _ctx(s, nid)["title"] == "First", "once named, the title no longer follows the content"


def test_a_title_the_writer_names_is_kept(ann):
    s, desk = ann
    nid = _new(s, desk)
    s.update(nid, context={**_ctx(s, nid), "title": "Mine"}, content="Other line")
    ctx = _ctx(s, nid)
    assert ctx["title"] == "Mine"
    assert new_titles.TITLED_BY not in ctx


def test_data_content_names_no_title(ann):
    s, desk = ann
    nid = _new(s, desk, content_type="application/json")
    s.update(nid, content=json.dumps({"a": 1}))
    assert _ctx(s, nid)["title"] == "Untitled Markdown 2"


def test_the_store_path_settles_a_type_named_title_as_the_core_does():
    stored = {"context": json.dumps(PLACEHOLDER), "content": "", "content_type": "text/markdown"}
    out = json.loads(new_titles.title_on_save(json.dumps(PLACEHOLDER), "## Notes\nx", stored))
    assert out == {"title": "Notes"}
    out = json.loads(new_titles.title_on_save(None, "Notes", stored))
    assert out == {"title": "Notes"}
    assert new_titles.title_on_save(None, "", stored) is None


def test_mantle_s_own_create_naming_marks_the_title_as_a_placeholder():
    ctx = json.loads(new_titles.with_title(None, "Untitled Markdown"))
    assert ctx == {"title": "Untitled Markdown", new_titles.TITLED_BY: new_titles.TITLED_BY_TYPE}
