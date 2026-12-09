"""The router reads a document's context as a copy (`artifacts_router._context_of`), defined once:
a change to what it returns leaves the stored document as it was."""
from __future__ import annotations

import inspect
import json

from mantle.routers import artifacts_router as artifacts


def test_it_is_defined_once():
    assert inspect.getsource(artifacts).count("\ndef _context_of(") == 1


def test_a_change_to_a_dict_context_leaves_the_document_unchanged():
    doc = {"context": {"title": "kept", "nested": 1}}
    ctx = artifacts._context_of(doc)
    ctx["title"] = "changed"
    ctx["added"] = True
    assert doc["context"] == {"title": "kept", "nested": 1}


def test_a_string_context_is_parsed_and_the_document_unchanged():
    raw = json.dumps({"title": "kept"})
    doc = {"context": raw}
    ctx = artifacts._context_of(doc)
    assert ctx == {"title": "kept"}
    ctx["title"] = "changed"
    assert doc["context"] == raw


def test_no_context_or_no_document_reads_as_empty():
    assert artifacts._context_of({}) == {}
    assert artifacts._context_of(None) == {}
    assert artifacts._context_of({"context": "not json"}) == {}
    assert artifacts._context_of({"context": "[1, 2]"}) == {}
