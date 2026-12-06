"""A links page opens only the bodies it shows, and answers in the shape `children` does.

`list_links` opened every link end's body before the page was authorized and cut, so 5,500
inbound links cost 5,500 decrypts for a page of 100, ends the caller could not read included. The
ends now stay sealed until the page is known, and each row carries `allowed_actions`, as a
`children` row does.
"""
from __future__ import annotations

from mantle.db import lattice_api as la

from .test_a_link_is_listed_from_both_ends import _grant_read, _link, _links, _notes, db  # noqa: F401
from .test_there_is_no_promotion_state import OTHER


def _counting(monkeypatch):
    opened = []
    real = la._boundary.decrypt_artifact_content

    def count(d, *a, **k):
        opened.append(d.get("root_id") or d.get("id"))
        return real(d, *a, **k)

    monkeypatch.setattr(la._boundary, "decrypt_artifact_content", count)
    return opened


async def test_a_page_of_links_opens_as_many_bodies_as_it_shows(db, monkeypatch):
    target, *sources = await _notes(db, 8)
    for s in sources:
        await _link(db, s, target, "blocks")
    opened = _counting(monkeypatch)
    page = await _links(db, target, direction="in", limit=3)
    assert len(page["items"]) == 3 and page["has_more"] is True
    assert sorted(opened) == sorted(i.get("root_id") or i.get("id") for i in page["items"])


async def test_an_end_the_reader_may_not_read_is_never_opened(db, monkeypatch):
    target, readable, hidden = await _notes(db, 3)
    await _link(db, readable, target, "blocks")
    await _link(db, hidden, target, "blocks")
    _grant_read(db, target)
    _grant_read(db, readable)
    opened = _counting(monkeypatch)
    page = await _links(db, target, user=OTHER, direction="in")
    shown = [i.get("root_id") or i.get("id") for i in page["items"]]
    assert shown == [readable]
    assert hidden not in opened


async def test_a_link_row_carries_its_allowed_actions_and_its_body(db):
    a, b = await _notes(db, 2)
    await _link(db, a, b, "blocks")
    (row,) = (await _links(db, b, direction="in"))["items"]
    assert "allowed_actions" in row
    assert row.get("content") == "x"


async def test_the_store_hands_back_link_ends_sealed(db, monkeypatch):
    a, b = await _notes(db, 2)
    await _link(db, a, b, "blocks")
    opened = _counting(monkeypatch)
    rows = la.list_links(db, b, direction="in")
    assert [r["relationship"] for r in rows] == ["blocks"] and opened == []
