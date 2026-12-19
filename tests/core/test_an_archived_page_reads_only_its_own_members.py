"""An archived page of a container costs its own members, however many live members the container
holds and however deep its offset: the store picks members by state and type in its query, and an
offset is walked on the edges alone (`Session.seek`), so no skipped member is read. A Board
collection of thousands of live tickets once took 110 s for a page of 100 archived ones at offset
1086, read member by member."""
from __future__ import annotations

import os

import pytest

from mantle.core.artifacts import _call
from mantle.core.service import Core
from mantle.core.store import Store

LIVE, KEPT = 400, 30


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    secret = os.urandom(32)
    core = Core(Store(str(tmp_path_factory.mktemp("c") / "core.db")), lambda: secret)
    ann = core.session("ann")
    ws = ann.create(content_type="application/vnd.agience.workspace+json", context={"title": "B"})["id"]
    order, kept = [], []
    for i in range(LIVE + KEPT):
        n = ann.create(content_type="text/markdown", context={"title": "t%d" % i}, parent=ws)["id"]
        order.append(n)
        if i % ((LIVE + KEPT) // KEPT) == 0 and len(kept) < KEPT:
            kept.append(n)
    note = ann.create(content_type="application/json", context={"title": "status"}, parent=ws)["id"]
    for n in kept + [note]:
        ann.archive(n)
    yield core, ws, kept, [n for n in order if n not in kept]
    core.store.close()


def _counting(core):
    read = []
    real = core.store.nodes

    def nodes(ids):
        ids = list(ids)
        read.extend(ids)
        return real(ids)
    core.store.nodes = nodes
    return read


def test_an_archived_page_at_an_offset_reads_only_the_members_it_gives(world):
    core, ws, kept, _ = world
    s = core.session("ann")
    read = _counting(core)
    try:
        page = _call(s, "get_children", {"artifact_id": ws, "content_type": "text/markdown",
                                         "state": "archived", "offset": 20, "limit": 1000})
    finally:
        del core.store.nodes
    assert [i["id"] for i in page["items"]] == kept[20:]
    assert page["has_more"] is False
    assert len(read) == len(kept) - 20


def test_a_live_page_leaves_out_archived_members_and_pages_on_by_offset(world):
    core, ws, kept, live = world
    s = core.session("ann")
    got, off = [], 0
    while True:
        page = _call(s, "get_children", {"artifact_id": ws, "content_type": "text/markdown",
                                         "offset": off, "limit": 150})
        got += [i["id"] for i in page["items"]]
        off += len(page["items"])
        if not page["has_more"]:
            break
    assert got == live


def test_an_offset_past_the_end_gives_an_empty_last_page(world):
    core, ws, kept, _ = world
    page = _call(core.session("ann"), "get_children", {"artifact_id": ws, "state": "archived",
                                                       "content_type": "text/markdown",
                                                       "offset": len(kept)})
    assert (page["items"], page["has_more"]) == ([], False)
