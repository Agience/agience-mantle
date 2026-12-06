"""`GET /artifacts/{id}/children` pages by cursor, and a page costs its own members, not every
member before it.

Each page of members returns `next_cursor`, the walk position of the last member it showed;
sent back as `cursor`, the next page starts right after it, by a seek on the container's order
index (`LatticeGraphStore.members_after`), and the walk reads lineages only as far as the page
needs (`MemberWalk.take`). Paging a 5,000-member container by cursor reads each member's lineage
once, plus what a page read past the last member it showed: the member that proves `has_more`
(another member the caller may read exists) and any unreadable member before it, read again by
the next page. With every seventh member unreadable that is at most two a page. Every member the caller may read appears exactly once, in the container's order,
with unreadable members mixed in, and the last page takes no longer than twice the first.

The handler is called directly over a real store, as MCP `get_children` calls it, with the read
gate stubbed to refuse every seventh member: authorization is not the subject here.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from mantle.db import lattice_api
from mantle.entities.artifact import Artifact
from mantle.routers import artifacts_router

pytestmark = pytest.mark.usefixtures("content_keys")

N = 5000
LIMIT = 100
CID = "col-board"


def _member(i: int) -> str:
    return "m-%05d" % i


UNREADABLE = {_member(i) for i in range(0, N, 7)}

#: The stores already written, so the module writes its N members once.
_BUILT: set = set()


@pytest.fixture(scope="module")
def board(tmp_path_factory):
    """A store for the module's container. The first test to use it writes the members under its
    content keys, which are deterministic per principal, so the later tests read them."""
    db = lattice_api.LatticeDatabase(str(tmp_path_factory.mktemp("board") / "board.db"),
                                     origin="node-a")
    yield db
    db.close()


def _build(db):
    if id(db) in _BUILT:
        return
    _BUILT.add(id(db))
    lattice_api.create_artifact(db, Artifact(id=CID, root_id=CID, collection_id="", name=CID,
                                             content="c", created_by="u-1", modified_by="u-1"))
    for i in range(N):
        aid = _member(i)
        lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id=CID,
                                                 name=aid, content="body %d" % i,
                                                 created_by="u-1", modified_by="u-1"))
        lattice_api.add_artifact_to_collection(db, CID, aid, origin=True)


def _gate(auth, artifact_id, action, db, *a, **kw):
    if artifact_id in UNREADABLE:
        raise HTTPException(status_code=404, detail="Not found")
    return True


class _Counted:
    """The store's lineage read, counting each root it reads."""

    def __init__(self, real):
        self.real, self.roots = real, []

    def __call__(self, root_ids, pick):
        ids = list(root_ids)
        self.roots.extend(ids)
        return self.real(ids, pick)


async def _page(db, **kw):
    return await artifacts_router.list_children(
        artifact_id=CID, request=MagicMock(), content_type=None, workspace_id=None,
        limit=LIMIT, auth=MagicMock(), store_db=db, **kw)


@pytest.fixture
def route(board, monkeypatch):
    monkeypatch.setattr(artifacts_router, "check_access", _gate)
    monkeypatch.setattr(artifacts_router, "prefetch_access", lambda *a, **k: None)
    import mantle.services.authority_ledger as ledger
    monkeypatch.setattr(ledger, "prefetch_allows", lambda *a, **k: None)
    for name in ("_attach_memberships", "_attach_allowed_actions", "_decrypt_page"):
        monkeypatch.setattr(artifacts_router, name, lambda *a, **k: None)
    monkeypatch.setattr(artifacts_router, "_named", lambda items: items)
    _build(board)
    return board


def test_a_cursor_pages_every_readable_member_once_reading_each_lineage_once(route):
    db = route
    counted = _Counted(db.artifacts.newest_of_many)
    shown, pages, cursor = [], 0, None
    with patch.object(db.artifacts, "newest_of_many", counted):
        while True:
            body = asyncio.run(_page(db, offset=0, cursor=cursor))
            pages += 1
            shown += [c["id"] for c in body["items"]]
            assert all(lattice_api.WALK_POSITION not in c for c in body["items"])
            if not body["has_more"]:
                assert body["next_cursor"] is None
                break
            assert len(body["items"]) == LIMIT and body["next_cursor"]
            cursor = body["next_cursor"]

    readable = [_member(i) for i in range(N) if _member(i) not in UNREADABLE]
    assert shown == readable, "every readable member once, in the container's order"
    assert pages == -(-len(readable) // LIMIT)
    # Each lineage once, and what each page read past its last member again on the next page.
    assert len(set(counted.roots)) == N
    assert len(counted.roots) <= N + 2 * pages, (len(counted.roots), N, pages)


def test_the_last_page_costs_no_more_than_twice_the_first(route):
    db = route
    cursor, last_cursor = None, None
    while True:                         # the cursor that opens the last page
        body = asyncio.run(_page(db, offset=0, cursor=cursor))
        if not body["has_more"]:
            break
        last_cursor, cursor = body["next_cursor"], body["next_cursor"]

    def best(**kw):
        times = []
        for _ in range(5):
            t = time.perf_counter()
            asyncio.run(_page(db, offset=0, **kw))
            times.append(time.perf_counter() - t)
        return min(times)

    first_s, last_s = best(cursor=None), best(cursor=last_cursor)
    assert last_s <= 2 * first_s, (first_s, last_s)


def test_offset_still_pages_and_agrees_with_the_cursor(route):
    db = route
    first = asyncio.run(_page(db, offset=0, cursor=None))
    second = asyncio.run(_page(db, offset=0, cursor=first["next_cursor"]))
    # Offset counts members whether or not the caller may read them; a cursor names a position.
    # The page at the offset of the second page's first member is the second page.
    raw_offset = next(i for i in range(N) if _member(i) == second["items"][0]["id"])
    by_offset = asyncio.run(_page(db, offset=raw_offset, cursor=None))
    assert [c["id"] for c in by_offset["items"]] == [c["id"] for c in second["items"]]


def test_a_cursor_this_route_did_not_make_is_refused(route):
    db = route
    from mantle.routers.artifacts_router import _cursor_text
    bad_cursors = ("not-a-cursor", "W10", "WyJ4IiwgIm5vdC1oZXgiXQ",
                   _cursor_text("members", ["x", "not-hex"]),      # not a walk position
                   _cursor_text("created_time", ["x", "00ff"]))  # another listing's order
    for bad in bad_cursors:
        with pytest.raises(HTTPException) as e:
            asyncio.run(_page(db, offset=0, cursor=bad))
        assert e.value.status_code == 400
    first = asyncio.run(_page(db, offset=0, cursor=None))
    with pytest.raises(HTTPException) as e:
        asyncio.run(_page(db, offset=5, cursor=first["next_cursor"]))
    assert e.value.status_code == 400
