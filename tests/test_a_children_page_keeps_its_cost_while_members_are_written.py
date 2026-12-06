"""A children page keeps its cost while the container is written to.

A Board-sized container (5,000 members, every seventh unreadable to the caller) is paged by
cursor, as a listener pages it, while new members are written between pages, as other seats
open tickets during a poll. Each page reads lineages for about one page of members, however far
into the container it is and however many members were written meanwhile. No page takes more
than twice the first, and every member that was there when the paging began appears exactly
once, in order.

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
WRITES_PER_PAGE = 20
CID = "col-board-live"


def _member(i: int) -> str:
    return "m-%05d" % i


def _readable(aid: str) -> bool:
    return int(aid.rsplit("-", 1)[1]) % 7 != 0


def _gate(auth, artifact_id, action, db, *a, **kw):
    if artifact_id.startswith("m-") and not _readable(artifact_id):
        raise HTTPException(status_code=404, detail="Not found")
    return True


def _write_member(db, aid: str, n: int) -> None:
    lattice_api.create_artifact(db, Artifact(id=aid, root_id=aid, collection_id=CID, name=aid,
                                             content="body %d" % n, created_by="u-1",
                                             modified_by="u-1"))
    lattice_api.add_artifact_to_collection(db, CID, aid, origin=True)


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts_router, "check_access", _gate)
    monkeypatch.setattr(artifacts_router, "prefetch_access", lambda *a, **k: None)
    import mantle.services.authority_ledger as ledger
    monkeypatch.setattr(ledger, "prefetch_allows", lambda *a, **k: None)
    for name in ("_attach_memberships", "_attach_allowed_actions", "_decrypt_page"):
        monkeypatch.setattr(artifacts_router, name, lambda *a, **k: None)
    monkeypatch.setattr(artifacts_router, "_named", lambda items: items)
    db = lattice_api.LatticeDatabase(str(tmp_path / "board.db"), origin="node-a")
    lattice_api.create_artifact(db, Artifact(id=CID, root_id=CID, collection_id="", name=CID,
                                             content="c", created_by="u-1", modified_by="u-1"))
    for i in range(N):
        _write_member(db, _member(i), i)
    yield db
    db.close()


async def _page(db, cursor):
    return await artifacts_router.list_children(
        artifact_id=CID, request=MagicMock(), content_type=None, workspace_id=None,
        limit=LIMIT, auth=MagicMock(), store_db=db, offset=0, cursor=cursor)


def test_each_page_costs_one_page_while_members_are_written(board):
    db = board
    real = db.artifacts.newest_of_many
    reads: list[int] = []

    def counted(root_ids, pick):
        ids = list(root_ids)
        reads[-1] += len(ids)
        return real(ids, pick)

    shown, seconds, cursor, written = [], [], None, N
    with patch.object(db.artifacts, "newest_of_many", side_effect=counted):
        while True:
            reads.append(0)
            t0 = time.perf_counter()
            body = asyncio.run(_page(db, cursor))
            seconds.append(time.perf_counter() - t0)
            shown.extend(item["id"] for item in body["items"])
            cursor = body["next_cursor"]
            if cursor is None:
                break
            for _ in range(WRITES_PER_PAGE):          # other seats write while this one pages
                _write_member(db, _member(written), written)
                written += 1
            assert len(reads) < 2 * N // LIMIT, "paging did not end"

    before = [_member(i) for i in range(N) if _readable(_member(i))]
    assert [aid for aid in shown if aid in set(before)] == before   # each once, in order
    assert len(shown) == len(set(shown))
    assert written > N                                               # writes did go on

    # A page reads about one page: its readable members, the unreadable ones among them, and
    # the member that proves there is more. With one in seven unreadable that is LIMIT * 7/6.
    budget = LIMIT * 7 // 6 + LIMIT // 10 + 2
    assert max(reads) <= budget, reads
    # Time: the last pages take no longer than twice the first (medians, so one page delayed
    # by a busy machine does not decide it).
    import statistics
    first, last = statistics.median(seconds[1:6]), statistics.median(seconds[-5:])
    assert last <= 2 * first + 0.05, seconds
