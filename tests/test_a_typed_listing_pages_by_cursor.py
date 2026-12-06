"""`/artifacts/visible` pages a typed listing by cursor: `cursor=` (empty) starts it, and each page
answers the `next_cursor` the next one passes back. The page is read from the type's index onward
and only it is authorized, so a deep page costs what the first does, where an offset page rebuilds
and sorts the whole authorized set to slice it.

The order is the one the offset pages answer: by id, by created time (`order=created`) or by a field
(`sort=`), every item once.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from mantle.db import open_lattice
from mantle.routers import artifacts_router as artifacts
from mantle.services.dependencies import AuthContext

CT = "application/vnd.agience.ticket+json"
USER = "cursor-reader"


class _Cone:
    """The caller's cone, held: what a reach generation already read gives `resolve`."""
    reach: set = set()

    def __init__(self, db):
        pass

    def resolve(self, user, action):
        return set(self.reach)

    def grants_by_resource(self, user, kind):   # the page's allowed actions: none held here
        return {}


@pytest.fixture()
def lattice(tmp_path, monkeypatch):
    from mantle.search.mantle import lightcone
    monkeypatch.setattr(lightcone, "LightConeResolver", _Cone)
    monkeypatch.setattr(artifacts, "_EMBER_CHECKED", {USER})
    return open_lattice(str(tmp_path / "lattice.db"), origin="test")


def _seed(db, n, *, hidden=(), field=None):
    """n artifacts of CT, created in an order their ids do not follow, with ties; and noise of
    another type. All but `hidden` are in the caller's cone."""
    with db.artifacts.db.write():
        for i in range(n):
            doc = {"id": "t-%05d" % ((i * 7919) % n), "content_type": CT,
                   "created_time": "2026-12-%02dT00:00:00Z" % (1 + i % 9), "name": "n%d" % i}
            if field is not None:
                v = field(i)
                if v is not None:
                    doc["context"] = {"priority": v}
            db.artifacts.put_artifact(doc)
        for i in range(n // 10):
            db.artifacts.put_artifact({"id": "o-%05d" % i, "content_type": "text/plain"})
    ids = {"t-%05d" % i for i in range(n)}
    _Cone.reach = (ids - set(hidden)) | {"o-%05d" % i for i in range(n // 10)}
    return ids - set(hidden)


def _auth():
    return AuthContext(principal_id=USER, principal_type="user", user_id=USER)


async def _visible(db, *, cursor=None, offset=0, limit=100, order="id", sort=None, types=CT):
    return await artifacts.list_visible(
        content_type=types, action="read", order=order, sort=sort, limit=limit, offset=offset,
        cursor=cursor, bodies=False, auth=_auth(), store_db=db)


async def _all_by_cursor(db, limit, **kw):
    out, cursor, pages = [], "", 0
    while cursor is not None:
        page = await _visible(db, cursor=cursor, limit=limit, **kw)
        out += [i["id"] for i in page["items"]]
        assert page["total"] is None
        assert page["has_more"] == (page.get("next_cursor") is not None)
        cursor = page.get("next_cursor")
        pages += 1
    return out, pages


class _Reads:
    """SQLite's work for a call, in progress-handler ticks (one per 100 VM steps), on every
    connection the store opens."""

    def __init__(self, db, monkeypatch):
        self.n = 0
        seq = db.artifacts.db
        opened = seq.conn

        def conn():
            c = opened()
            c.set_progress_handler(self._tick, 100)
            return c
        monkeypatch.setattr(seq, "conn", conn)

    def _tick(self):
        self.n += 1
        return 0


async def test_five_thousand_of_one_type_page_by_cursor_each_once_and_page_50_costs_page_1(
        lattice, monkeypatch):
    mine = _seed(lattice, 5000)
    reads = _Reads(lattice, monkeypatch)
    seen, cursor, cost = [], "", []
    while cursor is not None:
        reads.n = 0
        page = await _visible(lattice, cursor=cursor)
        cost.append(reads.n)
        seen += [i["id"] for i in page["items"]]
        cursor = page.get("next_cursor")
    assert len(cost) == 50
    assert len(seen) == len(set(seen)) == 5000 and set(seen) == mine
    assert seen == sorted(seen)
    assert cost[49] <= 2 * cost[0], cost


async def test_by_created_time_a_deep_page_costs_what_the_first_does(lattice, monkeypatch):
    _seed(lattice, 5000)
    reads = _Reads(lattice, monkeypatch)
    cursor, cost = "", []
    while cursor is not None:
        reads.n = 0
        page = await _visible(lattice, cursor=cursor, order="created")
        cost.append(reads.n)
        cursor = page.get("next_cursor")
    assert len(cost) == 50
    assert cost[49] <= 2 * cost[0], cost


@pytest.mark.parametrize("how", [dict(order="id"), dict(order="created"),
                                 dict(sort="priority"), dict(sort="-priority")])
async def test_cursor_pages_answer_the_offset_order_with_none_twice_and_none_hidden(lattice, how):
    def priority(i):   # numbers, text, ties and none
        return [None, 3, 1, "b", 1.5, "a", 3, None, 0][i % 9]
    mine = _seed(lattice, 600, hidden={"t-%05d" % i for i in range(0, 600, 7)}, field=priority)
    whole = [i["id"] for i in (await _visible(lattice, limit=1000, **how))["items"]]
    assert set(whole) == mine
    paged, pages = await _all_by_cursor(lattice, 37, **how)
    assert paged == whole
    assert pages == -(-len(mine) // 37)


async def test_a_page_of_hidden_rows_is_filled_not_short(lattice):
    """Rows the caller may not read are neither shown nor counted: a page is short only when it is
    the last."""
    mine = _seed(lattice, 300, hidden={"t-%05d" % i for i in range(300) if i % 10})
    paged, pages = await _all_by_cursor(lattice, 4)
    assert paged == sorted(mine) and pages == -(-len(mine) // 4)


async def test_a_cursor_needs_a_type_and_its_own_order(lattice):
    _seed(lattice, 20)
    first = await _visible(lattice, cursor="", limit=5)
    with pytest.raises(HTTPException) as untyped:
        await _visible(lattice, cursor="", types=None)
    assert untyped.value.status_code == 400
    with pytest.raises(HTTPException) as other:
        await _visible(lattice, cursor=first["next_cursor"], order="created")
    assert other.value.status_code == 400
    with pytest.raises(HTTPException) as junk:
        await _visible(lattice, cursor="not-a-cursor")
    assert junk.value.status_code == 400


async def test_an_offset_page_keeps_its_total_and_sends_no_cursor(lattice):
    _seed(lattice, 30)
    page = await _visible(lattice, limit=10, offset=10)
    assert page["total"] == 30 and page["has_more"] and page["next_cursor"] is None


def test_the_id_page_seeks_its_index(lattice):
    """By id the read starts at the cursor in `ix_v_ct_id`, never a sort of the type's rows. (No
    index holds a created time, so that order is one pass over the type in SQLite.)"""
    _seed(lattice, 50)
    db = lattice.artifacts
    seen = []
    real = db.db.read

    class _Plan:
        def __init__(self, cur):
            self.cur = cur

        def execute(self, sql, params=()):
            if sql.startswith("SELECT id,") and "ct IN" in sql:
                seen.append([r[-1] for r in self.cur.execute("EXPLAIN QUERY PLAN " + sql,
                                                             params).fetchall()])
            return self.cur.execute(sql, params)
    db.db.read = lambda: _Plan(real())
    try:
        db.typed_page([CT], order="id", after=["t-00010"], limit=5)
    finally:
        db.db.read = real
    assert seen == [["SEARCH vertex USING INDEX ix_v_ct_id (ct=? AND id>?)"]], seen
