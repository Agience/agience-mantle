"""`POST /artifacts/batch` reads each distinct id once, in the caller's order.

`_fetch_authorized_docs` deduplicates with first-seen order kept: the response is a page whose
`total` counts artifacts, not mentions, and a `set` would make the order arbitrary between
requests. Each distinct id is still authorized on its own, so the route is not an existence
oracle.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from mantle.routers import artifacts_router as ar


def _run(ids, allowed=None):
    """Call the real resolver with the authorizer and the loader stubbed, recording both."""
    checked, loaded = [], []

    def _readable(children, _auth, _db):
        checked.extend(c["id"] for c in children)
        return [c for c in children if allowed is None or c["id"] in allowed]

    def _hydrate(_db, aids, **_kw):
        loaded.extend(aids)
        return {a: {"id": a} for a in aids}

    with (
        patch.object(ar, "_readable_members", side_effect=_readable),
        patch.object(ar, "_hydrate_batch", side_effect=_hydrate),
    ):
        out = ar._fetch_authorized_docs(MagicMock(), MagicMock(), ids)
    return out, checked, loaded


def test_a_repeated_id_is_read_once_and_returned_once():
    out, _, loaded = _run(["a", "a", "a"])
    assert loaded == ["a"], "the store was read %d times for one distinct id: %r" % (len(loaded), loaded)
    assert [d["id"] for d in out] == ["a"], out


def test_the_callers_order_is_preserved():
    out, _, _ = _run(["c", "a", "b", "a", "c"])
    assert [d["id"] for d in out] == ["c", "a", "b"], out


def test_distinct_ids_are_all_still_fetched():
    out, _, loaded = _run(["a", "b", "c"])
    assert loaded == ["a", "b", "c"], loaded
    assert [d["id"] for d in out] == ["a", "b", "c"], out


def test_every_distinct_id_is_still_authorized_individually():
    out, checked, loaded = _run(["a", "b", "a"], allowed={"b"})
    assert checked == ["a", "b"], checked
    assert loaded == ["b"], "an id the caller may not read was loaded"
    assert [d["id"] for d in out] == ["b"], out
