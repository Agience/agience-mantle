"""A type-definition load that fails leaves no type's rules known, so the node does not pass for
ready on them: `/health` answers 503, and a write that checks a type's rules (a numbered create)
is refused, until a load succeeds. The failed load is tried again on its own."""
from __future__ import annotations

import json
import threading
import time

import pytest

from mantle.services import on_create, type_offers

from .test_a_number_comes_from_its_provider import (ITEM, PROVIDER, RULE, _create, _ctx,
                                                    _numbered, db)  # noqa: F401  (fixture)

DEFS = {
    ITEM: {"content_type": ITEM, "fields": {"number": RULE}},
    PROVIDER: {"content_type": PROVIDER, "on_create": {"does": "number"}},
}


@pytest.fixture
def failing(monkeypatch):
    """`load_definitions` raises until `fixed` is set; then it loads DEFS."""
    fixed = threading.Event()
    calls = []

    def load(db):
        calls.append(time.monotonic())
        if not fixed.is_set():
            raise RuntimeError("the store did not answer")
        type_offers.set_definitions(DEFS)
        return len(DEFS)
    monkeypatch.setattr(type_offers, "load_definitions", load)
    yield fixed, calls
    fixed.set()
    type_offers.set_definitions({})


async def _health():
    """`/health`'s status and body."""
    from mantle.main import health
    answer = await health()
    return getattr(answer, "status_code", 200), (
        json.loads(answer.body) if hasattr(answer, "body") else answer)


async def test_a_failed_load_reports_not_ready_and_refuses_a_numbered_create_until_a_load_succeeds(
        db, failing):
    fixed, calls = failing
    col, provider = _numbered(db)
    assert type_offers.load_until_loaded(db, every=0.05) is False
    assert type_offers.load_error() == "the store did not answer"

    code, body = await _health()
    assert code == 503 and body["status"] == "types", body
    with pytest.raises(on_create.CreateRefused) as refused:
        _create(db, col, ITEM, "the login page hangs")
    assert refused.value.status_code == 503
    assert _ctx(db, provider)["last"] == 113          # nothing was numbered

    fixed.set()                                        # the retry's next load succeeds
    deadline = time.monotonic() + 10
    while type_offers.load_error() is not None:
        assert time.monotonic() < deadline, "the failed load was never tried again"
        time.sleep(0.05)
    assert len(calls) >= 2
    item = _create(db, col, ITEM, "the login page hangs")
    assert _ctx(db, item.id)["number"] == 114


def test_a_load_that_succeeds_leaves_nothing_refused(db, failing):
    fixed, _ = failing
    fixed.set()
    col, _provider = _numbered(db)
    assert type_offers.load_until_loaded(db) is True
    assert type_offers.load_error() is None
    assert _ctx(db, _create(db, col, ITEM, "a page").id)["number"] == 114
