"""A filtered durable subscription gets the event it is owed, however many rows its filter drops.

The log is read a page of rows at a time and the filter runs on each page after the read, so a
page can hold no event the filter keeps. A read says how far it went (`Batch.scanned`, `rows`);
replay moves the subscriber's cursor over every row read and stops only when a read looks at no
rows, and a pull consumer that acks the batch it read moves past the dropped rows too. A subscriber
filtered to one container, behind 300 events about other containers, is delivered the one event
about its own.
"""
from __future__ import annotations

import asyncio

import pytest

from mantle.entities.subscription import Subscription
from mantle.events import event_bus
from mantle.events.row_feed import KeptLog
from mantle.routers import events_router as ev

from .test_the_event_path_honours_revocation import (  # noqa: F401  (store is a fixture)
    CONTAINER, _FakeSocket, _auth, _event, _grant, _session, instant_expiry, store)

pytestmark = pytest.mark.usefixtures("content_keys")

ELSEWHERE = 300


@pytest.fixture
def log(store):
    """A durable log of 300 events about other containers, then one about `CONTAINER`."""
    log = KeptLog(store.conn, "node-a")
    event_bus.set_event_log(log)
    for i in range(ELSEWHERE):
        log.append(_event(artifact_id="other-%d" % i, container_id="col-other"))
    log.append(_event())
    yield log
    event_bus.set_event_log(None)


def _mine() -> event_bus.EventFilter:
    return event_bus.EventFilter(container_id=CONTAINER)


async def test_replay_delivers_the_matching_event_behind_rows_the_filter_drops(store, log):
    _grant(store, "g-1", CONTAINER)
    live = event_bus.LiveSubscription(filter=_mine(), queue=asyncio.Queue(maxsize=8))
    sub = ev._Subscription("s1", live.filter, live, cursor=event_bus.Cursor())
    ws = _FakeSocket()
    await ev._replay(sub, ws, _session(store, _auth()), asyncio.Lock())
    delivered = [m for m in ws.sent if "event" in m]
    assert len(delivered) == 1, ws.sent
    assert sub.cursor.to_dict() == log.head().to_dict()


def test_a_read_says_how_far_it_went_when_its_filter_keeps_nothing(log):
    page = log.read_since("", event_filter=_mine(), limit=200)
    assert list(page) == []
    assert page.rows == 200
    assert page.scanned.to_dict() == {"node-a": 200}
    rest = log.read_since(page.scanned, event_filter=_mine(), limit=200)
    assert [e.container_id for e in rest] == [CONTAINER]
    assert rest.rows == ELSEWHERE + 1 - 200
    caught_up = log.read_since(rest.scanned, event_filter=_mine(), limit=200)
    assert (list(caught_up), caught_up.rows) == ([], 0)


def test_a_pull_consumer_that_acks_its_batch_moves_past_the_dropped_rows(log):
    sub = Subscription(name="w", owner_id="u-1", filter=_mine(), batch_limit=200)
    first = sub.read(log)
    assert list(first) == []
    sub.ack(first)
    assert sub.cursor.to_dict() == {"node-a": 200}
    second = sub.read(log)
    assert [e.container_id for e in second] == [CONTAINER]
