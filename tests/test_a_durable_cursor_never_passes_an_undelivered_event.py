"""A durable subscription's cursor never passes an event the socket has not delivered.

Replay stops at its ceiling, and a live queue drops under its overflow policy. Either way the live
stream has a gap after the cursor. A live delivery past that gap must not move the cursor, and an
ack must not store it, or the gap is lost for good. A durable subscription whose queue dropped
reads the gap back from the log rather than skipping it.
"""
# ruff: noqa: F811 — the fixtures below are imported from the revocation tests by name
from __future__ import annotations

import asyncio

import pytest

from mantle.events import event_bus
from mantle.events.row_feed import KeptLog
from mantle.routers import events_router as ev

from .test_the_event_path_honours_revocation import (  # noqa: F401 — fixtures
    CONTAINER, _FakeSocket, _auth, _event, _grant, _session, instant_expiry, store)

pytestmark = pytest.mark.usefixtures("content_keys")


@pytest.fixture
def log(store):
    log = KeptLog(store.conn, "node-a")
    event_bus.set_event_log(log)
    yield log
    event_bus.set_event_log(None)


def _durable(maxsize=8):
    live = event_bus.LiveSubscription(filter=event_bus.EventFilter(),
                                      queue=asyncio.Queue(maxsize=maxsize))
    return ev._Subscription("s1", live.filter, live, durable_id="sub-1",
                            cursor=event_bus.Cursor())


def _logged(log, n):
    events = []
    for _ in range(n):
        e = _event()
        log.append(e)
        events.append(e)
    return events


def _seqs(ws):
    return [int(m["cursor"].split(":")[-1]) for m in ws.sent if "event" in m]


async def _pump_until(sub, ws, session, done):
    task = asyncio.create_task(ev._pump_subscription(sub, ws, session, asyncio.Lock()))
    for _ in range(200):
        if done():
            break
        await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_live_event_past_a_truncated_replay_does_not_move_the_cursor(store, log, monkeypatch):
    monkeypatch.setattr(ev, "_REPLAY_MAX_EVENTS", 2)
    monkeypatch.setattr(ev, "_REPLAY_BATCH", 1)
    _grant(store, "g-1", CONTAINER)
    _logged(log, 6)
    session, ws, sub = _session(store, _auth()), _FakeSocket(), _durable()

    await ev._replay(sub, ws, session, asyncio.Lock())
    assert _seqs(ws) == [1, 2] and not sub.in_step

    live = _logged(log, 1)[0]                      # seq 7, past the gap 3..6
    sub.live.offer(live)
    await _pump_until(sub, ws, session, lambda: 7 in _seqs(ws))

    delivered = _seqs(ws)
    contiguous = max(s for s in range(1, 8) if all(k in delivered for k in range(1, s + 1)))
    assert sub.cursor.to_dict()["node-a"] <= contiguous, (delivered, str(sub.cursor))

    acked = ev._persist_cursor(store, sub, "node-a:7", _auth())
    assert acked.to_dict()["node-a"] <= contiguous, "the ack stored the gap as delivered"


@pytest.mark.asyncio
async def test_a_durable_queue_that_drops_reads_the_gap_from_the_log(store, log):
    _grant(store, "g-1", CONTAINER)
    session, ws, sub = _session(store, _auth()), _FakeSocket(), _durable(maxsize=2)
    await ev._replay(sub, ws, session, asyncio.Lock())
    assert sub.in_step, "a replay that read the log to its end is in step"

    for e in _logged(log, 5):                      # the queue holds 2, so 3 are dropped
        sub.live.offer(e)
    assert sub.live.dropped == 3

    await _pump_until(sub, ws, session, lambda: set(_seqs(ws)) >= {1, 2, 3, 4, 5})
    assert sorted(set(_seqs(ws))) == [1, 2, 3, 4, 5], "dropped events were skipped, not re-read"
    assert sub.cursor.to_dict()["node-a"] == 5
