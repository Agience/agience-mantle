"""Every per-event store is held to the Trash window: what is not kept, no order can reach.

One pass (`services.trash.expire_events`) deletes read receipts older than the window and the change
feed's kept events older than it that every durable subscription has read. A subscription that is
behind keeps its events, so a reader resuming from its cursor misses none. The access log keeps no
client address and no id, so the host's journal holds nothing that names who opened what.
"""
from __future__ import annotations

import logging
import pathlib
import sys
from datetime import datetime, timedelta, timezone

import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from mantle.db import lattice_api, read_receipts                        # noqa: E402
from mantle.entities.subscription import (                              # noqa: E402
    Subscription, advance_cursor, load_subscription, save_subscription)
from mantle.events import event_bus                                     # noqa: E402
from mantle.events.row_feed import CORE_ORIGIN, KeptLog, RowFeed        # noqa: E402
from mantle.services import trash                                       # noqa: E402
from mantle.system.logging_utils import RedactAccessFilter              # noqa: E402

NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)
OLD = (NOW - timedelta(days=trash.RETENTION_DAYS + 5)).timestamp()
NEW = (NOW - timedelta(days=1)).timestamp()


@pytest.fixture
def store(tmp_path):
    return lattice_api.LatticeDatabase(str(tmp_path / "s.db"), origin="node-a")


@pytest.fixture
def feed(store):
    made = RowFeed(store.conn, kept=KeptLog(store.conn, CORE_ORIGIN))
    event_bus.set_event_log(made)
    yield made
    event_bus.set_event_log(None)


def _append(feed, n, ts):
    for i in range(n):
        feed.kept.append(event_bus.Event(name="artifact.updated", payload={"i": i}, ts=ts))


def _kept(feed):
    return [e.seq for e in feed.kept.read_since("", limit=1000)]


def test_with_no_subscription_old_events_go_and_the_newest_stays(store, feed):
    _append(feed, 4, OLD)
    _append(feed, 2, NEW)
    trash.expire_events(store, NOW)
    assert _kept(feed) == [5, 6]

    _append(feed, 1, NEW)
    assert _kept(feed) == [5, 6, 7], "the origin's seq follows on after expiry"


def test_the_newest_event_stays_even_when_old(store, feed):
    _append(feed, 3, OLD)
    trash.expire_events(store, NOW)
    assert _kept(feed) == [3]
    _append(feed, 1, NEW)
    assert _kept(feed) == [3, 4]


def test_a_subscription_behind_misses_no_event(store, feed):
    sub = save_subscription(store, Subscription(name="slow", owner_id="u-1"))
    _append(feed, 5, OLD)
    advance_cursor(store, sub.id, "%s:2" % CORE_ORIGIN)
    _append(feed, 1, NEW)

    counts = trash.expire_events(store, NOW)
    assert counts["change_feed"] == 2
    resumed = load_subscription(store, sub.id).read(feed.kept)
    assert [e.seq for e in resumed] == [3, 4, 5, 6]


def test_a_subscription_that_never_read_an_origin_keeps_all_of_it(store, feed):
    save_subscription(store, Subscription(name="new", owner_id="u-1"))
    _append(feed, 3, OLD)
    assert trash.expire_events(store, NOW)["change_feed"] == 0
    assert _kept(feed) == [1, 2, 3]


def test_old_read_receipts_go(store, feed):
    read_receipts.write({("c-1", "a-1", "u-1"): ("user", OLD),
                         ("c-1", "a-2", "u-1"): ("user", NEW)}, db=store)
    assert trash.expire_events(store, NOW)["read_receipts"] == 1
    assert [r["artifact_id"] for r in read_receipts.list_for(store, "c-1")] == ["a-2"]


def _line(msg, args, name="uvicorn.access"):
    record = logging.LogRecord(name, logging.INFO, __file__, 1, msg, args, None)
    assert RedactAccessFilter().filter(record)
    return record.getMessage()


def test_an_access_line_names_no_client_and_no_id():
    aid = "3f2b9c1e-7a4d-4e8b-9c0d-1a2b3c4d5e6f"
    line = _line('%s - "%s %s HTTP/%s" %d',
                 ("203.0.113.9:5123", "GET", "/artifacts/%s/content?code=secret" % aid, "1.1", 200))
    assert line == '- - "GET /artifacts/:id/content HTTP/1.1" 200'


def test_a_websocket_line_names_no_client_and_no_id():
    line = _line('%s - "WebSocket %s" %s',
                 ("203.0.113.9:5123", "/events/3F2B9C1E7A4D4E8B9C0D1A2B3C4D5E6F?t=x", "[accepted]"),
                 name="uvicorn.error")
    assert line == '- - "WebSocket /events/:id" [accepted]'


def test_other_lines_keep_their_first_argument():
    assert _line("Started server process [%d]", (123,), name="uvicorn.error") == \
        "Started server process [123]"

