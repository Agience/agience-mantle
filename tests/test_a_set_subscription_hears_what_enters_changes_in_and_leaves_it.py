"""A subscription to a set hears each artifact enter it, change in it and leave it, once each.

A subscriber names a set with `where`, in the recall filter syntax (`context.role:x
context.state:open`). Each change event about an artifact it may read is sent as what it means for
that set: `set.entered`, `set.changed` or `set.left`, or not at all. Context is sealed at rest and
the feed carries none of it, so the set is judged on the artifact as the store holds it, opened as a
search opens it. A durable subscription keeps the set with its cursor, so a resume hears what it
missed against the set as it stood there. No event names an artifact the subscriber cannot read.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.responses import Response
from starlette.requests import Request
from starlette.websockets import WebSocketState

from mantle.entities.subscription import Subscription, load_subscription, save_subscription
from mantle.events import event_bus, sets
from mantle.events.row_feed import KeptLog
from mantle.routers import artifacts_router as artifacts
from mantle.routers import events_router as ev
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_title_is_content_and_sealed_at_rest import _auth, db  # noqa: F401
from .test_there_is_no_promotion_state import USER

WHERE = "context.role:x context.state:open"


class _Socket:
    client_state = WebSocketState.CONNECTED

    def __init__(self):
        self.sent = []

    async def send_json(self, msg):
        self.sent.append(msg)


class _Board:
    """A collection of tickets on a real node, written as USER."""

    def __init__(self, db):
        self.db = db
        with acting_as(USER, principal_type="user"):
            self.id = ws.create_container(db, USER, content_type="application/vnd.agience.collection+json",
                                          name="Board").id

    async def open(self, title, **ctx):
        req = Request({"type": "http", "method": "POST", "headers": [], "path": "/artifacts",
                       "query_string": b""})
        with acting_as(USER, principal_type="user"):
            made = await artifacts.create_artifact(
                request=req, response=Response(), auth=_auth(), store_db=self.db,
                body=artifacts.CreateArtifactRequest(container_id=self.id, content=title,
                                                     context=json.dumps({"title": title, **ctx})))
        return made["id"]

    async def set(self, aid, title, **ctx):
        with acting_as(USER, principal_type="user"):
            await artifacts.update_artifact(
                artifact_id=aid, response=Response(), auth=_auth(), store_db=self.db,
                body=artifacts.UpdateArtifactRequest(context=json.dumps({"title": title, **ctx})))

    def event(self, aid, name="artifact.updated"):
        return event_bus.Event(name=name, payload={"artifact": {"id": aid}}, container_id=self.id,
                               artifact_id=aid)


def _session(db):
    return SimpleNamespace(auth=_auth(), valid=lambda: True, store_db=db)


def _sub(board, view, durable_id=None, cursor=None):
    f = event_bus.EventFilter(container_id=board.id, where=WHERE)
    live = event_bus.LiveSubscription(filter=f, queue=asyncio.Queue(maxsize=32))
    return ev._Subscription("s1", f, live, durable_id=durable_id, cursor=cursor, view=view)


async def _pump(sub, db, *events):
    """The live path: each event through `_pump_subscription`, as USER's socket sends it."""
    socket = _Socket()
    with acting_as(USER, principal_type="user"):
        for e in events:
            sub.queue.put_nowait(e)
        task = asyncio.create_task(ev._pump_subscription(sub, socket, _session(db), asyncio.Lock()))
        while not sub.queue.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)             # the last event's judge and send
        task.cancel()
    return [(m["event"], m["payload"]["artifact"]["id"]) for m in socket.sent]


@pytest.fixture
def readable(monkeypatch):
    """USER reads every artifact but the one named `secret` in `hidden`."""
    hidden = set()
    monkeypatch.setattr(ev, "_container_access", lambda session: (None, None))
    monkeypatch.setattr(ev, "_event_visible_to", lambda auth, event, access: event.artifact_id not in hidden)
    return hidden


def test_a_where_is_the_recall_filter_syntax_and_names_filters_only():
    held = sets.compile_where(WHERE)
    assert callable(held)
    for bad in ("", "a search term", "state:open"):
        with pytest.raises(sets.WhereError):
            sets.compile_where(bad)


async def test_one_event_when_an_item_enters_one_when_it_changes_in_it_one_when_it_leaves(
        db, readable):  # noqa: F811
    board = _Board(db)
    sub = _sub(board, sets.SetView(sets.compile_where(WHERE)))
    a = await board.open("ticket a", role="x", state="working")
    assert await _pump(sub, db, board.event(a, "artifact.created")) == [], "outside the set"
    await board.set(a, "ticket a", role="x", state="open")
    assert await _pump(sub, db, board.event(a)) == [(sets.ENTERED, a)]
    await board.set(a, "ticket a, retitled", role="x", state="open")
    assert await _pump(sub, db, board.event(a)) == [(sets.CHANGED, a)]
    await board.set(a, "ticket a, retitled", role="x", state="working")
    assert await _pump(sub, db, board.event(a)) == [(sets.LEFT, a)]
    await board.set(a, "ticket a, retitled", role="x", state="done")
    assert await _pump(sub, db, board.event(a)) == [], "outside the set again"
    other = event_bus.Event(name="artifact.invoke.run", payload={}, container_id=board.id, artifact_id=a)
    assert await _pump(sub, db, other) == [], "an event that is not a change says nothing of the set"


async def test_no_event_names_an_artifact_the_subscriber_cannot_read(db, readable):  # noqa: F811
    board = _Board(db)
    sub = _sub(board, sets.SetView(sets.compile_where(WHERE)))
    secret = await board.open("secret", role="x", state="open")
    readable.add(secret)
    assert await _pump(sub, db, board.event(secret, "artifact.created")) == []
    assert secret not in sub.view.members


async def test_a_durable_set_resumed_from_its_cursor_hears_what_it_missed(db, readable):  # noqa: F811
    board = _Board(db)
    log = KeptLog(db.conn, "node-a")
    was = event_bus.event_log()
    event_bus.set_event_log(log)
    try:
        stored = save_subscription(db, Subscription(
            name="board", owner_id=USER, filter=event_bus.EventFilter(container_id=board.id, where=WHERE)))
        a = await board.open("ticket a", role="x", state="open")
        b = await board.open("ticket b", role="x", state="working")
        # The first socket starts with the set as it stands (a), and acks.
        first = _sub(board, sets.SetView(sets.compile_where(WHERE), {a}), durable_id=stored.id)
        ev._persist_cursor(db, first, None, _auth())
        assert load_subscription(db, stored.id).members == [a]
        mark = log.head()
        # Away: a leaves, b enters.
        await board.set(a, "ticket a", role="x", state="working")
        log.append(board.event(a))
        await board.set(b, "ticket b", role="x", state="open")
        log.append(board.event(b))
        # The second socket resumes from the cursor and set the first one stored.
        resumed = ev._load_durable(db, stored.id, _auth())
        second = _sub(board, sets.SetView(sets.compile_where(resumed.filter.where), resumed.members),
                      durable_id=stored.id, cursor=mark)
        socket = _Socket()
        with acting_as(USER, principal_type="user"):
            await ev._replay(second, socket, _session(db), asyncio.Lock())
        got = [(m["event"], m["payload"]["artifact"]["id"], m.get("replay")) for m in socket.sent]
        assert (sets.LEFT, a, True) in got and (sets.ENTERED, b, True) in got
        assert [g for g in got if g[0].startswith("set.")] == got, got
    finally:
        event_bus.set_event_log(was)


def test_a_seed_is_what_the_where_selects_now_among_what_the_subscriber_reads(db):  # noqa: F811
    board = _Board(db)
    a = asyncio.run(board.open("ticket a", role="x", state="open"))
    asyncio.run(board.open("ticket b", role="x", state="working"))
    with acting_as(USER, principal_type="user"):
        got = sets.seed(db, USER, sets.compile_where(WHERE), container_id=board.id)
    assert got == {a}
