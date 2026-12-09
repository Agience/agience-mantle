"""Two thread lanes for the request-path offload: machine traffic cannot take the threads a person's reads run on.

Every store call a request makes runs in a worker thread (`dependencies.offload_sync`). With one shared pool,
a burst of machine traffic on /mcp (Board listeners, agents paging get_children a thousand rows at a time) holds
every thread, and a person's list call from the web app waits for one before it starts: the process answers
/version at once while a list call takes seconds.

So the offload has two lanes. A request on a bulk path (`BULK_PATHS`: the MCP surface) runs its store calls on its
own small limiter of `BULK_THREADS` threads; every other request runs on anyio's default limiter. A bulk burst then
queues on its own lane, and an interactive call always finds a thread.

A thread is not the core, though. The store work is GIL-bound and the interpreter switches between runnable threads
in turn, so with k bulk threads running an interactive call gets about 1/(k+1) of the core and takes k+1 times as
long. So bulk work also gives way: while any interactive store call is in flight, a bulk thread waits at its
next checkpoint (`checkpoint`), with the GIL released, for at most `YIELD_S` at a time, so bulk work still moves
under a steady interactive load. A bulk call checks in once, before it starts, when it holds no lock. It never waits
inside a store statement: there it may hold a lock an interactive call needs (a search index lock, the write lock),
and the interactive call would then wait on the bulk thread while the bulk thread waits on it, so every few thousand
SQLite steps would cost a full `YIELD_S` on both lanes.

The /events websocket has a lane of its own (`EVENTS`, `EVENTS_THREADS` threads). Every Board listener and agent
holds one, and each handshake resolves its token in a worker thread. When many connect at once, as they do the
moment Mantle starts, those handshakes would otherwise hold every default thread and no person's read would start.
On their own lane they give way to interactive calls as bulk work does. A handshake (`events_call`) that finds
every events thread busy is refused at once, and one that waits past `EVENTS_AUTH_S` is refused too: the socket
closes with 1013, try again later, so a held store lock leaves at most `EVENTS_THREADS` handshakes parked.

A search has a lane of its own (`SEARCH`, `SEARCH_THREADS` threads), whatever lane its request is on
(`search_call`). A search over a large account runs for minutes; on the lane of its request, a few of them
held every bulk thread, and a single-artifact read over /mcp waited behind them. On its own lane a search
never takes a thread another call needs, and while it runs it gives way at its checkpoints to every other
store call in flight (`_others`), bulk ones included, so a read is not slowed by searches sharing the core.
A search also has a time limit (`SEARCH_LIMIT_S`), counted from when it is offered to the lane, so time it
queues for a thread counts. Past it the search stops at its next checkpoint, or inside the SQLite read it is
in, and raises `SearchTimedOut` (`search.mantle.sse.limit`), which the route answers as a refusal to retry.

The lane is a context variable set by `ThreadLanes`, a pure ASGI middleware, from the path and the scope type,
before any dependency runs; `offload_sync` reads it. The search index queue already runs on its own thread pool and is not a
request: it is outside both lanes. One process still serves both lanes; running /mcp in a second process needs the
event back-plane first (`scripts/serve.py`).
"""
from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
from contextlib import contextmanager

import anyio
import anyio.to_thread
from anyio.lowlevel import RunVar

from mantle.search.mantle.sse import limit as _limit
from mantle.search.mantle.sse.limit import SearchTimedOut  # noqa: F401 — the lane's refusal, named here

#: Paths whose requests run on the bulk lane: machine traffic, not a person waiting on a page.
BULK_PATHS = ("/mcp",)
#: Threads on the bulk lane. Small on purpose: it bounds how many bulk calls run at once.
BULK_THREADS = 4
#: Threads on the search lane: at most this many searches run at once, and the rest queue.
SEARCH_THREADS = 2
#: The longest a search runs, in seconds, from when it is offered to the lane (MANTLE_SEARCH_LIMIT_S).
SEARCH_LIMIT_S = float(os.getenv("MANTLE_SEARCH_LIMIT_S", "30") or 30)
#: Websocket paths whose connections run on the events lane.
EVENTS_PATHS = ("/events",)
#: Threads on the events lane: handshakes queue on these and never take a default thread.
EVENTS_THREADS = 4
#: The longest one checkpoint holds a bulk thread while interactive calls run, in seconds.
YIELD_S = 0.25
#: An HTTP request that takes at least this many seconds is logged with its lane and how busy the
#: bulk lane was, so a slow call can be told apart as queueing or as its own work (MANTLE_SLOW_REQUEST_S).
SLOW_S = float(os.getenv("MANTLE_SLOW_REQUEST_S", "5") or 5)

logger = logging.getLogger(__name__)

INTERACTIVE = "interactive"
BULK = "bulk"
EVENTS = "events"
SEARCH = "search"

_lane: contextvars.ContextVar[str] = contextvars.ContextVar("mantle_thread_lane", default=INTERACTIVE)
#: One limiter per lane other than the default, per event loop: a limiter belongs to the loop it was made on.
_limiters: dict[str, RunVar[anyio.CapacityLimiter]] = {
    BULK: RunVar("mantle_bulk_limiter"),
    EVENTS: RunVar("mantle_events_limiter"),
    SEARCH: RunVar("mantle_search_limiter"),
}
_THREADS = {BULK: BULK_THREADS, EVENTS: EVENTS_THREADS, SEARCH: SEARCH_THREADS}


def _on(path: str, paths) -> bool:
    return any(path == p or path.startswith(p + "/") for p in paths)


def lane_of(path: str, kind: str = "http") -> str:
    """The lane a request (kind "http") or a websocket (kind "websocket") on path runs its store calls on."""
    if kind == "websocket":
        return EVENTS if _on(path, EVENTS_PATHS) else INTERACTIVE
    return BULK if _on(path, BULK_PATHS) else INTERACTIVE


def current() -> str:
    return _lane.get()


#: Interactive store calls in flight, and the event set while there are none.
_interactive = [0]
_interactive_lock = threading.Lock()
_idle = threading.Event()
_idle.set()
#: Set on a worker thread for the length of a bulk store call.
_thread = threading.local()


#: Store calls in flight that are not searches, on any lane, and the event set while there are none.
_others = [0]
_others_idle = threading.Event()
_others_idle.set()


@contextmanager
def other_call():
    """Hold searches back for the length of one store call that is not a search."""
    with _interactive_lock:
        _others[0] += 1
        _others_idle.clear()
    try:
        yield
    finally:
        with _interactive_lock:
            _others[0] -= 1
            if _others[0] == 0:
                _others_idle.set()


@contextmanager
def interactive_call():
    """Hold bulk work back for the length of one interactive store call."""
    with _interactive_lock:
        _interactive[0] += 1
        _idle.clear()
    try:
        yield
    finally:
        with _interactive_lock:
            _interactive[0] -= 1
            if _interactive[0] == 0:
                _idle.set()


def checkpoint() -> None:
    """On a search's thread, give way to every other store call in flight, and raise `SearchTimedOut` once
    the search is past its time limit; on a bulk call's thread, give way to the interactive calls in flight.
    Each wait is at most `YIELD_S`, with the GIL released. Elsewhere a no-op. The caller holds no write
    transaction."""
    if getattr(_thread, "search", False):
        _limit.check()
        if not _others_idle.is_set():
            _others_idle.wait(YIELD_S)
    elif getattr(_thread, "bulk", False) and not _idle.is_set():
        _idle.wait(YIELD_S)


def search_call(fn, limit_s: float | None = None):
    """`fn` run as a search: it gives way at every checkpoint to the store calls in flight that are not
    searches, and stops once `limit_s` (`SEARCH_LIMIT_S` when None) has passed since this call, the time
    it queues for a thread included."""
    deadline = time.monotonic() + (SEARCH_LIMIT_S if limit_s is None else limit_s)

    def run(*args):
        _thread.search = True
        _limit.begin(deadline)
        try:
            checkpoint()
            return fn(*args)
        finally:
            _thread.search = False
            _limit.end()
    return run


def search_limiter() -> anyio.CapacityLimiter:
    """The search lane's limiter."""
    return _limiter_of(SEARCH)


def bulk_call(fn):
    """`fn` run as a bulk call: it checks in once before it starts, holding nothing, and then runs through."""
    def run(*args):
        _thread.bulk = True
        try:
            checkpoint()
            return fn(*args)
        finally:
            _thread.bulk = False
    return run


def gives_way() -> bool:
    """True on every lane but the default: its calls give way to the interactive calls in flight."""
    return _lane.get() != INTERACTIVE


def limiter() -> anyio.CapacityLimiter:
    """The limiter of the current request's lane."""
    return _limiter_of(_lane.get())


def _limiter_of(lane: str) -> anyio.CapacityLimiter:
    if lane not in _limiters:
        return anyio.to_thread.current_default_thread_limiter()
    try:
        return _limiters[lane].get()
    except LookupError:
        lim = anyio.CapacityLimiter(_THREADS[lane])
        _limiters[lane].set(lim)
        return lim


class ThreadLanes:
    """ASGI middleware: sets the lane of each HTTP request and websocket from its path, for its whole length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        lane = lane_of(scope.get("path") or "", kind)
        token = _lane.set(lane)
        started = time.monotonic()
        try:
            return await self.app(scope, receive, send)
        finally:
            _lane.reset(token)
            took = time.monotonic() - started
            if kind == "http" and took >= SLOW_S:
                bulk = _limiter_of(BULK)
                logger.warning("slow request: %s %s on the %s lane took %.1f s; bulk lane %d of %d threads busy",
                               scope.get("method", ""), scope.get("path", ""), lane, took,
                               bulk.borrowed_tokens, int(bulk.total_tokens))


# ---------------------------------------------------------------------------
# The /events handshake lane

#: The longest a handshake waits for its token to resolve, in seconds.
EVENTS_AUTH_S = 10.0

#: Handshake calls holding or about to hold an events thread, counted until the thread itself ends.
_events_busy = [0]
_events_lock = threading.Lock()


class LaneFull(Exception):
    """The /events lane has no thread free: the client is told to try again later."""


def events_busy() -> int:
    return _events_busy[0]


async def events_call(fn, *args):
    """`fn(*args)` on the /events lane: `EVENTS_THREADS` threads of its own, never the default lane.

    Every Board listener and web tab opens a socket, and each handshake resolves a token against
    the store. On the default lane a burst of handshakes behind a held store lock takes every
    thread, and the page reads queue behind them. Here a handshake that finds every events thread
    busy raises `LaneFull` at once, and one that does not answer in `EVENTS_AUTH_S` raises
    `TimeoutError`; either way the socket is refused with "try again later".

    A call is counted until its thread ends, not until the caller stops waiting, so a thread
    stuck in the store still holds its place, and the lane never grows past `EVENTS_THREADS`
    threads. The caller does not wait on it (`abandon_on_cancel`), so a stuck thread neither holds
    the handshake nor blocks shutdown."""
    from mantle.services import stall_watchdog

    with _events_lock:
        if _events_busy[0] >= EVENTS_THREADS:
            raise LaneFull(f"all {EVENTS_THREADS} events threads are busy")
        _events_busy[0] += 1
    state = {"started": False, "settled": False}
    tracked = stall_watchdog.track(fn)

    def run():
        with _events_lock:
            if state["settled"]:
                return None
            state["started"] = True
        try:
            return bulk_call(tracked)(*args)
        finally:
            with _events_lock:
                _events_busy[0] -= 1

    try:
        with anyio.fail_after(EVENTS_AUTH_S):
            return await anyio.to_thread.run_sync(run, limiter=_limiter_of(EVENTS), abandon_on_cancel=True)
    finally:
        # A call abandoned before its thread took it never runs, so it is uncounted here.
        with _events_lock:
            if not state["started"] and not state["settled"]:
                state["settled"] = True
                _events_busy[0] -= 1
