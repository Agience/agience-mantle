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
long (B-987). So bulk work also gives way: while any interactive store call is in flight, a bulk thread waits at its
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

The lane is a context variable set by `ThreadLanes`, a pure ASGI middleware, from the path and the scope type,
before any dependency runs; `offload_sync` reads it. The search index queue already runs on its own thread pool and is not a
request: it is outside both lanes. One process still serves both lanes; running /mcp in a second process needs the
event back-plane first (`scripts/serve.py`).
"""
from __future__ import annotations

import contextvars
import threading
from contextlib import contextmanager

import anyio
import anyio.to_thread
from anyio.lowlevel import RunVar

#: Paths whose requests run on the bulk lane: machine traffic, not a person waiting on a page.
BULK_PATHS = ("/mcp",)
#: Threads on the bulk lane. Small on purpose: it bounds how many bulk calls run at once.
BULK_THREADS = 4
#: Websocket paths whose connections run on the events lane.
EVENTS_PATHS = ("/events",)
#: Threads on the events lane: handshakes queue on these and never take a default thread.
EVENTS_THREADS = 4
#: The longest one checkpoint holds a bulk thread while interactive calls run, in seconds.
YIELD_S = 0.25

INTERACTIVE = "interactive"
BULK = "bulk"
EVENTS = "events"

_lane: contextvars.ContextVar[str] = contextvars.ContextVar("mantle_thread_lane", default=INTERACTIVE)
#: One limiter per lane other than the default, per event loop: a limiter belongs to the loop it was made on.
_limiters: dict[str, RunVar[anyio.CapacityLimiter]] = {
    BULK: RunVar("mantle_bulk_limiter"),
    EVENTS: RunVar("mantle_events_limiter"),
}
_THREADS = {BULK: BULK_THREADS, EVENTS: EVENTS_THREADS}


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
    """On a bulk call's thread, give way to the interactive calls in flight, for at most `YIELD_S`. Elsewhere a
    no-op. The caller holds no write transaction."""
    if getattr(_thread, "bulk", False) and not _idle.is_set():
        _idle.wait(YIELD_S)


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
        token = _lane.set(lane_of(scope.get("path") or "", kind))
        try:
            return await self.app(scope, receive, send)
        finally:
            _lane.reset(token)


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
