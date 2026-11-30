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
under a steady interactive load. A bulk call checks in before it starts, at every few thousand SQLite steps (the
store's connection calls `sql_checkpoint` from its progress handler, outside a write transaction only, so a waiting
thread never holds the write lock).

The lane is a context variable set by `ThreadLanes`, a pure ASGI middleware, from the request path, before any
dependency runs; `offload_sync` reads it. The search index queue already runs on its own thread pool and is not a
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
#: The longest one checkpoint holds a bulk thread while interactive calls run, in seconds.
YIELD_S = 0.25

INTERACTIVE = "interactive"
BULK = "bulk"

_lane: contextvars.ContextVar[str] = contextvars.ContextVar("mantle_thread_lane", default=INTERACTIVE)
#: One bulk limiter per event loop: a limiter belongs to the loop it was made on.
_bulk: RunVar[anyio.CapacityLimiter] = RunVar("mantle_bulk_limiter")


def lane_of(path: str) -> str:
    """The lane a request on path runs its store calls on."""
    for p in BULK_PATHS:
        if path == p or path.startswith(p + "/"):
            return BULK
    return INTERACTIVE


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


def sql_checkpoint(conn) -> int:
    """The store connection's SQLite progress handler: `checkpoint`, outside a write transaction. Returns 0, so the
    statement goes on."""
    if getattr(_thread, "bulk", False) and not _idle.is_set() and not conn.in_transaction:
        _idle.wait(YIELD_S)
    return 0


def bulk_call(fn):
    """`fn` run as a bulk call: it checks in before it starts, and its thread's checkpoints give way."""
    def run(*args):
        _thread.bulk = True
        try:
            checkpoint()
            return fn(*args)
        finally:
            _thread.bulk = False
    return run


def limiter() -> anyio.CapacityLimiter:
    """The limiter of the current request's lane."""
    if _lane.get() != BULK:
        return anyio.to_thread.current_default_thread_limiter()
    try:
        return _bulk.get()
    except LookupError:
        lim = anyio.CapacityLimiter(BULK_THREADS)
        _bulk.set(lim)
        return lim


class ThreadLanes:
    """ASGI middleware: sets the lane of each HTTP request from its path, for the whole request."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        token = _lane.set(lane_of(scope.get("path") or ""))
        try:
            return await self.app(scope, receive, send)
        finally:
            _lane.reset(token)
