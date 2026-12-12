"""A search's time limit, as the thread running it holds it.

A search over a reader of thousands of collections, each its own owner, can run for minutes: its
narrowing reads every owner's postings in one statement and opens them one owner at a time. Every
search therefore runs to a deadline, set on its thread by whoever runs it (`thread_lanes.search_call`
in the service) with `begin` and cleared with `end`. The search checks it at its stage boundaries
(`check`) and holds each long SQLite read to it (`bounded`), so past the deadline it stops where it
stands and raises `SearchTimedOut`. A thread with no deadline is never stopped.

A bounded read is stopped from outside: one watchdog thread interrupts its connection at the
deadline (`sqlite3.Connection.interrupt`). The statement itself runs no Python while it steps. A
progress handler would, and each call takes the GIL, which beside another busy Python thread waits
out that thread's switch interval on every call (B-7667).

`SearchTimedOut` is a `BaseException`. The search path reads a failed store read as "nothing found"
in many places, so a search that fails a lookup still answers; a timeout read that way would answer
part of a search as the whole of it. As a `BaseException` it passes every `except Exception` to the
caller, which answers it as a refusal to retry.

Stdlib only: the lexical arm imports it (`test_sse_lexical_arm_is_separable`).
"""
from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

_thread = threading.local()


class SearchTimedOut(BaseException):
    """A search ran past its time limit."""


def begin(deadline: float) -> None:
    """Hold this thread's search to `deadline`, a `time.monotonic()` reading."""
    _thread.deadline = deadline


def end() -> None:
    _thread.deadline = None


def deadline() -> Optional[float]:
    return getattr(_thread, "deadline", None)


def past() -> bool:
    """True once this thread's search is past its deadline; False with none set."""
    at = deadline()
    return at is not None and time.monotonic() >= at


def check() -> None:
    """Raise `SearchTimedOut` once this thread's search is past its deadline."""
    if past():
        raise SearchTimedOut("the search ran past its time limit")


class _Watchdog:
    """One thread that interrupts each bounded connection at its deadline."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._held: Dict[int, Tuple[float, sqlite3.Connection]] = {}
        self._next = 0
        self._thread: Optional[threading.Thread] = None

    def hold(self, conn: sqlite3.Connection, at: float) -> int:
        with self._cv:
            self._next += 1
            self._held[self._next] = (at, conn)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="search-deadline",
                                                daemon=True)
                self._thread.start()
            self._cv.notify()
            return self._next

    def release(self, token: int) -> None:
        with self._cv:
            self._held.pop(token, None)

    def _run(self) -> None:
        with self._cv:
            while True:
                now = time.monotonic()
                for token, (at, conn) in list(self._held.items()):
                    if at <= now:
                        del self._held[token]
                        conn.interrupt()
                soonest = min((at for at, _ in self._held.values()), default=None)
                self._cv.wait(None if soonest is None else max(0.0, soonest - now))


_watchdog = _Watchdog()


@contextmanager
def bounded(conn: sqlite3.Connection):
    """One read statement on `conn` held to this thread's deadline: past it, SQLite interrupts the
    statement and `SearchTimedOut` is raised. With no deadline set, nothing changes. For reads only:
    an interrupted statement inside a write transaction would roll the caller's transaction back.
    `conn` is this thread's own, so the interrupt reaches no other thread's statement."""
    at = deadline()
    if at is None:
        yield
        return
    check()
    token = _watchdog.hold(conn, at)
    try:
        yield
    except sqlite3.OperationalError as exc:
        if past() and "interrupt" in str(exc).lower():
            raise SearchTimedOut("the search ran past its time limit") from exc
        raise
    finally:
        _watchdog.release(token)
