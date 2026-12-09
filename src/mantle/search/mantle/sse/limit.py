"""A search's time limit, as the thread running it holds it.

A search over a reader of thousands of collections, each its own owner, can run for minutes: its
narrowing reads every owner's postings in one statement and opens them one owner at a time. Every
search therefore runs to a deadline, set on its thread by whoever runs it (`thread_lanes.search_call`
in the service) with `begin` and cleared with `end`. The search checks it at its stage boundaries
(`check`) and holds each long SQLite read to it (`bounded`), so past the deadline it stops where it
stands and raises `SearchTimedOut`. A thread with no deadline is never stopped.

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
from typing import Optional

#: SQLite virtual-machine steps between two looks at the deadline inside one statement.
STEPS = 10_000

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


@contextmanager
def bounded(conn: sqlite3.Connection):
    """One read statement on `conn` held to this thread's deadline: past it, SQLite interrupts the
    statement and `SearchTimedOut` is raised. With no deadline set, nothing changes. For reads only:
    an interrupted statement inside a write transaction would roll the caller's transaction back."""
    if deadline() is None:
        yield
        return
    check()
    conn.set_progress_handler(past, STEPS)
    try:
        yield
    except sqlite3.OperationalError as exc:
        if past() and "interrupt" in str(exc).lower():
            raise SearchTimedOut("the search ran past its time limit") from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)
