"""The event-loop watchdog: a loop that stops answering takes the process down with its stacks.

Every route, `/health` among them, is served from one event loop. A call that blocks on that loop
(a lock with no timeout, a network wait) freezes all of them while the daemon threads keep
running, so the process looks alive and serves nothing. The watchdog is a daemon thread that asks
the loop to answer every `INTERVAL_S`. A loop that does not answer within `STALL_S` gets every
thread's stack written to stderr, so the cause is in the journal. If the loop has still not
answered once the stacks are written, the process exits, so the service manager starts it again.
A loop that answered meanwhile (a starved machine, not a blocked loop) is left running: a restart
there only adds a cold start to the wait.
"""
from __future__ import annotations

import asyncio
import faulthandler
import logging
import os
import sys
import threading
from typing import Callable, Optional, TextIO

logger = logging.getLogger(__name__)

#: How often the loop is asked to answer.
INTERVAL_S = 2.0
#: How long the loop has to answer. No healthy loop holds a turn this long.
STALL_S = 30.0
#: The exit status of a process the watchdog stops.
EXIT_STATUS = 70


def _exit() -> None:
    os._exit(EXIT_STATUS)


class LoopWatchdog:
    """Asks a loop to answer, and acts once if it does not."""

    def __init__(self, loop: asyncio.AbstractEventLoop, *, stall_s: float = STALL_S,
                 interval_s: float = INTERVAL_S,
                 on_stall: Optional[Callable[[], None]] = None,
                 out: Optional[TextIO] = None):
        self.loop = loop
        self.stall_s = float(stall_s)
        self.interval_s = float(interval_s)
        self.on_stall = on_stall or _exit
        self.out = out
        self.stalled = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "LoopWatchdog":
        self._thread = threading.Thread(target=self._run, name="loop-watchdog", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            answered = threading.Event()
            try:
                self.loop.call_soon_threadsafe(answered.set)
            except RuntimeError:
                return                      # the loop is closed: nothing left to watch
            if answered.wait(self.stall_s) or self._stop.is_set():
                continue
            out = self.out or sys.stderr
            logger.critical("the event loop has not answered for %.0fs; every thread's stack "
                            "follows", self.stall_s)
            try:
                faulthandler.dump_traceback(file=out, all_threads=True)
                out.flush()
            except Exception:
                logger.exception("the stacks could not be written")
            if answered.is_set():
                logger.warning("the event loop answered while its stacks were written; "
                               "the process goes on")
                continue
            self.stalled = True
            logger.critical("the event loop still has not answered; the process exits")
            self.on_stall()
            return


def start(loop: asyncio.AbstractEventLoop) -> LoopWatchdog:
    """Watch `loop` with the standard bounds."""
    return LoopWatchdog(loop).start()
