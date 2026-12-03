"""A watchdog that dumps every thread's stack when an offloaded store call runs too long.

A process whose worker threads are all stuck still answers on the event loop, so from outside it
looks alive and does nothing. The question then is always the same: what is each thread waiting
on? This module answers it from inside the process, with no tool attached.

Each offloaded call (`dependencies.offload_sync`, `thread_lanes.events_call`) runs under `track`,
which records its start time and name while it runs. A daemon thread looks every `STALL_S / 4`
seconds. When a call has run for `STALL_S` or longer, it logs a warning naming each such call and
writes every thread's stack with `faulthandler.dump_traceback(all_threads=True)`, so the dump
names the frame each thread waits in. It dumps at most once per `STALL_S`, so a stall that lasts
an hour writes a dump every `STALL_S`, not one per check.

`MANTLE_STALL_S` sets the threshold; 0 turns the watchdog off.
"""
from __future__ import annotations

import faulthandler
import itertools
import logging
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)

#: How long an offloaded call runs before the watchdog dumps every thread, in seconds.
STALL_S = float(os.environ.get("MANTLE_STALL_S", "30") or 0)

_calls: dict[int, tuple[float, str, int]] = {}
_calls_lock = threading.Lock()
_ids = itertools.count()
_started = threading.Event()


def _name(fn) -> str:
    inner = getattr(fn, "func", fn)
    return getattr(inner, "__qualname__", None) or repr(inner)


def track(fn):
    """`fn` wrapped so the watchdog sees it while it runs."""
    name = _name(fn)

    def run(*args, **kwargs):
        key = next(_ids)
        with _calls_lock:
            _calls[key] = (time.monotonic(), name, threading.get_ident())
        try:
            return fn(*args, **kwargs)
        finally:
            with _calls_lock:
                _calls.pop(key, None)
    return run


def stalled(stall_s: float, now: float | None = None) -> list[tuple[float, str, int]]:
    """The tracked calls running for `stall_s` or longer: (seconds, name, thread id), oldest first."""
    now = time.monotonic() if now is None else now
    with _calls_lock:
        rows = [(now - t0, name, tid) for t0, name, tid in _calls.values() if now - t0 >= stall_s]
    return sorted(rows, reverse=True)


def check(stall_s: float, file=None) -> bool:
    """One look: when any call has stalled, log it and dump every thread's stack to `file`.
    True when it dumped."""
    rows = stalled(stall_s)
    if not rows:
        return False
    logger.warning("store calls stalled past %gs: %s", stall_s,
                   "; ".join(f"{name} on thread {tid} for {secs:.1f}s" for secs, name, tid in rows))
    out = file if file is not None else sys.stderr
    try:
        out.flush()
    except Exception:
        pass
    faulthandler.dump_traceback(file=out, all_threads=True)
    return True


def start(stall_s: float | None = None, file=None) -> threading.Thread | None:
    """Start the watchdog thread, once per process. None when it is off or already running."""
    stall_s = STALL_S if stall_s is None else stall_s
    if stall_s <= 0 or _started.is_set():
        return None
    _started.set()

    def loop():
        last = 0.0
        while True:
            time.sleep(stall_s / 4)
            if time.monotonic() - last < stall_s:
                continue
            try:
                if check(stall_s, file):
                    last = time.monotonic()
            except Exception:
                logger.exception("stall watchdog check failed")

    t = threading.Thread(target=loop, name="mantle-stall-watchdog", daemon=True)
    t.start()
    return t
