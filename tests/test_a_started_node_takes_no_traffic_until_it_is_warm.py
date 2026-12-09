"""A started node takes no traffic until its warm-up is done or its bound passes.

The server opens its port only once the start-up ends, and the start-up awaits `warmup.hold`, so no
request reaches a cold resolver. A warm-up past its bound stops holding: the node takes traffic, and
the people not yet warmed warm at their first search.
"""
from __future__ import annotations

import asyncio
import inspect
import threading
import time

from mantle.services import warmup


def _reset():
    warmup._state.update(until=None, done=True, warmed=0, of=0)


def test_the_start_up_holds_until_the_warm_up_is_done():
    gate = threading.Event()
    warmed = []

    def warm(db, p):
        gate.wait(5)
        warmed.append(p)

    try:
        th = warmup.start(object(), bound=10, principals=["u-1", "u-2"], warm=warm)
        threading.Timer(0.2, gate.set).start()
        t0 = time.monotonic()
        asyncio.run(warmup.hold(th))
        assert warmed == ["u-1", "u-2"] and warmup.ready()
        assert time.monotonic() - t0 >= 0.15
    finally:
        gate.set()
        _reset()


def test_the_start_up_stops_holding_once_the_bound_passes():
    gate = threading.Event()
    try:
        th = warmup.start(object(), bound=0.3, principals=["u-1"], warm=lambda db, p: gate.wait(5))
        t0 = time.monotonic()
        asyncio.run(warmup.hold(th))
        assert time.monotonic() - t0 < 3 and warmup.ready()
    finally:
        gate.set()
        _reset()


def test_a_node_with_no_one_to_warm_is_not_held():
    asyncio.run(warmup.hold(warmup.start(object(), bound=60, principals=[])))
    assert warmup.ready()
    _reset()


def test_the_server_start_up_awaits_the_warm_up():
    from mantle import main
    assert "await warmup.hold(warmup.start(" in inspect.getsource(main.lifespan)
