"""A request that takes SLOW_S or longer is logged with its path, its lane and how busy the bulk lane
was, so a slow call in a client's record can be read in Mantle's log as queueing or as its own work."""
from __future__ import annotations

import logging

import anyio
import pytest

from mantle.services import thread_lanes


def _call(path: str, pause: float, kind: str = "http") -> None:
    async def app(scope, receive, send):
        await anyio.sleep(pause)

    async def go():
        await thread_lanes.ThreadLanes(app)({"type": kind, "path": path, "method": "POST"}, None, None)

    anyio.run(go)


@pytest.fixture
def slow(monkeypatch, caplog):
    monkeypatch.setattr(thread_lanes, "SLOW_S", 0.05)
    caplog.set_level(logging.WARNING, logger=thread_lanes.__name__)
    return caplog


def test_a_slow_mcp_call_is_logged_with_its_lane_and_the_bulk_lane_s_load(slow):
    _call("/mcp", 0.1)
    [line] = [r.getMessage() for r in slow.records]
    assert line.startswith("slow request: POST /mcp on the bulk lane took ")
    assert f"bulk lane 0 of {thread_lanes.BULK_THREADS} threads busy" in line


def test_a_fast_call_and_a_long_websocket_log_nothing(slow):
    _call("/artifacts", 0.0)
    _call("/events", 0.1, kind="websocket")
    assert not slow.records
