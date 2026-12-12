"""The pace times Origin's health check on the route Origin serves.

It asked `/health`, which Origin answers 404, so every probe read as no answer and every paced job
slowed to its floor: the promote's ledger co-sign ran at 6% of its rate for minutes (B-7457). The
route is read from Origin's own app here, so a renamed health route fails this test, not a
deploy's timing.
"""
from __future__ import annotations

import httpx
import pytest

from mantle import config
from mantle.system import pace


def test_origin_serves_the_route_the_pace_probes():
    origin = pytest.importorskip("origin.main")
    routes = {getattr(r, "path", None) for r in origin.app.routes}
    assert pace.ORIGIN_HEALTH in routes, sorted(p for p in routes if p and "health" in p)


def test_the_probe_asks_that_route_and_times_a_200(monkeypatch):
    asked = []

    def get(url, timeout):
        asked.append(url)
        return httpx.Response(200)
    monkeypatch.setattr(config, "ORIGIN_URI", "http://origin.test/", raising=False)
    monkeypatch.setattr(httpx, "get", get)
    assert pace.origin_health() is not None
    assert asked == ["http://origin.test" + pace.ORIGIN_HEALTH]


def test_a_404_is_no_answer(monkeypatch):
    monkeypatch.setattr(config, "ORIGIN_URI", "http://origin.test", raising=False)
    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(404))
    assert pace.origin_health() is None
