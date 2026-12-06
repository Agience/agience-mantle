"""Mantle times each answer by route template and serves the histograms at `GET /system/metrics`,
to a platform admin only, naming no id, principal or query text (`services.route_metrics`)."""
from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from mantle import main
from mantle.services import dependencies as deps
from mantle.services import route_metrics

SECRET_ID = "art-5346-do-not-show"
SECRET_QUERY = "quarterly-margin-secret"
SECRET_PATH = "/no-such-route/never-seen-5346"

LINE = re.compile(r'^mantle_http_request_duration_seconds_(bucket|sum|count)\{(.*)\} (\S+)$')


def _series(text):
    """{(method, route, status): {"count": n, "sum": s, "buckets": [(le, n), ...]}}"""
    out = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', m.group(2)))
        s = out.setdefault((labels["method"], labels["route"], labels["status"]),
                           {"buckets": []})
        if m.group(1) == "bucket":
            s["buckets"].append((labels["le"], int(m.group(3))))
        else:
            s[m.group(1)] = float(m.group(3))
    return out


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.setattr(deps, "is_platform_admin", lambda store, user_id: True)


@pytest.fixture
def http():
    route_metrics.reset()
    yield TestClient(main.app, raise_server_exceptions=False)
    route_metrics.reset()


def test_three_routes_are_counted_in_their_buckets(http, admin):
    sent = {"/version": 3, f"/artifacts/{SECRET_ID}": 2, f"/artifacts/{SECRET_ID}/versions": 1}
    statuses = {}
    for path, n in sent.items():
        for _ in range(n):
            statuses[path] = http.get(path).status_code

    r = http.get("/system/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "# TYPE mantle_http_request_duration_seconds histogram" in r.text
    got = _series(r.text)

    templates = {"/version": "/version",
                 f"/artifacts/{SECRET_ID}": "/artifacts/{artifact_id}",
                 f"/artifacts/{SECRET_ID}/versions": "/artifacts/{artifact_id}/versions"}
    for path, n in sent.items():
        key = ("GET", templates[path], route_metrics.status_class(statuses[path]))
        assert key in got, f"{key} not served: {sorted(got)}"
        s = got[key]
        assert s["count"] == n
        les = [le for le, _ in s["buckets"]]
        assert les == [repr(b) for b in route_metrics.BUCKETS] + ["+Inf"]
        counts = [c for _, c in s["buckets"]]
        assert counts == sorted(counts), "buckets are cumulative"
        assert counts[-1] == n
        assert counts[-2] == n, "a test request answers inside 30 s"
        assert 0 < s["sum"] < 30 * n


def test_a_person_who_is_not_an_admin_is_refused(http, monkeypatch):
    monkeypatch.setattr(deps, "is_platform_admin", lambda store, user_id: False)
    http.get("/version")
    r = http.get("/system/metrics")
    assert r.status_code == 403
    assert "mantle_http_request_duration_seconds" not in r.text


def test_no_id_principal_or_query_text_is_served(http, admin):
    http.get(f"/artifacts/{SECRET_ID}", params={"q": SECRET_QUERY})
    http.post(f"/artifacts/{SECRET_ID}/versions", json={"query": SECRET_QUERY})
    http.get(SECRET_PATH, params={"q": SECRET_QUERY})
    text = http.get("/system/metrics").text
    assert "/artifacts/{artifact_id}" in text
    assert f'route="{route_metrics.UNMATCHED}"' in text
    for secret in (SECRET_ID, SECRET_QUERY, SECRET_PATH, "never-seen-5346", "user-123"):
        assert secret not in text


def test_a_made_up_method_adds_no_series_of_its_own(http, admin):
    http.request("BREW", "/version")
    text = http.get("/system/metrics").text
    assert "BREW" not in text
    assert 'method="OTHER"' in text
