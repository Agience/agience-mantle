"""How long each route takes to answer, kept in this process and served as Prometheus text.

Every HTTP request is counted once, under its route template (`/artifacts/{artifact_id}`, never
the path it was called with), its method and its status class (`2xx`, `4xx`, `5xx`), in fixed
buckets around the latency budgets, from 50 ms to 30 s. Nothing else about the request is kept:
no id, no principal, no query text. A path no route matches is counted as `unmatched`, so a
probe of made-up paths adds one series, not one per path.

`GET /system/metrics` serves `render()` to a platform admin. The counts live in this process and
start at zero when it starts.
"""
from __future__ import annotations

import threading
from typing import Dict, List, Tuple

#: Bucket upper bounds in seconds, around the budgets a read is held to.
BUCKETS: Tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

NAME = "mantle_http_request_duration_seconds"

#: The methods counted by name; any other is `OTHER`, so a caller cannot add series at will.
METHODS = frozenset(("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"))

UNMATCHED = "unmatched"

_Key = Tuple[str, str, str]


class _Series:
    __slots__ = ("counts", "total", "count")

    def __init__(self) -> None:
        self.counts: List[int] = [0] * len(BUCKETS)
        self.total = 0.0
        self.count = 0


_lock = threading.Lock()
_series: Dict[_Key, _Series] = {}


def status_class(status: int) -> str:
    return "%dxx" % (int(status) // 100) if 100 <= int(status) < 600 else "5xx"


def route_template(scope) -> str:
    """The template of the route that answered, or `unmatched`."""
    route = scope.get("route") if scope else None
    path = getattr(route, "path", None) or getattr(route, "path_format", None)
    return str(path) if path else UNMATCHED


def observe(method: str, route: str, status: int, seconds: float) -> None:
    """Count one answer."""
    method = method.upper() if method and method.upper() in METHODS else "OTHER"
    key = (method, route or UNMATCHED, status_class(status))
    seconds = max(0.0, float(seconds))
    with _lock:
        s = _series.get(key)
        if s is None:
            s = _series[key] = _Series()
        for i, bound in enumerate(BUCKETS):
            if seconds <= bound:
                s.counts[i] += 1
                break
        s.total += seconds
        s.count += 1


def reset() -> None:
    with _lock:
        _series.clear()


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _le(bound: float) -> str:
    return repr(float(bound))


def render() -> str:
    """Every series, in the Prometheus text format (0.0.4): cumulative buckets, sum and count."""
    with _lock:
        rows = [(k, list(s.counts), s.total, s.count) for k, s in sorted(_series.items())]
    out = [f"# HELP {NAME} Time from a request's arrival to its answer, by route template.",
           f"# TYPE {NAME} histogram"]
    for (method, route, status), counts, total, count in rows:
        labels = 'method="%s",route="%s",status="%s"' % (_label(method), _label(route), status)
        running = 0
        for bound, n in zip(BUCKETS, counts):
            running += n
            out.append('%s_bucket{%s,le="%s"} %d' % (NAME, labels, _le(bound), running))
        out.append('%s_bucket{%s,le="+Inf"} %d' % (NAME, labels, count))
        out.append("%s_sum{%s} %r" % (NAME, labels, total))
        out.append("%s_count{%s} %d" % (NAME, labels, count))
    return "\n".join(out) + "\n"
