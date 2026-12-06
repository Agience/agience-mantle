"""The app's route table as a test reads it.

FastAPI 0.139 and later keep an included router as one entry in `app.routes`, an
`_IncludedRouter` whose `original_router` holds the routes with the paths that router declared and
whose `include_context.prefix` holds the prefix it was included under. A scan of `app.routes`
alone sees none of those routes, so a guard over it passes having checked nothing. Every test that
reads the mounted routes reads them here, at the paths they answer on.
"""
from __future__ import annotations

import copy

from fastapi.routing import APIRoute


def mounted(container):
    """Every route mounted on `container` (an app or a router), descending the routers it
    includes. A route reached under an include prefix is a copy whose `path` carries the prefix;
    one reached under none is the route itself."""

    def walk(c, prefix):
        for route in getattr(c, "routes", []):
            inner = getattr(route, "original_router", None)
            if inner is not None:
                ctx = getattr(route, "include_context", None)
                yield from walk(inner, prefix + (getattr(ctx, "prefix", "") or ""))
            elif prefix and hasattr(route, "path"):
                moved = copy.copy(route)
                moved.path = prefix + route.path
                yield moved
            else:
                yield route

    return list(walk(container, ""))


def api_routes(container):
    """The mounted routes that are APIRoutes."""
    return [r for r in mounted(container) if isinstance(r, APIRoute)]


def paths(container):
    """{(method, path)} of every mounted route that has methods."""
    return {(m, r.path) for r in mounted(container) for m in (getattr(r, "methods", None) or ())}


def unmount(app, path):
    """Removes the routes at `path` that a test added to `app` itself with `add_api_route`."""
    app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", None) != path]
