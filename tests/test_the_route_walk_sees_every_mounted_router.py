"""The shared route walk (tests/_routes.py) finds the routes the included routers mount, so the
guards built on it check the real table."""
from fastapi import APIRouter, FastAPI

from mantle.main import app

from ._routes import mounted, paths


def test_the_walk_finds_the_artifacts_and_grants_routes():
    seen = {getattr(r, "path", "") for r in mounted(app)}
    assert {"/artifacts", "/artifacts/{artifact_id}", "/grants"} <= seen


def test_the_walk_descends_a_router_included_in_a_router():
    inner, outer, top = APIRouter(), APIRouter(), FastAPI()

    @inner.put("/deep")
    def deep():
        return {}

    outer.include_router(inner, prefix="/b")
    top.include_router(outer, prefix="/a")
    assert ("PUT", "/a/b/deep") in paths(top), "at the path it answers on, prefixes and all"
    assert not [p for _, p in paths(top) if p == "/deep"]


def test_a_router_mounted_twice_is_seen_at_both_paths():
    r, top = APIRouter(), FastAPI()

    @r.get("/x")
    def x():
        return {}

    top.include_router(r, prefix="/one")
    top.include_router(r, prefix="/two")
    assert {("GET", "/one/x"), ("GET", "/two/x")} <= paths(top)
