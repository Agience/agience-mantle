"""No signed-in read costs more because the reader holds more grants.

A person who creates artifacts holds a grant on each one, so a long-lived account holds tens of
thousands. Every read path that turned "what may this reader reach" into a parse of each grant it
holds got slower with each artifact made, until signed-in reads took seconds and a first search
minutes. The same reads, over the same collections, are measured for a reader holding a few
hundred grants and for one holding twenty times as many, by the work the store does for them
(SQLite's virtual-machine steps, which count rows scanned, not only statements). Each must stay
flat.
"""
from __future__ import annotations

import inspect
import uuid

import pytest
from fastapi import Response
from fastapi.params import Depends as _Depends
from fastapi.params import Param as _Param
from starlette.requests import Request

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.db import seq
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _auth, _found, _note
from .test_there_is_no_promotion_state import USER, real_node

COLLECTIONS = 12
FEW, MANY = 200, 4000
#: How much more work the reader holding MANY grants may cost than the one holding FEW, for
#: noise: a read that scanned its grants would cost about MANY / FEW = 20 times as much.
SLACK = 1.5


def _req():
    return Request({"type": "http", "method": "GET", "headers": [], "path": "/",
                    "query_string": b""})


async def _call(fn, db, **given):
    """A route handler called as FastAPI would, with each query parameter at its default."""
    args = {}
    for name, p in inspect.signature(fn).parameters.items():
        if name in given:
            args[name] = given[name]
        elif name == "auth":
            args[name] = _auth()
        elif name == "store_db":
            args[name] = db
        elif name == "request":
            args[name] = _req()
        elif name == "response":
            args[name] = Response()
        elif isinstance(p.default, _Param):
            args[name] = p.default.default
        elif isinstance(p.default, _Depends):
            args[name] = None
        elif p.default is not inspect.Parameter.empty:
            args[name] = p.default
    with acting_as(USER, principal_type="user"):
        return await fn(**args)


async def _world(tmp_path, monkeypatch, grants):
    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        homes = [ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE,
                                     name="Collection %d" % i).id for i in range(COLLECTIONS)]
    db.artifacts.put_many([la._to_grant_doc(Grant(
        id=str(uuid.uuid4()), resource_id="made-" + uuid.uuid4().hex, grantee_type="user",
        grantee_id=USER, granted_by=USER, state=Grant.STATE_ACTIVE,
        **{f"can_{a}": True for a in ACTIONS})) for _ in range(grants)])
    notes = [await _note(db, h, "Note %d" % i, "weather words %d" % i)
             for i, h in enumerate([homes[0], homes[-1]])]
    return db, homes, notes


def _steps(monkeypatch):
    """A counter of the store's virtual-machine steps, in thousands, on every connection."""
    n = {"k": 0}
    seen = set()
    real = seq.LatticeConn.conn

    def conn(self):
        c = real(self)
        if id(c) not in seen:
            seen.add(id(c))

            def tick():
                n["k"] += 1
                return 0
            c.set_progress_handler(tick, 1000)
        return c

    monkeypatch.setattr(seq.LatticeConn, "conn", conn)
    return n


READS = {
    "first search": lambda db, homes, notes: _found(db, "weather"),
    "search": lambda db, homes, notes: _found(db, "weather"),
    "visible": lambda db, homes, notes: _call(artifacts.list_visible, db, limit=50),
    "visible of a type": lambda db, homes, notes: _call(
        artifacts.list_visible, db, limit=50, content_type=[WORKSPACE_CONTENT_TYPE]),
    "children": lambda db, homes, notes: _call(artifacts.list_children, db,
                                               artifact_id=homes[0]),
    "get a collection": lambda db, homes, notes: _call(artifacts.read_artifact, db,
                                                       artifact_id=homes[0]),
    "get an artifact": lambda db, homes, notes: _call(artifacts.read_artifact, db,
                                                      artifact_id=notes[0]),
    "batch fetch": lambda db, homes, notes: _call(
        artifacts.batch_fetch_artifacts, db,
        body=artifacts.BatchFetchRequest(artifact_ids=notes)),
}


#: The reads that still read one narrow row per grant the reader holds: the light cone a search
#: or the visible list starts from is built from them. They stay flat only once a reader's reach
#: is kept as one row per collection rather than recomputed from the grants.
LINEAR = ("first search", "search", "visible")

_SEEN = {}


async def _measure(tmp_path, monkeypatch, grants):
    if grants in _SEEN:
        return _SEEN[grants]
    tmp_path.mkdir(parents=True, exist_ok=True)
    world = await _world(tmp_path, monkeypatch, grants)
    n = _steps(monkeypatch)
    out = {}
    for name, read in READS.items():
        n["k"] = 0
        await read(*world)
        out[name] = n["k"]
    monkeypatch.undo()
    _SEEN[grants] = out
    return out


async def _grew(tmp_path, monkeypatch, reads):
    few = await _measure(tmp_path / "few", monkeypatch, FEW)
    many = await _measure(tmp_path / "many", monkeypatch, MANY)
    return ["%s: %d thousand steps holding %d grants, %d holding %d"
            % (read, few[read], FEW, many[read], MANY)
            for read in reads if many[read] > max(few[read] * SLACK, few[read] + 20)]


async def test_no_read_costs_more_for_a_reader_holding_more_grants(tmp_path, monkeypatch):
    grew = await _grew(tmp_path, monkeypatch, [r for r in READS if r not in LINEAR])
    assert not grew, grew


@pytest.mark.xfail(strict=True, reason="a search and the visible list read a row per grant")
async def test_a_search_and_the_visible_list_cost_the_same_for_any_number_of_grants(
        tmp_path, monkeypatch):
    grew = await _grew(tmp_path, monkeypatch, LINEAR)
    assert not grew, grew
