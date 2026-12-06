"""Eight principals' first searches at once, on the prod-sized account, stay within budget.

A node serves many people at once. In a process that has only opened the kept store (`seeding`:
5,000 collections, 60,000 grants), as a node that has just started does, eight principals send
their first search together, then their visible list together. One is the account's owner, who
holds all 60,000 grants; the other seven each hold read on their own slice of the collections,
with a note there that only their search should find. Each has signed in before. Each request is timed, and the times are
printed whether the step passes or not, so the CI run that carries it is the report.

It runs only when its folder or its file is named on the command line (`pytest tests/scale`), as
the budget test does; a run of the whole tree skips it.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import shutil
import time
import uuid
from pathlib import Path

import pytest
from fastapi import Response
from fastapi.params import Depends as _Depends
from fastapi.params import Param as _Param

from mantle.attenuation import ACTIONS
from mantle.db import lattice_api as la
from mantle.entities.grant import Grant
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.services.acting_principal import acting_as
from mantle.services.dependencies import AuthContext

from . import seeding
from .test_a_prod_sized_account_reads_within_budget import _asked, _child, _req
from ..test_a_hyphenated_word_is_found_by_its_parts import _note
from ..test_there_is_no_promotion_state import USER, real_node

#: Principals asking at once: the owner and seven readers.
PRINCIPALS = 8
#: Collections each reader holds read on.
SLICE = 600
#: The most any one first search may take, and the 95th percentile of the visible lists, in seconds.
FIRST_SEARCH_S = 10.0
VISIBLE_P95_S = 2.0

_STEP = "MANTLE_SCALE_STEP"
_OUT = "MANTLE_SCALE_OUT"


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if not _asked(request.config):
        pytest.skip("a prod-sized account runs only as `pytest tests/scale`")
    step = request.node.name.removeprefix("test_")
    child = os.environ.get(_STEP)
    if step == "ask_at_once" and child != step:
        pytest.skip("a step run only in its own process")
    if step == "eight_first_searches_at_once_stay_within_budget" and child:
        pytest.skip("run in the parent only")


def _auth(who: str) -> AuthContext:
    return AuthContext(principal_id=who, principal_type="user", user_id=who)


async def _as(who: str, fn, db, **given):
    """A route handler called as FastAPI would, as *who*, each query parameter at its default."""
    args = {}
    for name, p in inspect.signature(fn).parameters.items():
        if name in given:
            args[name] = given[name]
        elif name == "auth":
            args[name] = _auth(who)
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
    with acting_as(who, principal_type="user"):
        return await fn(**args)


async def _timed(coro):
    t0 = time.perf_counter()
    out = await coro
    return time.perf_counter() - t0, out


def _roots(result) -> set:
    hits = result["hits"] if isinstance(result, dict) else result.hits
    return {(h["root_id"] if isinstance(h, dict) else h.root_id) for h in hits}


async def test_ask_at_once(tmp_path, monkeypatch):
    """Open the kept store, give the seven readers their slices, then time the eight first searches
    and the eight visible lists, each set sent together. Run in a process of its own."""
    shutil.copyfile(seeding.use(), tmp_path / "live.db")
    db = real_node(tmp_path, monkeypatch)
    homes = seeding.collections(db)
    readers = ["u-reader-%d-%s" % (i, uuid.uuid4().hex[:6]) for i in range(PRINCIPALS - 1)]
    markers, notes = {}, {}
    for i, who in enumerate([USER] + readers):
        mine = homes[i * SLICE:(i + 1) * SLICE]
        markers[who] = "glimmerquartz%d" % i
        notes[who] = await _note(db, mine[0], "Note %d" % i, "the %s marker" % markers[who])
        if who != USER:
            db.artifacts.put_many([la._to_grant_doc(Grant(
                id=str(uuid.uuid4()), resource_id=home, grantee_type="user", grantee_id=who,
                granted_by=USER, state=Grant.STATE_ACTIVE,
                **{f"can_{a}": a == "read" for a in ACTIONS})) for home in mine])
    # Each is a person who has signed in before, as everyone a node serves after a restart is:
    # their memory collection is made, so their first list reads it rather than writing it.
    from mantle.services.seed_provisioning.user_provisioning import ensure_ember_memory_for
    for who in [USER] + readers:
        with acting_as(who, principal_type="user"):
            ensure_ember_memory_for(db, _auth(who), set())
    oracle = wiring._build_oracle()
    monkeypatch.setattr(oracle, "_verifier", LightConeGrantVerifier(db))
    oracle.evict()

    everyone = [USER] + readers
    stages: list = []
    handler = _Lines(stages)
    logging.getLogger("mantle").addHandler(handler)
    searches = await asyncio.gather(*[
        _timed(_as(who, artifacts.recall_artifacts, db,
                   body=artifacts.ArtifactRecallRequest(query_text=markers[who])))
        for who in everyone])
    visible = await asyncio.gather(*[
        _timed(_as(who, artifacts.list_visible, db, limit=50)) for who in everyone])
    logging.getLogger("mantle").removeHandler(handler)
    Path(os.environ[_OUT]).write_text(json.dumps({
        "search": [s for s, _ in searches],
        "found_own": [notes[who] in _roots(out) for who, (_, out) in zip(everyone, searches)],
        "found_other": [bool(_roots(out) & (set(notes.values()) - {notes[who]}))
                        for who, (_, out) in zip(everyone, searches)],
        "visible": [s for s, _ in visible],
        "stages": stages,
    }), encoding="utf-8")


class _Lines(logging.Handler):
    """The stage lines the read path logs (a search's laps, a list's cone, typed and hydrated
    times), kept in order: what each request spent, for the report."""

    def __init__(self, into: list):
        super().__init__(logging.INFO)
        self._into = into

    def emit(self, record):
        line = record.getMessage()
        if "scope:" in line or "narrowing:" in line or line.startswith("visible "):
            self._into.append(line[:300])


def _p95(values) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def test_eight_first_searches_at_once_stay_within_budget(tmp_path):
    if not seeding.kept().exists():
        _child("seed_the_store")                 # the budget test's step, in its own file
    out = tmp_path / "at_once.json"
    _child_here("ask_at_once", out)
    got = json.loads(out.read_text(encoding="utf-8"))
    print("\n%d principals at once on %d collections, %d grants (s):"
          % (PRINCIPALS, seeding.COLLECTIONS, seeding.GRANTS))
    print("  first search  " + " ".join("%6.2f" % s for s in got["search"]))
    print("  visible       " + " ".join("%6.2f" % s for s in got["visible"]))
    print("  stages, in the order logged:\n    " + "\n    ".join(got["stages"]))
    assert all(got["found_own"]), "a first search missed its own principal's note"
    assert not any(got["found_other"]), "a first search found a note its principal cannot read"
    slow = max(got["search"])
    assert slow < FIRST_SEARCH_S, "the slowest first search took %.2f s" % slow
    p95 = _p95(got["visible"])
    assert p95 < VISIBLE_P95_S, "the visible lists' 95th percentile took %.2f s" % p95


def _child_here(step: str, out: Path) -> None:
    """`_child`, for a step of this file."""
    import subprocess
    import sys
    env = dict(os.environ, **{_STEP: step, _OUT: str(out)})
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "%s::test_%s" % (Path(__file__).resolve(), step)],
        env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
