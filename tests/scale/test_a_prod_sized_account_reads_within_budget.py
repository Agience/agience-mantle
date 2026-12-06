"""A prod-sized account reads within a budget per endpoint.

The account (`seeding`) holds 5,000 collections and 60,000 grants. Fifty-one notes are written
into it: one in the oldest collection, fifty in the newest. Every signed-in read the app makes on
opening is then timed once, cold, in a process that has only opened the store, as a node that has
just started has. The first search must find the note in the oldest collection.

A machine's load only ever adds time, so the reads are timed in up to `TRIES` such processes and
each read is held to its budget by its fastest time: a read fails only when it is over budget in
every try.

It runs only when its folder or its file is named on the command line (`pytest tests/scale`), which
the CI node's own suite for it does; a run of the whole tree skips it.
"""
from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import Response
from fastapi.params import Depends as _Depends
from fastapi.params import Param as _Param
from starlette.requests import Request

from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.services.acting_principal import acting_as

from . import seeding
from ..test_a_hyphenated_word_is_found_by_its_parts import _auth, _found, _note
from ..test_there_is_no_promotion_state import USER, real_node

#: Seconds each read may take, cold, on the CI node: under 2 s each, the first search included.
BUDGET = {
    "first search": 2.0,
    "search of two terms": 2.0,
    "visible": 2.0,
    "visible of a type": 0.5,
    "children": 0.25,
    "get a collection": 0.25,
    "get a note": 0.25,
    "batch fetch": 0.25,
}

#: How many fresh processes may time the reads before a read over budget fails.
TRIES = 3

#: Set in a child process: which of the two child steps it runs, and where the timings go.
_STEP = "MANTLE_SCALE_STEP"
_OUT = "MANTLE_SCALE_OUT"


def _asked(config) -> bool:
    """Was this folder, or a file in it, named on the command line (from wherever it was run)?"""
    here = Path(__file__).resolve().parent
    run_from = Path(config.invocation_params.dir)
    for a in config.invocation_params.args:
        named = (run_from / str(a).split("::")[0]).resolve()
        if named == here or here in named.parents:
            return True
    return False


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if not _asked(request.config):
        pytest.skip("a prod-sized account runs only as `pytest tests/scale`")
    step = request.node.name.removeprefix("test_")
    child = os.environ.get(_STEP)
    if step in ("seed_the_store", "time_the_reads") and child != step:
        pytest.skip("a step run only in its own process")
    if step == "a_prod_sized_account_reads_within_budget" and child:
        pytest.skip("run in the parent only")


def _child(step: str, out: Path | None = None) -> None:
    env = dict(os.environ, **{_STEP: step}, **({_OUT: str(out)} if out else {}))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "%s::test_%s" % (Path(__file__).resolve(), step)],
        env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


async def test_seed_the_store(tmp_path, monkeypatch):
    """Seed the account and keep it. Run by the budget test, in a process of its own."""
    db = real_node(tmp_path, monkeypatch)
    seeding.seed(db)
    seeding.keep(db, tmp_path / "live.db")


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


async def test_time_the_reads(tmp_path, monkeypatch):
    """Open the kept store, write the notes, and time each read once. Run in a process of its own."""
    shutil.copyfile(seeding.use(), tmp_path / "live.db")
    db = real_node(tmp_path, monkeypatch)
    homes = seeding.collections(db)
    assert len(homes) == seeding.COLLECTIONS
    notes = [await _note(db, h, "Note %d" % i,
                         "the zephyrquartz marker" if i == 0 else "weather words %d" % i)
             for i, h in enumerate([homes[0]] + homes[-50:])]
    # The node's own key checks: the test node replaces them with one that grants every key.
    oracle = wiring._build_oracle()
    monkeypatch.setattr(oracle, "_verifier", LightConeGrantVerifier(db))
    oracle.evict()
    reads = {
        "first search": lambda: _found(db, "zephyrquartz"),
        "search of two terms": lambda: _found(db, "zephyrquartz weather"),
        "visible": lambda: _call(artifacts.list_visible, db, limit=50),
        "visible of a type": lambda: _call(artifacts.list_visible, db, limit=50,
                                           content_type=[WORKSPACE_CONTENT_TYPE]),
        "children": lambda: _call(artifacts.list_children, db, artifact_id=homes[0]),
        "get a collection": lambda: _call(artifacts.read_artifact, db, artifact_id=homes[0]),
        "get a note": lambda: _call(artifacts.read_artifact, db, artifact_id=notes[0]),
        "batch fetch": lambda: _call(artifacts.batch_fetch_artifacts, db,
                                     body=artifacts.BatchFetchRequest(artifact_ids=notes[:20])),
    }
    took, found = {}, set()
    for name, read in reads.items():
        t0 = time.perf_counter()
        out = await read()
        took[name] = time.perf_counter() - t0
        if name == "first search":
            found = out
    Path(os.environ[_OUT]).write_text(json.dumps(
        {"took": took, "found_oldest": notes[0] in found}), encoding="utf-8")


def test_a_prod_sized_account_reads_within_budget(tmp_path):
    if not seeding.kept().exists():
        _child("seed_the_store")
    best: dict = {}
    for i in range(TRIES):
        out = tmp_path / ("try%d.json" % i)
        _child("time_the_reads", out)
        got = json.loads(out.read_text(encoding="utf-8"))
        assert got["found_oldest"], "the first search missed the note in the oldest collection"
        for name, seconds in got["took"].items():
            best[name] = min(seconds, best.get(name, seconds))
        if all(best[n] <= BUDGET[n] for n in BUDGET):
            break
    print("\n" + "\n".join("%-22s %6.2f s  (budget %.2f s)" % (n, best[n], BUDGET[n])
                           for n in BUDGET))
    over = ["%s took %.2f s at best against %.2f s" % (n, best[n], BUDGET[n])
            for n in BUDGET if best[n] > BUDGET[n]]
    assert not over, over
