"""A restarted node is warm for its recent principals once it reports ready.

The prod-sized account (`seeding`) gets fifty-one notes and a day of access history for its user.
The store is then opened again on a new connection, as a restarted node opens it: the resolver holds
its grants, cones and custody per connection, so the new one holds none of them, and the node's key
cache is emptied. The start-up warm-up (`services.warmup`) runs to ready, and the user's first search
is timed. It must be within the warm budget: what B-5311 measured a warm first search at, about a
second, never the cold read of every grant.

A machine's load only ever adds time, so the restart is timed in up to `TRIES` fresh processes and
held to the budget by its fastest. It runs only as `pytest tests/scale`, as the other scale tests do.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mantle.db import lattice_api as store
from mantle.db.audit import append_access_events
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.services import warmup

from . import seeding
from .test_a_prod_sized_account_reads_within_budget import _asked
from ..test_a_hyphenated_word_is_found_by_its_parts import _found, _note
from ..test_there_is_no_promotion_state import USER, real_node

#: The most a first search may take once a restarted node is ready, in seconds: B-5311's warm first
#: search, about one second on a prod-sized account.
WARM_FIRST_SEARCH_S = 1.0
#: The longest the warm-up may run here before ready, in seconds.
BOUND_S = 120.0
#: How many restarts may time the first search before one over budget fails.
TRIES = 3

_STEP = "MANTLE_RESTART_STEP"
_OUT = "MANTLE_RESTART_OUT"


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if not _asked(request.config):
        pytest.skip("a prod-sized account runs only as `pytest tests/scale`")
    step = request.node.name.removeprefix("test_")
    child = os.environ.get(_STEP)
    if step == "restart_and_search" and child != step:
        pytest.skip("a step run only in its own process")
    if step == "a_restarted_node_searches_warm_once_ready" and child:
        pytest.skip("run in the parent only")


def _child(step: str, out: Path) -> None:
    env = dict(os.environ, **{_STEP: step, _OUT: str(out)})
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "%s::test_%s" % (Path(__file__).resolve(), step)],
        env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


async def test_restart_and_search(tmp_path, monkeypatch):
    """Write the notes and the history, open the store again, warm to ready, and time the first
    search. Run in a process of its own."""
    shutil.copyfile(seeding.use(), tmp_path / "live.db")
    db = real_node(tmp_path, monkeypatch)
    homes = seeding.collections(db)
    notes = [await _note(db, h, "Note %d" % i,
                         "the zephyrquartz marker" if i == 0 else "weather words %d" % i)
             for i, h in enumerate([homes[0]] + homes[-50:])]
    now = datetime.now(timezone.utc).isoformat()
    append_access_events(db.conn, [{"principal_id": USER, "artifact_id": n, "action": "read",
                                    "result": "allowed", "ts": now} for n in notes])

    # The restart: a new connection on the same store, which the resolver holds nothing for.
    again = store.LatticeDatabase(str(tmp_path / "live.db"), origin="live-test")
    import mantle.services.dependencies as deps

    def _store_db():
        yield again
    monkeypatch.setattr(deps, "get_store_db", _store_db)
    oracle = wiring._build_oracle()
    monkeypatch.setattr(oracle, "_verifier", LightConeGrantVerifier(again))
    oracle.evict()

    assert warmup.recent_principals(again)[:1] == [USER]
    t0 = time.perf_counter()
    th = warmup.start(again, bound=BOUND_S, thread=threading.Thread)
    assert th is not None and not warmup.ready()
    th.join(BOUND_S + 5)
    warmed_in = time.perf_counter() - t0
    assert warmup.ready() and warmup.status()["warmed"] >= 1
    t0 = time.perf_counter()
    found = await _found(again, "zephyrquartz")
    took = time.perf_counter() - t0
    Path(os.environ[_OUT]).write_text(json.dumps(
        {"warm": warmed_in, "first search": took, "found_oldest": notes[0] in found}),
        encoding="utf-8")


def test_a_restarted_node_searches_warm_once_ready(tmp_path):
    if not seeding.kept().exists():
        from .test_a_prod_sized_account_reads_within_budget import _child as _seed
        _seed("seed_the_store")
    best = None
    for i in range(TRIES):
        out = tmp_path / ("restart%d.json" % i)
        _child("restart_and_search", out)
        got = json.loads(out.read_text(encoding="utf-8"))
        assert got["found_oldest"], "the first search missed the note in the oldest collection"
        if best is None or got["first search"] < best["first search"]:
            best = got
        if best["first search"] <= WARM_FIRST_SEARCH_S:
            break
    print("\nwarm-up to ready %.2f s; first search after ready %.2f s (budget %.2f s)"
          % (best["warm"], best["first search"], WARM_FIRST_SEARCH_S))
    assert best["first search"] <= WARM_FIRST_SEARCH_S, (
        "the first search after ready took %.2f s at best against %.2f s"
        % (best["first search"], WARM_FIRST_SEARCH_S))
