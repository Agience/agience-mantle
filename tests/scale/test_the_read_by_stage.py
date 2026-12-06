"""The read on a prod-sized account, timed end to end by stage, idle and under load.

The account is the scale suite's (`seeding`: 5,000 collections, 60,000 grants, with fifty-one notes
written into it). Each read the app makes on opening is timed three ways in one fresh process:

- cold: once each, first, as a node that has just started serves it (the first search included);
- idle: `WARM` more times each, the median kept;
- under load: once each untimed, then `WARM` more times each while `LOAD` concurrent loops run the
  same eight reads, the median kept.

Idle and cold, each read's time is split into the stages the read path logs: resolve (the cone, or
the grants and custody a search reads), sort (narrowing to the asked types or tokens), hydrate (the
documents read for the page) and read (the rest: the handler, ranking and the answer). Under load
the loops log into the same window, so a read's total is kept, and each stage is the median of what
every logged read spent in it while the load ran. The tables are printed even when the step
passes, so the CI run that carries it is the report.

It runs only when its folder or its file is named on the command line (`pytest tests/scale`), as
the budget test does; a run of the whole tree skips it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import statistics
import time
from pathlib import Path

import pytest

from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.routers import artifacts_router as artifacts
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier

from . import seeding
from .test_a_prod_sized_account_reads_within_budget import _asked, _call, _child
from ..test_a_hyphenated_word_is_found_by_its_parts import _found, _note
from ..test_there_is_no_promotion_state import real_node

#: Timed reads of each kind after the cold one, idle and again under load; the median is kept.
WARM = 3
#: Concurrent loops of the eight reads that make the load.
LOAD = 4
#: The most a first search may take while the load runs, in seconds. Idle it takes about one: the
#: principal's grants are held at the reach generation, so concurrent searches do not each read
#: every grant row, which made them wait on one another for many times their own work.
LOADED_FIRST_SEARCH_S = 5.0
#: Set to a file path to keep the timings as JSON as well.
OUT = "MANTLE_STAGES_OUT"

#: A search's laps ("grants=0.12s") and a list's stage times ("cone 12 ... in 34 ms").
_LAP = re.compile(r"\b([a-z]+)=(\d+(?:\.\d+)?)s\b")
_MS = re.compile(r"\b(cone|typed|hydrated)\b[^,]*? in (\d+(?:\.\d+)?) ms")
#: The stage each logged lap counts toward; a lap not named here counts toward read.
_STAGE = {"cone": "resolve", "grants": "resolve", "custody": "resolve", "authorize": "resolve",
          "typed": "sort", "narrowing": "sort", "hydrated": "hydrate", "docs": "hydrate"}
STAGES = ("resolve", "sort", "hydrate", "read")


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if not _asked(request.config):
        pytest.skip("a prod-sized account runs only as `pytest tests/scale`")


class _Laps(logging.Handler):
    """The stage laps Mantle's read path logs, as {lap: seconds} per line."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.got: list = []

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # a record that cannot format is not a lap
            return
        laps = {k: float(v) for k, v in _LAP.findall(msg)}
        laps.update({k: float(v) / 1000 for k, v in _MS.findall(msg)})
        if laps:
            self.got.append(laps)


def _split(laps: list, wall: float) -> dict:
    """One read's wall time split into STAGES: each logged lap to its stage, the rest to read."""
    out = dict.fromkeys(STAGES, 0.0)
    for one in laps:
        for k, v in one.items():
            if k in _STAGE:
                out[_STAGE[k]] += v
    out["read"] = max(wall - out["resolve"] - out["sort"] - out["hydrate"], 0.0)
    out["total"] = wall
    return out


def _median(rows: list) -> dict:
    return {k: statistics.median(r[k] for r in rows) for k in rows[0]}


def _table(title: str, rows: dict) -> list:
    lines = ["%s" % title, "  %-20s %8s %8s %8s %8s %8s" % (("read",) + STAGES + ("total",))]
    for name, r in rows.items():
        lines.append("  %-20s %8.3f %8.3f %8.3f %8.3f %8.3f"
                     % ((name,) + tuple(r[s] for s in STAGES) + (r["total"],)))
    return lines


async def test_time_the_read_by_stage(tmp_path, monkeypatch, capsys):
    if not seeding.kept().exists():
        _child("seed_the_store")
    shutil.copyfile(seeding.use(), tmp_path / "live.db")
    db = real_node(tmp_path, monkeypatch)
    homes = seeding.collections(db)
    assert len(homes) == seeding.COLLECTIONS
    notes = [await _note(db, h, "Note %d" % i,
                         "the zephyrquartz marker" if i == 0 else "weather words %d" % i)
             for i, h in enumerate([homes[0]] + homes[-50:])]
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
    laps = _Laps()
    log = logging.getLogger("mantle")
    was = log.level
    log.addHandler(laps)
    log.setLevel(logging.INFO)

    async def timed(name):
        laps.got.clear()
        t0 = time.perf_counter()
        out = await reads[name]()
        return _split(list(laps.got), time.perf_counter() - t0), out

    try:
        cold, idle, loaded = {}, {}, {}
        found: set = set()
        for name in reads:
            cold[name], out = await timed(name)
            if name == "first search":
                found = out
        for name in reads:
            idle[name] = _median([(await timed(name))[0] for _ in range(WARM)])

        stop = asyncio.Event()

        async def load(start):
            names = list(reads)
            i = start
            while not stop.is_set():
                await reads[names[i % len(names)]]()
                i += 1
        loops = [asyncio.create_task(load(i)) for i in range(LOAD)]
        await asyncio.sleep(0)
        for name in reads:          # a warm-up read of each kind under the load, not timed
            await reads[name]()
        laps.got.clear()
        try:
            for name in reads:
                walls = []
                for _ in range(WARM):
                    t0 = time.perf_counter()
                    await reads[name]()
                    walls.append(time.perf_counter() - t0)
                loaded[name] = statistics.median(walls)
        finally:
            stop.set()
            await asyncio.gather(*loops, return_exceptions=True)
        served = [_split([one], 0.0) for one in laps.got]
        per_stage = {s: statistics.median([r[s] for r in served if r[s] > 0] or [0.0])
                     for s in ("resolve", "sort", "hydrate")}
    finally:
        log.removeHandler(laps)
        log.setLevel(was)

    report = {"collections": seeding.COLLECTIONS, "grants": seeding.GRANTS, "warm": WARM, "load": LOAD,
              "cold": cold, "idle": idle, "load_total": loaded, "load_stage_per_read": per_stage,
              "load_reads_logged": len(served), "found_oldest": notes[0] in found}
    if os.environ.get(OUT):
        Path(os.environ[OUT]).write_text(json.dumps(report, indent=1), encoding="utf-8")
    with capsys.disabled():
        print("\n".join(
            ["", "The read by stage, seconds: %d collections, %d grants; median of %d, load %d loops"
             % (seeding.COLLECTIONS, seeding.GRANTS, WARM, LOAD)]
            + _table("cold (once, first)", cold) + _table("idle", idle)
            + ["under load: total per read", ]
            + ["  %-20s %8.3f" % (n, v) for n, v in loaded.items()]
            + ["under load: each stage, median per logged read (%d reads logged): %s"
               % (len(served), ", ".join("%s %.3f" % kv for kv in per_stage.items()))]))
    assert report["found_oldest"], "the first search missed the note in the oldest collection"
    assert loaded["first search"] < LOADED_FIRST_SEARCH_S, (
        "a first search under %d loops took %.1f s (idle %.2f s): concurrent searches are waiting "
        "on one another" % (LOAD, loaded["first search"], idle["first search"]["total"]))
