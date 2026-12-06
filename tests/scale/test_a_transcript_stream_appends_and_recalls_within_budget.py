"""An hour of transcript appends within budget, and every word of it is recalled within budget.

A live transcript appends a segment every few seconds for an hour or more, and every word it holds
must be found (`MANTLE_LEXICAL_BODY=full`, as a transcript shard sets it). An append writes the
segment as its own member and never rewrites the stream, so its cost stays flat as the stream grows.

The run streams `SEGMENTS` segments of about `WORDS` words (an hour at 5 s) into one stream, timing
each append, then recalls single words from its start, middle and end, timing each recall. Budgets:
an append's p95 under `APPEND_P95_S` and flat across the hour (the last tenth's p95 within
`FLAT_RATIO` of the first tenth's, or `FLAT_SLACK_S` above it), each word's recall under `RECALL_S`,
judged by the median of `RECALL_TRIES` timed recalls of it, so one slow sample on a loaded node does
not decide the run and a slower recall still fails it. The node's first ranked search loads its
ranking libraries, seconds however small the store, so it is made first, of a note beside the
stream, and timed apart. The timings are printed even when the step passes, so the CI run that
carries it is the report.

The budget check is shown to block: the same run with an append that also rewrites the stream with
everything appended so far, so the whole artifact is indexed again at each append, fails it.

It runs only when its folder or its file is named on the command line (`pytest tests/scale`), as
the budget test does; a run of the whole tree skips it.
"""
from __future__ import annotations

import json
import statistics
import time

import pytest
from fastapi import Response
from starlette.requests import Request

from mantle.routers import artifacts_router as artifacts
from mantle.search.ingest.pipeline_unified import LEXICAL_BODY_ENV
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_prod_sized_account_reads_within_budget import _asked
from ..test_a_hyphenated_word_is_found_by_its_parts import _auth
from ..test_there_is_no_promotion_state import USER, real_node

#: One hour of segments, one every 5 s.
SEGMENTS = 720
#: About the words a 5 s segment of speech holds.
WORDS = 30
#: The most an append's p95 may take, in seconds.
APPEND_P95_S = 0.200
#: Flat: the last tenth's p95 is at most this many times the first tenth's ...
FLAT_RATIO = 2.0
#: ... or at most this much above it, in seconds (whichever is larger), so a few ms of noise on a
#: fast first tenth does not read as growth.
FLAT_SLACK_S = 0.020
#: The most one word's recall may take, in seconds: the median of `RECALL_TRIES` recalls of it.
RECALL_S = 0.500
RECALL_TRIES = 3

WORKSPACE_CT = "application/vnd.agience.workspace+json"
#: A word only a note beside the stream holds: the node's first ranked search is of it.
WARM_WORD = "quellbrookix"
_COMMON = ("the we then so and a to of it is that for on with this as be at we'll i think "
           "okay right next yes about our team call plan week note").split()
_SYL = ("ka", "lo", "ver", "tun", "mi", "sor", "pel", "dra", "qui", "zen", "fo", "rab", "ul", "ni")


@pytest.fixture(autouse=True)
def _only_when_asked(request):
    if not _asked(request.config):
        pytest.skip("a transcript-sized stream runs only as `pytest tests/scale`")


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv(LEXICAL_BODY_ENV, "full")
    return real_node(tmp_path, monkeypatch)


def marker(i: int) -> str:
    """A word only segment i holds: three syllables from i's digits, and a tail."""
    n = len(_SYL)
    return _SYL[i % n] + _SYL[(i // n) % n] + _SYL[(i // (n * n)) % n] + "ox"


def segment_text(i: int) -> str:
    words = [_COMMON[(i * 7 + k) % len(_COMMON)] for k in range(WORDS - 1)]
    words.insert((i * 13) % WORDS, marker(i))
    return " ".join(words)


def _req():
    return Request({"type": "http", "method": "POST", "headers": [], "path": "/", "query_string": b""})


async def _stream(db) -> str:
    """A stream in a workspace that also holds one note, the warm-up's word (`WARM_WORD`)."""
    with acting_as(USER, principal_type="user"):
        home = ws.create_container(db, USER, content_type=WORKSPACE_CT, name="Calls").id
        await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=home, content="Agenda: " + WARM_WORD,
                                                 context=json.dumps({"title": "Agenda"})))
        made = await artifacts.create_artifact(
            request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.CreateArtifactRequest(container_id=home, content_type="text/plain",
                                                 context=json.dumps({"title": "Pilot call"})))
    return made["id"]


async def _append(db, stream: str, i: int):
    with acting_as(USER, principal_type="user"):
        return await artifacts.append_segment(
            artifact_id=stream, request=_req(), response=Response(), auth=_auth(), store_db=db,
            body=artifacts.AppendSegmentRequest(text=segment_text(i), start=5.0 * i, end=5.0 * i + 5))


async def _recall(db, word: str):
    with acting_as(USER, principal_type="user"):
        result = await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text=word), auth=_auth(), store_db=db)
    hits = result["hits"] if isinstance(result, dict) else result.hits
    return [h if isinstance(h, dict) else h.model_dump() for h in hits]


def p95(xs) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def judge(appends) -> list:
    """What the append times break: the p95 budget, or flatness across the hour."""
    out = []
    tenth = max(1, len(appends) // 10)
    first, last, whole = p95(appends[:tenth]), p95(appends[-tenth:]), p95(appends)
    if whole > APPEND_P95_S:
        out.append("append p95 %.0f ms is over %.0f ms" % (whole * 1000, APPEND_P95_S * 1000))
    if last > max(first * FLAT_RATIO, first + FLAT_SLACK_S):
        out.append("appends grow: the last tenth's p95 is %.0f ms, the first tenth's %.0f ms"
                   % (last * 1000, first * 1000))
    return out


async def _hour(db, stream: str, append=_append) -> list:
    took = []
    for i in range(SEGMENTS):
        t0 = time.perf_counter()
        await append(db, stream, i)
        took.append(time.perf_counter() - t0)
    return took


def _report(name: str, appends: list, recalls: dict):
    tenth = max(1, len(appends) // 10)
    print("\n%s: %d appends: p50 %.1f ms, p95 %.1f ms, max %.1f ms; first tenth p95 %.1f ms, "
          "last tenth p95 %.1f ms" % (name, len(appends), statistics.median(appends) * 1000,
                                      p95(appends) * 1000, max(appends) * 1000,
                                      p95(appends[:tenth]) * 1000, p95(appends[-tenth:]) * 1000))
    for where, (word, s, found) in recalls.items():
        print("  recall %-6s %-14s %.1f ms, %s" % (where, word, s * 1000, "found" if found else "NOT FOUND"))


async def test_an_hour_of_appends_and_its_recalls_stay_within_budget(db):
    stream = await _stream(db)
    appends = await _hour(db, stream)
    # A node's first search that finds anything loads its ranking libraries, seconds however
    # small the store: it is timed apart, of a note beside the stream, and the recalls below are
    # of a running node.
    t0 = time.perf_counter()
    assert await _recall(db, WARM_WORD), "the warm-up note is not recalled"
    first = time.perf_counter() - t0
    recalls = {}
    for where, i in (("start", 0), ("middle", SEGMENTS // 2), ("end", SEGMENTS - 1)):
        word = marker(i)
        took, found = [], False
        for _ in range(RECALL_TRIES):
            t0 = time.perf_counter()
            hits = await _recall(db, word)
            took.append(time.perf_counter() - t0)
            found = found or any(h.get("collection_id") == stream for h in hits)
        recalls[where] = (word, statistics.median(took), found)
    _report("segments", appends, recalls)
    print("  the node's first ranked search, of the note beside the stream: %.1f ms" % (first * 1000))

    assert judge(appends) == []
    for where, (word, s, found) in recalls.items():
        assert found, "%s's word %s is not recalled to the stream" % (where, word)
        assert s < RECALL_S, "recall of the %s's word took %.0f ms" % (where, s * 1000)


async def test_an_append_that_indexes_the_whole_stream_again_fails_the_budget(db):
    """The guard is seen to block: each append also rewrites the stream with all its text so far."""
    stream = await _stream(db)
    so_far = []

    async def _rewriting(db, stream, i):
        made = await _append(db, stream, i)
        so_far.append(segment_text(i))
        with acting_as(USER, principal_type="user"):
            await artifacts.update_artifact(
                artifact_id=stream, auth=_auth(), store_db=db,
                body=artifacts.UpdateArtifactRequest(content="\n".join(so_far)))
        return made

    appends = await _hour(db, stream, append=_rewriting)
    _report("rewriting", appends, {})
    assert judge(appends), "an append that indexes the whole stream again passes the budget"
