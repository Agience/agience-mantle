"""One artifact's index is written by one job at a time, and the newest enqueued is written last.

Two edits in quick succession enqueue two jobs, each holding the version it was enqueued for. Run
side by side, the one that commits last wins, so an older version could stay in the index until
the next edit. Jobs of one key (one root in one collection) run in turn, newest last, and a plain
job still waiting is replaced by a newer one, so N enqueues while one job runs make at most one
more run. A state move carries more than the job after it, so it is never replaced.
"""
from __future__ import annotations

import threading

from mantle.search.ingest import index_queue as iq
from mantle.search.ingest import pipeline_unified


def _queue():
    q = iq.IndexQueue(max_workers=4)
    q.start()
    return q


def test_a_second_version_enqueued_while_the_first_runs_is_written_last():
    q, index, runs = _queue(), {}, []
    release = threading.Event()

    def job(version, wait=None):
        def act():
            runs.append(version)
            if wait is not None:
                wait.wait(5)       # v1 is held until v2 is enqueued, so it would finish last
            index["a"] = version
            return True
        return act

    try:
        q.enqueue(iq.IndexTask(job("v1", release), key="a|c"))
        q.enqueue(iq.IndexTask(job("v2"), key="a|c"))
        release.set()
        q.flush(5)
    finally:
        q.stop()
    assert index == {"a": "v2"} and runs == ["v1", "v2"]


def test_many_enqueues_while_one_runs_make_at_most_one_more_run():
    q, runs = _queue(), []
    release = threading.Event()

    def act(n, wait=None):
        def go():
            runs.append(n)
            if wait is not None:
                wait.wait(5)
            return True
        return go

    try:
        q.enqueue(iq.IndexTask(act(0, release), key="a|c"))
        for n in range(1, 8):
            q.enqueue(iq.IndexTask(act(n), key="a|c"))
        q.enqueue(iq.IndexTask(act("other"), key="b|c"))
        release.set()
        q.flush(5)
        status = q.get_status()
    finally:
        q.stop()
    assert sorted(map(str, runs)) == ["0", "7", "other"], runs
    assert status["total_enqueued"] == 9 and q._inflight == 0 and q._keyed == {}


def test_a_state_move_waiting_is_not_replaced():
    q, runs = _queue(), []
    release = threading.Event()

    def act(n, wait=None):
        def go():
            runs.append(n)
            if wait is not None:
                wait.wait(5)
            return True
        return go

    try:
        q.enqueue(iq.IndexTask(act("edit"), key="a|c"))
        q.enqueue(iq.IndexTask(act("held", release), key="z|c"))
        q.enqueue(iq.IndexTask(act("move"), key="z|c", merges=False))
        q.enqueue(iq.IndexTask(act("after"), key="z|c"))
        release.set()
        q.flush(5)
    finally:
        q.stop()
    assert [r for r in runs if r != "edit"] == ["held", "move", "after"], runs


def test_an_artifact_s_job_is_keyed_by_its_root_and_collection(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline_unified.index_queue, "enqueue",
                        lambda action, **kw: seen.append(kw))
    art = type("A", (), {"id": "v2-id", "root_id": "root-1"})()
    pipeline_unified.enqueue_index_artifact(art, "coll-1")
    pipeline_unified.enqueue_index_artifact(art, "coll-1", vacate=["live"])
    assert [(s["key"], s["merges"]) for s in seen] == [("root-1|coll-1", True),
                                                      ("root-1|coll-1", False)]


def test_a_job_that_never_ran_does_not_hold_its_artifact_s_later_jobs():
    q, runs = _queue(), []

    class _Refuses:
        def submit(self, *a, **k):
            raise RuntimeError("cannot schedule new futures after shutdown")

    working = q._executor
    try:
        q._executor = _Refuses()
        q.enqueue(iq.IndexTask(lambda: runs.append("skipped") or True, key="a|c"))
        q.flush(5)
        q._executor = working
        q.enqueue(iq.IndexTask(lambda: runs.append("later") or True, key="a|c"))
        q.flush(5)
    finally:
        q._executor = working
        q.stop()
    assert runs == ["later"] and q._keyed == {}
