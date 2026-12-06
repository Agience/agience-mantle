"""A batch index of one collection builds its lexical indexer and resolves its cell principal once,
marks each artifact it indexed whatever the others did, and a job that reports failure is counted
as failed.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from mantle.search.ingest import index_queue as iq
from mantle.search.ingest import pipeline_unified as pu


@pytest.fixture
def wired(monkeypatch):
    calls = {"build": 0, "resolve": 0, "indexed": [], "marked": []}

    class Lexical:
        def index_artifact(self, principal_id, collection_id, artifact_id, fields, request):
            if artifact_id == "a-13":
                raise RuntimeError("this one fails")
            calls["indexed"].append((principal_id, artifact_id))
            return 1

    def build(store_db, segment="live"):
        calls["build"] += 1
        return Lexical()

    def resolve(store_db, collection_id):
        calls["resolve"] += 1
        return "root-principal"

    from mantle.search.mantle import principal, wiring
    from mantle.services import dependencies
    monkeypatch.setattr(dependencies, "get_store_db", lambda: iter([object()]))
    monkeypatch.setattr(principal, "resolve_cell_principal", resolve)
    monkeypatch.setattr(wiring, "build_sse_indexer", build)
    monkeypatch.setattr(wiring, "build_indexer", lambda *a, **k: None)
    monkeypatch.setattr(pu, "is_indexable", lambda a: True)
    monkeypatch.setattr(pu, "_extract_artifact_fields", lambda a: {"content": "words"})
    monkeypatch.setattr(pu, "_fields_to_index", lambda f: f)
    monkeypatch.setattr(pu, "_ingest_key_request", lambda p: None)
    monkeypatch.setattr(pu, "_mark_indexed", lambda aid: calls["marked"].append(aid))
    monkeypatch.setattr(pu, "index_queue", None)   # the batch runs here, synchronously
    return calls


def _artifacts(n):
    return [SimpleNamespace(id="a-%d" % i, root_id="a-%d" % i, state="live",
                            content_type="text/plain") for i in range(n)]


def test_a_batch_of_100_builds_one_indexer_and_resolves_one_principal(wired):
    assert pu.index_artifacts_batch(_artifacts(100), "coll-1") is False, "one failed"
    assert wired["build"] == 1 and wired["resolve"] == 1, wired
    assert len(wired["indexed"]) == 99
    assert {p for p, _ in wired["indexed"]} == {"root-principal"}


def test_one_failure_leaves_the_other_99_marked(wired):
    pu.enqueue_index_artifacts_batch(_artifacts(100), "coll-1")
    assert len(wired["marked"]) == 99 and "a-13" not in wired["marked"]


def test_a_job_that_returns_false_counts_as_failed():
    q = iq.IndexQueue(max_workers=2)
    q.start()
    try:
        q.enqueue(iq.IndexTask(lambda: False))
        q.enqueue(iq.IndexTask(lambda: True))
        q.flush(5)
        status = q.get_status()
    finally:
        q.stop()
    assert status["total_failed"] == 1 and status["total_processed"] == 1, status
