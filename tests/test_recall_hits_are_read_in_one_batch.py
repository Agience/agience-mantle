"""Recall hits are read in one batch by the one batch reader, not hit by hit (B-5627).

Recall hydration (`router_accessor._hydrate`) reads its page through `db.batch_read.read_many`: one
lineage read and one keyed read for the whole page, and one non-strict decrypt per hit, all inside one
`one_read()` scope so the caller's grants are read once. With `artifacts: true` the recall route
returns the same documents (`_authorized_hit_docs`), so nothing reads or decrypts them a second time.
"""
from __future__ import annotations

import inspect
import json

from fastapi import HTTPException

from mantle.db import backend
from mantle.routers import artifacts_router as R
from mantle.search.mantle import request_scope
from mantle.search.mantle.sse.router_accessor import MantleSseSearchAccessor, _Ranked

N = 50
MISSING = {"r-07", "r-23", "r-41"}          # removed between ranking and hydration
UNREADABLE = "r-11"                          # a body this reader cannot open


def _doc(i: int) -> dict:
    aid = "r-%02d" % i
    return {"id": aid, "root_id": aid, "state": "live", "collection_id": "col-1",
            "context": json.dumps({"title": "Title %d" % i, "tags": ["t%d" % i]}),
            "content": "", "content_ref": "cas/%s" % aid, "created_by": "u-1",
            "modified_time": "2026-01-01T00:00:00Z"}


class _Graph:
    def __init__(self):
        self.calls = []

    def edges_of_many(self, nodes, label=None, direction="in"):
        self.calls.append(list(nodes))
        return {}


class _Store:
    def __init__(self):
        self.graph = _Graph()


class _Counts:
    """Every store read and decrypt the reader can make, counted."""

    def __init__(self, monkeypatch):
        self.docs = {"r-%02d" % i: _doc(i) for i in range(N) if "r-%02d" % i not in MISSING}
        self.keyed, self.lineage, self.single = [], [], []
        self.decrypts, self.scopes = [], []

        def get_raw_artifacts(db, ids):
            self.keyed.append(list(ids))
            return {a: dict(self.docs[a]) for a in ids if a in self.docs}

        def find_newest_by_roots(db, ids):
            self.lineage.append(list(ids))
            return {a: dict(self.docs[a]) for a in ids if a in self.docs}

        def per_id(*args, **kwargs):
            self.single.append(args[1:])
            raise AssertionError("a hit was read on its own")

        def decrypt(doc, *, strict=True):
            self.decrypts.append((doc["id"], strict))
            self.scopes.append(request_scope._ONE_READ.get())
            doc["content"] = "" if doc["id"] == UNREADABLE else "body of " + doc["id"]

        monkeypatch.setattr(backend, "get_raw_artifacts", get_raw_artifacts)
        monkeypatch.setattr(backend, "find_newest_by_roots", find_newest_by_roots)
        monkeypatch.setattr(backend, "get_raw_artifact", per_id)
        monkeypatch.setattr(backend, "find_newest_by_root", per_id)
        monkeypatch.setattr(backend, "_decrypt_artifact_content", decrypt)

    def reads(self):
        return len(self.keyed) + len(self.lineage) + len(self.single)


def _ranked():
    # Reverse order, so the hits' order is the ranking's and not the store's.
    return [_Ranked(artifact_id="r-%02d" % i, score=float(i), collection_id=None,
                    principal_id="u-1") for i in reversed(range(N))]


def _hydrate(store_db):
    acc = MantleSseSearchAccessor(None, store_db=store_db, embeddings=lambda texts: [],
                                  segment="live")
    return acc._hydrate(_ranked())


def test_fifty_hits_cost_two_batched_reads_and_one_decrypt_each(monkeypatch):
    counts = _Counts(monkeypatch)
    hits = _hydrate(_Store())

    assert len(counts.lineage) == 1 and len(counts.keyed) == 1 and not counts.single
    assert len(counts.lineage[0]) == N, "the lineage read takes the whole page"
    assert set(counts.keyed[0]) == MISSING, "the keyed read takes only what the first missed"

    resolved = [h.doc_id for h in hits if h.doc_id not in MISSING]
    assert sorted(i for i, _ in counts.decrypts) == sorted(resolved), "one decrypt per hit"
    assert all(strict is False for _, strict in counts.decrypts), "decryption is non-strict"
    assert counts.scopes[0] is not None and all(s is counts.scopes[0] for s in counts.scopes), (
        "every body opens inside one one_read() scope")


def test_hits_keep_their_order_and_a_missing_doc_still_gives_a_hit(monkeypatch):
    _Counts(monkeypatch)
    hits = _hydrate(_Store())

    assert [h.doc_id for h in hits] == [r.artifact_id for r in _ranked()]
    for hit in hits:
        if hit.doc_id in MISSING:
            assert hit.title == "" and hit.content == "" and hit.document is None
            assert hit.root_id == hit.version_id == hit.doc_id
        else:
            assert hit.title.startswith("Title ") and hit.document["id"] == hit.doc_id
    unreadable = next(h for h in hits if h.doc_id == UNREADABLE)
    assert unreadable.content == "", "a body that cannot be opened gives no content"
    assert next(h for h in hits if h.doc_id == "r-12").content == "body of r-12"


def test_artifacts_true_reuses_the_hit_documents(monkeypatch):
    counts = _Counts(monkeypatch)
    store_db = _Store()
    hits = _hydrate(store_db)
    reads, decrypts = counts.reads(), len(counts.decrypts)

    asked = []

    def check_access(auth, aid, action, db, *, read_memo=None, **kw):
        assert aid in read_memo["doc"], "the hit's document is the row authorization reads"
        asked.append((aid, action))
        if aid == "r-30":
            raise HTTPException(status_code=404, detail="Not found")

    def refuse(*a, **k):
        raise AssertionError("artifacts:true read its documents again")

    monkeypatch.setattr(R, "check_access", check_access)
    monkeypatch.setattr(R, "_find_artifact", refuse)
    monkeypatch.setattr(R, "_find_archived_artifact", refuse)

    docs = R._authorized_hit_docs(store_db, object(), hits)

    assert counts.reads() == reads and len(counts.decrypts) == decrypts, (
        "no artifact is read or decrypted a second time")
    assert len(store_db.graph.calls) == 1, "the walks' first edges are read in one batch"
    resolved = [h.doc_id for h in hits if h.doc_id not in MISSING]
    assert asked == [(a, "read") for a in resolved], "each hit is authorized as before"
    assert [d["id"] for d in docs] == [a for a in resolved if a != "r-30"], (
        "a hit the caller may not read is left out, silently")
    assert next(d for d in docs if d["id"] == "r-12")["content"] == "body of r-12"


def test_the_recall_route_does_not_fetch_its_artifacts_again():
    src = inspect.getsource(R.recall_artifacts)
    assert "_authorized_hit_docs" in src and "_fetch_authorized_docs" not in src
