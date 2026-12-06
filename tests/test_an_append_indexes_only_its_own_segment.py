"""An append indexes its own segment and nothing more, however long the stream has grown: each
append writes the index entries of its own words, the same count at the 500th segment as at the
first, and no entry for any earlier segment. Recall finds words from the first, middle and last
segment. A finalise indexes the stream's joined content exactly as a full reindex of it would.

Runs on a real node, as a transcript shard sets it (`MANTLE_LEXICAL_BODY=full`): real store, real
index, real sealing."""
from __future__ import annotations

import time

import pytest

from mantle.search.mantle.sse import indexer as sse_indexer
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _auth
from .test_a_stream_grows_by_segments_and_is_finalised import _append, _req, _stream
from .test_there_is_no_promotion_state import USER, real_node
from mantle.routers import artifacts_router as artifacts

SEGMENTS = 500
#: Words every segment shares, and one word only that segment has.
COMMON = "the speaker said that we should look at the plan again before the next call"


def _marker(i: int) -> str:
    return "marker%sword" % "".join("abcdefghij"[int(d)] for d in "%03d" % i)


def _words(i: int) -> str:
    return "%s %s" % (COMMON, _marker(i))


@pytest.fixture
def db(tmp_path, monkeypatch):
    # A transcript shard indexes every word of a body, so any word said is found.
    monkeypatch.setenv("MANTLE_LEXICAL_BODY", "full")
    return real_node(tmp_path, monkeypatch)


@pytest.fixture
def writes(monkeypatch):
    """Each SSE index call, as (artifact_id, collection_id, entries written as (artifact, token),
    seconds, entries stripped)."""
    seen = []
    real = sse_indexer.SseIndexer.index_artifact

    def _spy(self, principal_id, collection_id, artifact_id, fields, request):
        store = self._postings
        added = []
        stripped = []
        real_add, real_delete = store.add_entry, store.delete_entry

        def _add(p, tok, art, col, blob):
            added.append((art, tok))
            return real_add(p, tok, art, col, blob)

        def _delete(*a, **k):
            stripped.append(a)
            return real_delete(*a, **k)

        store.add_entry, store.delete_entry = _add, _delete
        t0 = time.perf_counter()
        try:
            return real(self, principal_id, collection_id, artifact_id, fields, request)
        finally:
            del store.add_entry, store.delete_entry
            seen.append((artifact_id, collection_id, added, time.perf_counter() - t0, stripped))

    monkeypatch.setattr(sse_indexer.SseIndexer, "index_artifact", _spy)
    return seen


async def _recall(db, text):
    with acting_as(USER, principal_type="user"):
        out = await artifacts.recall_artifacts(
            body=artifacts.ArtifactRecallRequest(query_text=text), auth=_auth(), store_db=db)
    hits = out["hits"] if isinstance(out, dict) else out.hits
    return {(h["root_id"] if isinstance(h, dict) else h.root_id) for h in hits}


async def test_each_append_indexes_its_own_words_and_no_earlier_segment(db, writes):
    stream = await _stream(db)
    made = []
    for i in range(SEGMENTS):
        writes_before = len(writes)
        made.append((await _append(db, stream, _words(i), 5.0 * i))["id"])
        mine = writes[writes_before:]
        others = [w for w in mine if w[0] not in (made[-1], stream)]
        assert not others, "append %d indexed %s" % (i, sorted({w[0] for w in others}))
        assert all({a for a, _ in w[2]} <= {made[-1], stream} for w in mine), \
            "append %d wrote entries for another artifact" % i

    per_append = [sum(len(w[2]) for w in writes if w[0] == seg) for seg in made]
    seconds = [sum(w[3] for w in writes if w[0] == seg) for seg in made]
    tenth = SEGMENTS // 10
    print("\nentries per append: first %s, last %s; index seconds: first tenth %.4f, last %.4f"
          % (per_append[:3], per_append[-3:], sum(seconds[:tenth]), sum(seconds[-tenth:])))
    assert per_append[0] > 0
    assert len(set(per_append)) == 1, "each append writes the same count of entries"

    for i in (0, SEGMENTS // 2, SEGMENTS - 1):
        found = await _recall(db, _marker(i))
        assert made[i] in found, "recall missed segment %d" % i


async def test_a_finalise_indexes_the_stream_as_a_full_reindex_does(db, writes):
    from mantle.db import backend as store
    from mantle.search.ingest.pipeline_unified import index_artifact

    stream = await _stream(db)
    for i in range(20):
        await _append(db, stream, _words(i), 5.0 * i)
    with acting_as(USER, principal_type="user"):
        await artifacts.finalise_stream(artifact_id=stream, request=_req(), auth=_auth(),
                                        store_db=db, body=artifacts.FinaliseStreamRequest())
    finalised = [w for w in writes if w[0] == stream]
    assert finalised, "a finalise indexes the stream"
    at_finalise = sorted(finalised[-1][2])

    writes.clear()
    with acting_as(USER, principal_type="user"):
        doc = store.get_artifact(db, stream)
        assert index_artifact(doc, finalised[-1][1])
    full = [w for w in writes if w[0] == stream]
    # A reindex writes only what changed: after the finalise the index already holds exactly what
    # a full index of the content holds, so the full reindex adds and strips nothing.
    assert full and full[-1][2] == [] and full[-1][4] == [], \
        "a full reindex after the finalise finds the index already whole"
    assert len(at_finalise) > len(COMMON.split()) + 20, "the joined content is indexed whole"
    found = await _recall(db, _marker(19))
    assert stream in found, "the finalised stream is found by a word of its last segment"
