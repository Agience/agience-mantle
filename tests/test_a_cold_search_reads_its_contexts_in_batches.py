"""A search right after a start reads its contexts' postings and origins in batches, not one by one.

A reader of thousands of collections, each its own owner, searched them one owner at a time: two
posting statements per collection (its entries, then the layout written before entries), and one
origin-edge read per collection to find the principal its keys are derived under. On prod the
operator's first search after a start spent 15.6 s over 3,945 contexts there, every statement paid
against a cold store, while Origin was never asked for a key. The search now reads every owner's
postings in a few statements (`SqlitePostingStore.get_entries_across`) and walks every context's
origin chain a level at a time (`resolve_cell_principals`).

Counted, not timed: the reads a search makes do not depend on how busy the machine is.
"""
from __future__ import annotations

from mantle.db.edge import LatticeGraphStore
from mantle.entities.artifact import WORKSPACE_CONTENT_TYPE
from mantle.search.mantle import wiring
from mantle.search.mantle.oracle import LightConeGrantVerifier
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore
from mantle.services import workspace_service as ws
from mantle.services.acting_principal import acting_as

from .test_a_hyphenated_word_is_found_by_its_parts import _found, _note
from .test_there_is_no_promotion_state import USER, real_node

CONTEXTS = 200
NOTES = 12                 # under the recall's default page of hits

#: The store reads that answer one owner, or one node, at a time.
_ONE_BY_ONE = {
    SqlitePostingStore: ("get_entries", "get_posting", "get_entries_many", "get_postings_many"),
    LatticeGraphStore: ("edges_of",),
}


async def _cold_world(tmp_path, monkeypatch):
    db = real_node(tmp_path, monkeypatch)
    oracle = wiring._build_oracle()
    monkeypatch.setattr(oracle, "_verifier", LightConeGrantVerifier(db))
    with acting_as(USER, principal_type="user"):
        homes = [ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE,
                                     name="Context %d" % i).id for i in range(CONTEXTS)]
    step = CONTEXTS // NOTES
    notes = [await _note(db, homes[i * step], "Note %d" % i, "driftwood marker %d" % i)
             for i in range(NOTES)]
    wiring.reset_file_sse_stores()          # the posting store opened again, as after a start
    oracle.evict()
    oracle.forget_cache()
    return db, notes


def _counting(monkeypatch) -> dict:
    counts: dict = {}
    for cls, names in _ONE_BY_ONE.items():
        for name in names:
            real = getattr(cls, name)

            def counted(self, *a, _real=real, _name="%s.%s" % (cls.__name__, name), **k):
                counts[_name] = counts.get(_name, 0) + 1
                return _real(self, *a, **k)
            monkeypatch.setattr(cls, name, counted)
    return counts


async def test_a_cold_search_reads_its_contexts_in_batches(tmp_path, monkeypatch):
    db, notes = await _cold_world(tmp_path, monkeypatch)
    counts = _counting(monkeypatch)
    found = await _found(db, "driftwood")
    assert set(notes) <= found
    one_by_one = sum(counts.values())
    assert one_by_one < CONTEXTS // 4, (
        "a cold search over %d contexts made %d one-at-a-time reads (%s): it reads per context"
        % (CONTEXTS, one_by_one, counts))


async def test_the_contexts_principals_are_their_origin_roots(tmp_path, monkeypatch):
    """The batched walk gives each collection the principal the single walk does."""
    from mantle.db import lattice_api as la
    from mantle.search.mantle.principal import resolve_cell_principal, resolve_cell_principals

    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        top = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Top").id
        alone = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Alone").id
        inner = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Inner").id
        deeper = ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Deep").id
    la.add_artifact_to_collection(db, top, inner, origin=True)
    la.add_artifact_to_collection(db, inner, deeper, origin=True)
    ids = [top, alone, inner, deeper]
    assert resolve_cell_principals(db, ids) == {c: resolve_cell_principal(db, c) for c in ids}
    assert resolve_cell_principals(db, ids)[deeper] == top


async def test_a_search_logs_the_time_of_each_stage(tmp_path, monkeypatch, caplog):
    """A slow search on a node names the stage it spent its time in, with counts and never the
    query."""
    import logging

    db, notes = await _cold_world(tmp_path, monkeypatch)
    with caplog.at_level(logging.INFO, logger="mantle.search.mantle"):
        assert set(notes) <= await _found(db, "driftwood")
    lines = [r.getMessage() for r in caplog.records]
    scope = [ln for ln in lines if ln.startswith("light cone scope:")]
    narrowing = [ln for ln in lines if ln.startswith("MANTLE-SSE narrowing:")]
    assert scope and narrowing, lines
    for stage in ("grants=", "custody=", "narrowing=", "docs=", "authorize="):
        assert stage in scope[-1], scope[-1]
    for stage in ("ready=", "keys=", "open=", "tokens=", "entries=", "legacy=", "prefetch=", "match="):
        assert stage in narrowing[-1], narrowing[-1]
    assert not any("driftwood" in ln for ln in scope + narrowing)


def test_the_key_checks_read_grants_through_the_index_once_per_request(tmp_path, monkeypatch):
    """The oracle's verifier holds the store behind a deferred handle. Its grant read takes the
    grant reach index, never a parse of every grant doc, and shares the request's read with the
    search's own resolver."""
    from mantle.db import lattice_api as la
    from mantle.search.mantle.lightcone import LightConeResolver
    from mantle.search.mantle.oracle import one_read

    db = real_node(tmp_path, monkeypatch)
    with acting_as(USER, principal_type="user"):
        ws.create_container(db, USER, content_type=WORKSPACE_CONTENT_TYPE, name="Top")
    reads = {"index": 0, "docs": 0}
    real_index, real_docs = la.active_reach_grants, la.get_active_grants_for_grantee

    def index(*a, **k):
        reads["index"] += 1
        return real_index(*a, **k)

    def docs(*a, **k):
        reads["docs"] += 1
        return real_docs(*a, **k)

    monkeypatch.setattr(la, "active_reach_grants", index)
    monkeypatch.setattr(la, "get_active_grants_for_grantee", docs)
    deferred = wiring._LazyDb(lambda: db)
    with one_read():
        through_wrapper = LightConeResolver(deferred)._grants_for(USER, "user")
        direct = LightConeResolver(db)._grants_for(USER, "user")
    assert through_wrapper and through_wrapper == direct
    assert reads == {"index": 1, "docs": 0}, reads
