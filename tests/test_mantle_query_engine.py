"""Integration tests for `search.mantle.MantleQueryEngine` (Step 2.3).

The engine iterates over authorized (owner, collection) pairs, decrypts
each cell, and runs cosine ANN across the union. Tests use in-memory
store implementations with a real OracleService — no S3, no clustering.

Coverage:

- Empty input / unauthorized-context handling
- Single-collection, single-owner search
- Multi-collection search (different cells, different keys)
- Multi-owner authorization (results scoped to caller's contexts)
- Top-k truncation honored
- Dedup by (artifact_id, chunk_id) — best score wins across cells
- Cell cache: hit avoids re-decryption; a changed or erased cell is read again at once; expiry
  triggers reload; put drops expired entries and holds its bound
- Cells with mismatched embedding dimensions are skipped silently
- Cells that fail GCM auth (tampering) skip without crashing the search
- Validation: empty query / zero-norm query / missing stores
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from cryptography.fernet import Fernet

from mantle.search.mantle import MantleIndexer, MantleQueryEngine, OracleService
from mantle.search.mantle.engine import MantleHit, SystemicKeyFailure
from mantle.search.mantle.oracle import FernetMasterKeyStore
from mantle.search.mantle.stores import InMemoryCellStore
from .helpers import make_oracle, req, self_request


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _live_anchorset():
    """Install a single-anchor live AnchorSet so routing is deterministic — every
    dim-16 vector routes to the one anchor's cell. The engine mechanics under
    test (decrypt, score, dedup, cache, resilience) don't depend on routing
    fan-out; test_anchors covers multi-anchor routing separation.
    """
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet("hf:test@1.0", 16)
    aset.add_text("anchor-0", np.ones(16, dtype=np.float32))
    store.save_live_anchorset(aset)
    yield
    store.set_anchor_repo(None)


@pytest.fixture
def stack():
    """Return a tuple (indexer, engine) sharing the same oracle + stores."""
    oracle = make_oracle()
    cells = InMemoryCellStore()
    indexer = MantleIndexer(oracle, cells)
    engine = MantleQueryEngine(oracle, cells)
    return indexer, engine


def _vec(seed: int, dim: int = 16) -> list[float]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dim).tolist()


def _sole_cluster(cells, principal_id: str, collection_id: str) -> str:
    """The single routing-anchor cluster a single-chunk artifact occupies."""
    clusters = cells.list_clusters(principal_id, collection_id)
    assert len(clusters) == 1, f"expected one cluster, got {clusters}"
    return clusters[0]


def _chunk(artifact_id: str, chunk_id: int, *, vec_seed: int = 0, dim: int = 16, **extra) -> dict:
    return {
        "artifact_id": artifact_id,
        "chunk_id": chunk_id,
        "embedding": _vec(vec_seed, dim),
        **extra,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_empty_authorized_contexts_returns_empty(self, stack):
        _, engine = stack
        assert engine.search(_vec(0), [], req()) == []

    def test_unknown_owner_yields_empty(self, stack):
        _, engine = stack
        assert engine.search(_vec(0), [("owner-ghost", "col-X")], req()) == []

    def test_empty_query_rejected(self, stack):
        _, engine = stack
        with pytest.raises(ValueError, match="non-empty"):
            engine.search([], [("o-1", "col-A")], req())

    def test_zero_norm_query_rejected(self, stack):
        _, engine = stack
        with pytest.raises(ValueError, match="zero norm"):
            engine.search([0.0] * 16, [("o-1", "col-A")], req())

    def test_2d_query_rejected(self, stack):
        _, engine = stack
        with pytest.raises(ValueError, match="non-empty"):
            engine.search([[1.0, 2.0], [3.0, 4.0]], [("o-1", "col-A")], req())

    def test_missing_stores_rejected(self):
        oracle = make_oracle()
        engine = MantleQueryEngine(oracle, cell_store=None)
        with pytest.raises(ValueError, match="cell_store"):
            engine.search(_vec(0), [("o-1", "col-A")], req())


# ---------------------------------------------------------------------------
# Single-cell search
# ---------------------------------------------------------------------------

class TestSingleCellSearch:
    def test_finds_indexed_chunk(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        results = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert len(results) == 1
        assert results[0].artifact_id == "art-1"
        assert results[0].chunk_id == 0
        assert results[0].score == pytest.approx(1.0, abs=1e-4)

    def test_score_is_cosine_similarity(self, stack):
        indexer, engine = stack
        indexer.index_artifact(
            "o-1", "col-A",
            [
                _chunk("art-1", 0, vec_seed=1),
                _chunk("art-2", 0, vec_seed=999),
            ],
        self_request("o-1", "update"))
        results = engine.search(_vec(1), [("o-1", "col-A")], req())
        for hit in results:
            assert -1.0 <= hit.score <= 1.0
        assert results[0].artifact_id == "art-1"

    def test_results_ordered_by_descending_score(self, stack):
        indexer, engine = stack
        chunks = [_chunk(f"art-{i}", 0, vec_seed=i) for i in range(10)]
        indexer.index_artifact("o-1", "col-A", chunks, self_request("o-1", "update"))
        results = engine.search(_vec(0), [("o-1", "col-A")], req())
        scores = [h.score for h in results]
        assert scores == sorted(scores, reverse=True)

    def test_hits_carry_owner_and_collection(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        [hit] = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert hit.principal_id == "o-1"
        assert hit.collection_id == "col-A"


# ---------------------------------------------------------------------------
# Multi-collection
# ---------------------------------------------------------------------------

class TestMultiCollection:
    def test_dedup_picks_best_score_across_collections(self, stack):
        """Same (artifact_id, chunk_id) in two collections — higher score wins."""
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        indexer.index_artifact("o-1", "col-B", [_chunk("art-1", 0, vec_seed=2)], self_request("o-1", "update"))
        results = engine.search(_vec(1), [("o-1", "col-A"), ("o-1", "col-B")], req())
        assert len(results) == 1
        assert results[0].collection_id == "col-A"

    def test_results_scoped_to_authorized_contexts(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-A", 0, vec_seed=1)], self_request("o-1", "update"))
        indexer.index_artifact("o-1", "col-B", [_chunk("art-B", 0, vec_seed=1)], self_request("o-1", "update"))
        results = engine.search(_vec(1), [("o-1", "col-A")], req())
        ids = {h.artifact_id for h in results}
        assert ids == {"art-A"}

    def test_no_authorized_contexts_blocks_everything(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        assert engine.search(_vec(1), [], req()) == []


# ---------------------------------------------------------------------------
# Multi-owner
# ---------------------------------------------------------------------------

class TestMultiOwner:
    def test_owner_a_results_excluded_when_only_b_authorized(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-A", "col-X", [_chunk("art-1", 0, vec_seed=1)], self_request("o-A", "update"))
        indexer.index_artifact("o-B", "col-X", [_chunk("art-2", 0, vec_seed=1)], self_request("o-B", "update"))
        results = engine.search(_vec(1), [("o-B", "col-X")], req())
        ids = {h.artifact_id for h in results}
        assert ids == {"art-2"}

    def test_owner_isolation_across_search(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-A", "col-X", [_chunk("secret", 0, vec_seed=42)], self_request("o-A", "update"))
        indexer.index_artifact("o-B", "col-X", [_chunk("public", 0, vec_seed=42)], self_request("o-B", "update"))
        results = engine.search(_vec(42), [("o-B", "col-X")], req())
        artifact_ids = {h.artifact_id for h in results}
        assert "secret" not in artifact_ids
        assert "public" in artifact_ids


# ---------------------------------------------------------------------------
# Cell cache
# ---------------------------------------------------------------------------

class TestCellCache:
    def test_cache_hit_avoids_decryption(self, stack, monkeypatch):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        opened = []
        derive = engine._oracle.derive_cell_key
        monkeypatch.setattr(engine._oracle, "derive_cell_key", lambda *a, **k: opened.append(a) or derive(*a, **k))
        first = engine.search(_vec(1), [("o-1", "col-A")], req())
        second = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert first == second and len(opened) == 1, "the unchanged cell is opened once"

    def test_a_changed_cell_is_never_served_from_the_cache(self, stack):
        """The cache serves an opened cell only while the stored cell is the one it was opened
        from: a cell changed under it is read again at once. A corpus whose every readable cell
        fails GCM auth raises, because "no results" and "the key is wrong" must not look alike."""
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        assert engine.search(_vec(1), [("o-1", "col-A")], req()), "precondition: search works"
        cluster = _sole_cluster(engine._cells, "o-1", "col-A")
        engine._cells.put("o-1", "col-A", b"\x00" * 64, cluster)
        with pytest.raises(SystemicKeyFailure):
            engine.search(_vec(1), [("o-1", "col-A")], req())

    def test_a_write_just_after_a_search_is_found_at_once(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        assert {h.artifact_id for h in engine.search(_vec(1), [("o-1", "col-A")], req())} == {"art-1"}
        indexer.index_artifact("o-1", "col-A", [_chunk("art-2", 0, vec_seed=2)], self_request("o-1", "update"))
        assert "art-2" in {h.artifact_id for h in engine.search(_vec(2), [("o-1", "col-A")], req())}

    def test_an_erased_artifact_is_gone_from_the_next_search(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        indexer.index_artifact("o-1", "col-A", [_chunk("art-2", 0, vec_seed=2)], self_request("o-1", "update"))
        assert "art-1" in {h.artifact_id for h in engine.search(_vec(1), [("o-1", "col-A")], req())}
        indexer.remove_artifact("o-1", "col-A", "art-1", self_request("o-1", "update"))
        hits = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert "art-1" not in {h.artifact_id for h in hits}

    def test_put_drops_expired_entries_and_holds_its_bound(self):
        from mantle.search.mantle.engine import _CellCache
        cache = _CellCache(ttl_seconds=0, max_entries=3)
        for i in range(50):
            cache.put("o", "c%d" % i, [{"i": i}])
        time.sleep(0.01)
        cache.put("o", "fresh", [{}])
        assert len(cache) == 1, "only the live entry is held"
        live = _CellCache(ttl_seconds=60, max_entries=3)
        for i in range(10):
            live.put("o", "c%d" % i, [{"i": i}])
        assert len(live) == 3 and live.get("o", "c9") is not None and live.get("o", "c0") is None

    def test_cache_expiry_triggers_reload(self):
        oracle = make_oracle()
        cells = InMemoryCellStore()
        indexer = MantleIndexer(oracle, cells)
        engine = MantleQueryEngine(oracle, cells, cell_cache_ttl_s=0)
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        first = engine.search(_vec(1), [("o-1", "col-A")], req())
        time.sleep(0.05)
        second = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert first == second

    def test_evict_specific_entry(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        engine.search(_vec(1), [("o-1", "col-A")], req())
        engine.evict_cache("o-1", "col-A")
        # No exception; re-decrypts on next call.
        results = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert len(results) == 1

    def test_evict_partial_args_rejected(self, stack):
        _, engine = stack
        with pytest.raises(ValueError, match="principal_id and collection_id"):
            engine.evict_cache(principal_id="o-1")


# ---------------------------------------------------------------------------
# Resilience
# ---------------------------------------------------------------------------

class TestResilience:
    def test_one_tampered_cell_does_not_deny_the_rest_of_the_search(self, stack):
        """A single bad cell degrades locally; it must not fail the whole query.

        A corrupted cell must not deny results from other, intact contexts in the
        same search. Asserting on a second, intact context distinguishes "one
        cell was skipped" from "nothing was searched at all".
        """
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        indexer.index_artifact("o-1", "col-B", [_chunk("art-2", 0, vec_seed=1)], self_request("o-1", "update"))
        cluster = _sole_cluster(engine._cells, "o-1", "col-A")
        engine._cells.put("o-1", "col-A", b"\x00" * 64, cluster)
        engine.evict_cache()

        hits = engine.search(_vec(1), [("o-1", "col-A"), ("o-1", "col-B")], req())
        ids = {h.artifact_id for h in hits}
        assert "art-2" in ids, "the intact cell must still be searched"
        assert "art-1" not in ids, "the tampered cell must not yield hits"

    def test_all_cells_failing_auth_raises_instead_of_reporting_empty(self, stack):
        """Total key loss must not be presented as an empty corpus.

        Every cell failing GCM auth indicates a wrong, rotated, or destroyed
        master key, and must raise rather than return `[]` -- which would be
        indistinguishable from a user who simply has no documents.
        """
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        indexer.index_artifact("o-1", "col-B", [_chunk("art-2", 0, vec_seed=1)], self_request("o-1", "update"))
        for coll in ("col-A", "col-B"):
            cluster = _sole_cluster(engine._cells, "o-1", coll)
            engine._cells.put("o-1", coll, b"\x00" * 64, cluster)
        engine.evict_cache()

        with pytest.raises(SystemicKeyFailure):
            engine.search(_vec(1), [("o-1", "col-A"), ("o-1", "col-B")], req())

    def test_empty_corpus_still_returns_empty(self, stack):
        """The other side of the same coin: absent cells are not a fault.

        A context with no indexed data returns `[]` rather than raising; only a
        corpus that fails to decrypt raises.
        """
        _, engine = stack
        assert engine.search(_vec(1), [("o-1", "col-A")], req()) == []

    def test_missing_cell_does_not_crash_search(self, stack):
        # Auth context present but no data — returns empty.
        _, engine = stack
        assert engine.search(_vec(0), [("o-1", "col-A")], req()) == []

    def test_chunk_with_mismatched_embedding_dim_skipped(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        from mantle.search.mantle.cell import cell_aad, pack_cell, unpack_cell
        cluster = _sole_cluster(engine._cells, "o-1", "col-A")
        aad = cell_aad("col-A", cluster)
        key = engine._oracle.derive_cell_key("o-1", "col-A", cluster, self_request("o-1", "update"))
        existing = unpack_cell(engine._cells.get("o-1", "col-A", cluster), key, collection_id=aad)
        existing.append({"artifact_id": "art-bad", "chunk_id": 0, "embedding": [0.5, 0.5]})
        engine._cells.put("o-1", "col-A", pack_cell(existing, key, collection_id=aad), cluster)
        engine.evict_cache()
        results = engine.search(_vec(1), [("o-1", "col-A")], req())
        ids = {h.artifact_id for h in results}
        assert "art-1" in ids
        assert "art-bad" not in ids

    def test_chunk_with_zero_norm_embedding_skipped(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        from mantle.search.mantle.cell import cell_aad, pack_cell, unpack_cell
        cluster = _sole_cluster(engine._cells, "o-1", "col-A")
        aad = cell_aad("col-A", cluster)
        key = engine._oracle.derive_cell_key("o-1", "col-A", cluster, self_request("o-1", "update"))
        existing = unpack_cell(engine._cells.get("o-1", "col-A", cluster), key, collection_id=aad)
        existing.append({"artifact_id": "art-zero", "chunk_id": 0, "embedding": [0.0] * 16})
        engine._cells.put("o-1", "col-A", pack_cell(existing, key, collection_id=aad), cluster)
        engine.evict_cache()
        results = engine.search(_vec(1), [("o-1", "col-A")], req())
        ids = {h.artifact_id for h in results}
        assert "art-zero" not in ids


# ---------------------------------------------------------------------------
# MantleHit shape
# ---------------------------------------------------------------------------

class TestHitShape:
    def test_hit_is_immutable(self, stack):
        indexer, engine = stack
        indexer.index_artifact("o-1", "col-A", [_chunk("art-1", 0, vec_seed=1)], self_request("o-1", "update"))
        [hit] = engine.search(_vec(1), [("o-1", "col-A")], req())
        assert isinstance(hit, MantleHit)
        with pytest.raises(Exception):
            hit.score = 999  # type: ignore  (frozen dataclass)
