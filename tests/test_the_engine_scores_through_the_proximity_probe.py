"""The vector arm asks the proximity probe what is near the query (B-1087).

A seeded world: one cell of three hundred chunks, one of them exactly opposite the query. The
engine's scores are the cosine the matrix product gives, in the same order, whether the probe is
the full scan a standalone node has or the instrument's `SpectrumProbe` reached through a host's
``optics`` seam; a host that registers that seam has its probe called; and no row, not even the
antipodal one, falls outside the radius the probe is asked for.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from mantle.search import ranking
from mantle.search.mantle import MantleIndexer, MantleQueryEngine, proximity
from mantle.search.mantle.stores import InMemoryCellStore
from .helpers import make_oracle, req, self_request

DIM, N = 48, 300


@pytest.fixture(autouse=True)
def _no_host(monkeypatch):
    from prism import runner

    monkeypatch.setattr(runner, "_HOST_SEAMS", {})
    monkeypatch.delenv(ranking._ONTOLOGY_HOST_ENV, raising=False)
    monkeypatch.setattr(ranking, "_HOST_TRIED", None)


@pytest.fixture(autouse=True)
def _one_anchor():
    from mantle.search.anchors import store
    from mantle.search.anchors.anchorset import AnchorSet
    from mantle.search.anchors.repo import InMemoryAnchorRepo

    store.set_anchor_repo(InMemoryAnchorRepo())
    aset = AnchorSet("hf:test@1.0", DIM)
    aset.add_text("anchor-0", np.ones(DIM, dtype=np.float32))
    store.save_live_anchorset(aset)
    yield
    store.set_anchor_repo(None)


def _world(seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(DIM)
    q /= np.linalg.norm(q)
    rows = rng.standard_normal((N, DIM))
    rows[0] = -q
    chunks = [{"artifact_id": "a-%03d" % i, "chunk_id": 0, "embedding": rows[i].tolist()}
              for i in range(N)]
    return q, chunks


def _expected(q, chunks):
    """The cosine order the matrix product gives, over the same float32 rows the engine reads."""
    M = np.stack([np.asarray(c["embedding"], dtype=np.float32) for c in chunks])
    unit = M / np.linalg.norm(M, axis=1)[:, None]
    cos = unit @ np.asarray(q, dtype=np.float32)
    order = np.argsort(-cos, kind="stable")
    return [chunks[i]["artifact_id"] for i in order], cos[order]


def _scored(q, chunks, factory):
    engine = MantleQueryEngine(make_oracle(), InMemoryCellStore())
    best = {}
    engine._score_chunks(np.asarray(q, dtype=np.float32), chunks, "o-1", "col-A", best,
                         probe_factory=factory)
    hits = sorted(best.values(), key=lambda h: -h.score)
    return [h.artifact_id for h in hits], np.array([h.score for h in hits])


def _spectrum_probe():
    try:
        from entroptics.proximity import SpectrumProbe
    except ImportError:
        pytest.skip("the instrument is not installed")
    return SpectrumProbe


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("probe", ["full scan", "instrument"])
def test_the_probe_ranks_the_set_the_cosine_ranks(seed, probe):
    factory = proximity.FullScan if probe == "full scan" else _spectrum_probe()
    q, chunks = _world(seed)
    want_ids, want = _expected(q, chunks)
    got_ids, got = _scored(q, chunks, factory)
    assert got_ids == want_ids
    assert np.max(np.abs(got - want)) < 1e-6


@pytest.mark.parametrize("probe", ["full scan", "instrument"])
def test_the_row_opposite_the_query_is_within_the_radius(probe):
    factory = proximity.FullScan if probe == "full scan" else _spectrum_probe()
    q, chunks = _world(7)
    got_ids, got = _scored(q, chunks, factory)
    assert len(got_ids) == N
    assert got_ids[-1] == "a-000" and got[-1] == pytest.approx(-1.0, abs=1e-6)


def test_a_host_s_optics_seam_is_the_probe_a_search_scores_with(monkeypatch):
    from prism import runner

    SpectrumProbe = _spectrum_probe()
    built = []

    def factory(spectra):
        built.append(len(spectra))
        return SpectrumProbe(spectra)

    mod = types.ModuleType("fake_optics_seam")
    mod.proximity_probe_factory = lambda: factory
    monkeypatch.setitem(sys.modules, "fake_optics_seam", mod)
    runner.register_seam("optics", "fake_optics_seam")

    q, chunks = _world(3)
    oracle, cells = make_oracle(), InMemoryCellStore()
    MantleIndexer(oracle, cells).index_artifact("o-1", "col-A", chunks, self_request("o-1", "update"))
    hits = MantleQueryEngine(oracle, cells).search(q.tolist(), [("o-1", "col-A")], req())
    assert built == [N]
    assert hits


def test_a_node_with_no_host_scores_with_the_full_scan():
    assert proximity.probe_factory() is proximity.FullScan
