"""Recall has no top-k: the beacon cut alone decides how many answers there are (B-1086).

A seeded world: one collection of two hundred artifacts in one anchor cell. Three of them lie
close around one direction; the other hundred and ninety-seven are spread at random. A query
along that direction scores every one of the two hundred, and the cut returns the three, with
no count asked for anywhere on the way.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from mantle.search.mantle import MantleIndexer, MantleQueryEngine
from mantle.search.mantle.sse.router_accessor import MantleSseSearchAccessor
from mantle.search.mantle.stores import InMemoryCellStore
from .helpers import make_oracle, req, self_request

DIM = 32
N, BELONGING = 200, 3
#: How far each answer sits from the topic: a cosine near 0.96, against at most about 0.5 for
#: the random others. The cut returns the same answers from a top-50 pool and from all 200.
SPREAD = 0.05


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


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return (v / np.linalg.norm(v)).tolist()


def _world(seed):
    rng = np.random.default_rng(seed)
    topic = rng.standard_normal(DIM)
    chunks = [{"artifact_id": "answer-%d" % i, "chunk_id": 0,
               "embedding": _unit(topic / np.linalg.norm(topic) + SPREAD * rng.standard_normal(DIM))}
              for i in range(BELONGING)]
    chunks += [{"artifact_id": "other-%03d" % i, "chunk_id": 0,
                "embedding": _unit(rng.standard_normal(DIM))} for i in range(N - BELONGING)]
    return topic.tolist(), chunks


@pytest.mark.parametrize("seed", range(5))
def test_three_belonging_answers_among_two_hundred_come_back_as_three(seed):
    query, chunks = _world(seed)
    oracle, cells = make_oracle(), InMemoryCellStore()
    MantleIndexer(oracle, cells).index_artifact("o-1", "col-A", chunks, self_request("o-1", "update"))
    engine = MantleQueryEngine(oracle, cells)
    scored = []
    admit = engine._admit

    def spy(rows, dim, authorized):
        ids, vecs = admit(rows, dim, authorized)
        scored.extend(ids)
        return ids, vecs

    engine._admit = spy
    hits = engine.search(query, [("o-1", "col-A")], req())
    assert len(scored) == N
    assert {h.artifact_id for h in hits} == {"answer-%d" % i for i in range(BELONGING)}


def test_neither_the_engine_nor_the_cosine_arm_takes_a_count():
    assert "top_k" not in inspect.signature(MantleQueryEngine.search).parameters
    assert "top_k" not in inspect.signature(MantleSseSearchAccessor._by_cosine).parameters
