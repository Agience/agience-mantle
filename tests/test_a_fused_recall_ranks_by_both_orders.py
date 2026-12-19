"""A recall with terms and a vector: the cosine order, then what only the terms matched.

The vector gives the cosine order over everything the caller can read, so a hit near the vector
that carries none of the terms still comes back, first. The terms give the coverage order over what
they matched, and a hit there the vector did not rank follows. Each hit says its place in both
orders. `relevance` and `sort="fused"` give the same order. Nothing outside the light cone appears
in either half.

The stack is the production one from `test_lexical_narrows_semantic_ranks`: real encrypted
indexes, a real oracle, with only the lattice and the light cone as doubles.
"""
from __future__ import annotations

import os

import pytest

from mantle.search.mantle.sse.router_accessor import FusedNeedsBoth

from .test_lexical_narrows_semantic_ranks import (  # noqa: F401 (the autouse AnchorSet fixture)
    MID, NEW, OLD, QUERY_VEC, SECRET, _accessor, _build_stack, _graded_doc_vecs, _live_anchorset,
    _query, stack,
)


def _fused(text, *, vector=QUERY_VEC, sort="fused"):
    q = _query(text, sort=sort)
    q.query_embedding = list(vector) if vector is not None else None
    return q


@pytest.fixture
def graded(tmp_path):
    """NEW is the query vector's own direction, and OLD and MID lie off it."""
    return _build_stack(os.path.join(str(tmp_path), "graded"), _graded_doc_vecs())


def test_a_hit_near_the_vector_comes_back_without_the_terms(graded):
    # "earliest" is in OLD alone. NEW carries no such word but is the vector's own direction.
    result = _accessor(graded).search(_fused("earliest"))
    assert result.ordering == "fused"
    hits = {h.doc_id: h for h in result.hits}
    assert OLD in hits and NEW in hits
    assert (hits[OLD].rank_lexical, hits[NEW].rank_lexical) == (1, None)
    assert hits[NEW].rank_vector == 1
    assert result.hits[0].doc_id == NEW, "the vector's nearest leads, though it lacks the term"
    assert SECRET not in hits, "the vector half ranks only what the caller can read"


def test_the_vector_order_leads_and_each_hit_carries_both_ranks(stack):
    # Every readable artifact says "filing", and every one is a vector match.
    result = _accessor(stack).search(_fused("filing"))
    assert result.ordering == "fused"
    assert {h.doc_id for h in result.hits} == {OLD, MID, NEW}
    assert [h.rank_vector for h in result.hits] == [1, 2, 3]
    assert all(h.rank_lexical for h in result.hits)
    assert result.total == 3


def test_the_secret_stays_out_even_when_its_own_term_is_asked(stack):
    result = _accessor(stack).search(_fused("helioseismology"))
    assert SECRET not in {h.doc_id for h in result.hits}
    assert all(h.rank_lexical is None for h in result.hits), "no readable hit carries the term"


@pytest.mark.parametrize("text,vector", [("filing", None), ("", QUERY_VEC)])
def test_a_fused_order_needs_both_terms_and_a_vector(stack, text, vector):
    with pytest.raises(FusedNeedsBoth, match="needs both"):
        _accessor(stack).search(_fused(text, vector=vector))


@pytest.mark.parametrize("sort", [None, "relevance"])
def test_relevance_with_terms_and_a_vector_gives_the_same_order(graded, sort):
    named = _accessor(graded).search(_fused("earliest"))
    default = _accessor(graded).search(_fused("earliest", sort=sort))
    assert default.ordering == "fused"
    assert [h.doc_id for h in default.hits] == [h.doc_id for h in named.hits]


def test_a_vector_alone_still_orders_by_cosine(stack):
    result = _accessor(stack).search(_fused("", sort=None))
    assert result.ordering == "semantic"
    assert all(h.rank_lexical is None and h.rank_vector is None for h in result.hits)
