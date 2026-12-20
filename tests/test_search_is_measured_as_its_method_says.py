"""The measures and comparisons in docs/measuring-search.md, on rankings small enough to work by hand."""
import math

import pytest

from mantle.scripts import search_measures as m

JUDGED = {"a": 2, "b": 1, "c": 0, "d": 2}


def test_ndcg_uses_exponential_gains_and_is_one_for_the_ideal_order():
    assert m.gain(2) == 3 and m.gain(1) == 1 and m.gain(0) == 0
    assert m.ndcg(["a", "d", "b"], JUDGED) == pytest.approx(1.0)
    worst = m.ndcg(["c", "b", "a", "d"], JUDGED)
    assert 0 < worst < 1
    ideal = 3 + 3 / math.log2(3) + 1 / 2
    assert m.ndcg(["b"], JUDGED) == pytest.approx(1 / ideal)
    assert m.ndcg(["x"], {"x": 0}) == 0.0


def test_mrr_counts_the_first_needed_artifact_only():
    assert m.mrr(["b", "c", "a"], JUDGED) == pytest.approx(1 / 3)
    assert m.mrr(["b", "c"], JUDGED) == 0.0


def test_recall_at_k_is_over_the_needed_artifacts():
    assert m.recall_at(["a", "b", "c"], JUDGED, 3) == 0.5
    assert m.recall_at(["a", "b", "d"], JUDGED, 3) == 1.0
    assert m.recall_at(["b"], {"b": 1}, 1) is None


def test_selection_uses_one_relevant_set_and_says_when_a_needed_one_is_missing():
    s = m.selection(["a", "b", "c"], JUDGED)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)
    assert s["missing"] is True
    full = m.selection(["a", "b", "d"], JUDGED)
    assert full["f1"] == 1.0 and full["missing"] is False


def test_unjudged_counts_what_a_run_returned_that_was_never_pooled():
    assert m.unjudged(["a", "x", "y"], JUDGED) == 2


def test_the_cluster_bootstrap_resamples_a_source_whole():
    # One source carries every gain: resampling it whole gives an interval that reaches 0.
    diffs = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    mean, lo, hi = m.cluster_bootstrap(diffs, ["s1", "s1", "s1", "s2", "s3", "s4"], resamples=2000)
    assert mean == 0.5
    assert lo == 0.0 and hi > mean
    per_question = m.cluster_bootstrap(diffs, ["q%d" % i for i in range(6)], resamples=2000)
    assert per_question[1] > 0.0


def test_the_permutation_test_tells_a_steady_gain_from_noise():
    assert m.permutation_p([0.1] * 30, permutations=2000) < 0.01
    assert m.permutation_p([0.1, -0.1] * 15, permutations=2000) > 0.5


def test_holm_adjusts_in_order_and_stays_monotone():
    got = m.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert got == {"x": pytest.approx(0.03), "z": pytest.approx(0.06), "y": pytest.approx(0.06)}


def test_the_test_set_size_comes_from_the_paired_spread_and_has_a_floor():
    wide = [0.3, -0.3] * 20
    assert m.paired_n(wide, 0.05) == math.ceil(((1.959964 + 0.841621) * 0.3038218101251 / 0.05) ** 2)
    assert m.paired_n([0.01, -0.01] * 20, 0.05) == 200
