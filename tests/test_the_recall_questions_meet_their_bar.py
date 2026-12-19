"""The 40 recall questions of `bench_recall` (CASES) are answered first for at least BAR_HIT_AT_1 of
them and in the top three for at least BAR_HIT_AT_3, written as mantle-import writes a file: its
context (`_context`, the whole) and its passages, each with that context, by the default model.
Files rank as the core's vector arm ranks them (`mantle.core.vectors`), by the root mean square of
the L2 distances of their nearest part and their whole, here under exact distances, so the bar is
held in seconds rather than by a full node run (B-9131, B-9138).

The default model's weights are needed; without them the test is skipped.
"""
from __future__ import annotations

import numpy as np
import pytest

from mantle.scripts import bench_recall as bench


@pytest.fixture(scope="module")
def embed():
    pytest.importorskip("model2vec")
    try:
        return bench._Embedder()
    except Exception as exc:  # weights not on this machine and no network to fetch them
        pytest.skip(f"the default model is not available: {exc}")


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def test_the_questions_meet_the_bar(embed):
    corpus = bench._corpus(bench._root(), 0)
    owner, texts, wholes = [], [], []
    for i, (path, text) in enumerate(corpus):
        context = bench._context(path, text)
        wholes.append(context)
        for a, b in bench._passages(path, text):
            owner.append(i)
            texts.append(context + "\n" + text[a:b])
    passages = _unit(embed(texts))
    whole = _unit(embed(wholes))
    questions = _unit(embed([q for q, _ in bench.CASES]))
    index = {path: i for i, (path, _) in enumerate(corpus)}
    ranks = {}
    # On unit vectors a squared L2 distance is 2 - 2 * cosine.
    for (question, target), sims, own in zip(bench.CASES, questions @ passages.T, questions @ whole.T):
        best = np.full(len(corpus), -np.inf, dtype=np.float32)
        np.maximum.at(best, np.asarray(owner), sims)
        near = 2 - 2 * np.maximum(best, own)
        far = ((near + (2 - 2 * own)) / 2)
        ranks[question] = int((far < min(far[index[a]] for a in bench.answers(target))).sum()) + 1
    first = sum(1 for r in ranks.values() if r == 1)
    top3 = sum(1 for r in ranks.values() if r <= 3)
    assert first >= bench.BAR_HIT_AT_1 and top3 >= bench.BAR_HIT_AT_3, (
        first, top3, {q: r for q, r in ranks.items() if r > 1})

