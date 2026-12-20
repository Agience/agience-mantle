"""The measures and comparisons of docs/measuring-search.md, over judged rankings.

A judgement maps an artifact id to its grade: 2 needed, 1 useful, 0 not relevant (an artifact not
judged counts as 0, and `unjudged` says how many a ranking returned). A ranking is the ids a
configuration returned, best first; a selection is the ids it kept after its cut.

Rank: `ndcg` (primary, at 10, exponential gains 2^grade - 1), `mrr` over the first needed artifact,
`recall_at` over the needed artifacts. Selection: `selection` gives precision, recall and F1
against the relevant set (needed or useful), and whether a needed artifact is missing.

Comparisons between a configuration and the baseline, per question: `cluster_bootstrap` (the
difference's interval, questions from one source resampled together), `permutation_p` (a paired
sign-flip test) and `holm` (p-values adjusted across the comparisons of one result).
`paired_n` is the test set's size for a difference, from the development set's paired spread.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

NEEDED, USEFUL = 2, 1


def gain(grade: int) -> int:
    return (1 << max(0, int(grade))) - 1


def ndcg(ranking: Sequence[str], judged: Mapping[str, int], k: int = 10) -> float:
    """nDCG@k with gains 2^grade - 1; 0 when nothing relevant was judged for the question."""
    dcg = sum(gain(judged.get(a, 0)) / math.log2(i + 2) for i, a in enumerate(ranking[:k]))
    ideal = sorted((gain(g) for g in judged.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranking: Sequence[str], judged: Mapping[str, int]) -> float:
    """1 / the rank of the first needed artifact, 0 when none is returned."""
    for i, a in enumerate(ranking):
        if judged.get(a, 0) >= NEEDED:
            return 1.0 / (i + 1)
    return 0.0


def recall_at(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> Optional[float]:
    """The share of the needed artifacts in the top k; None when the question has none."""
    needed = {a for a, g in judged.items() if g >= NEEDED}
    if not needed:
        return None
    return len(needed & set(ranking[:k])) / len(needed)


def selection(kept: Iterable[str], judged: Mapping[str, int]) -> Dict[str, object]:
    """Precision, recall and F1 of the kept set against the relevant set (needed or useful), and
    whether a needed artifact is missing from it."""
    kept = set(kept)
    relevant = {a for a, g in judged.items() if g >= USEFUL}
    needed = {a for a, g in judged.items() if g >= NEEDED}
    hit = len(kept & relevant)
    precision = hit / len(kept) if kept else (1.0 if not relevant else 0.0)
    recall = hit / len(relevant) if relevant else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "missing": bool(needed - kept),
            "kept": len(kept)}


def unjudged(ranking: Sequence[str], judged: Mapping[str, int], depth: int = 20) -> int:
    return sum(1 for a in ranking[:depth] if a not in judged)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def cluster_bootstrap(diffs: Sequence[float], clusters: Sequence[str], resamples: int = 10_000,
                      seed: int = 0, level: float = 0.95) -> Tuple[float, float, float]:
    """(mean difference, low, high): the interval from resampling whole clusters (the questions
    of one source together) with replacement, percentile method."""
    groups: Dict[str, List[float]] = {}
    for d, c in zip(diffs, clusters):
        groups.setdefault(c, []).append(d)
    keys = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        pick = [groups[keys[rng.randrange(len(keys))]] for _ in keys]
        flat = [d for g in pick for d in g]
        means.append(_mean(flat))
    means.sort()
    lo = means[int(((1 - level) / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - (1 - level) / 2) * resamples))]
    return _mean(list(diffs)), lo, hi


def permutation_p(diffs: Sequence[float], permutations: int = 10_000, seed: int = 0) -> float:
    """Two-sided p of a paired sign-flip test on the per-question differences."""
    observed = abs(_mean(list(diffs)))
    rng = random.Random(seed)
    at_least = 0
    for _ in range(permutations):
        flipped = [d if rng.random() < 0.5 else -d for d in diffs]
        if abs(_mean(flipped)) >= observed - 1e-12:
            at_least += 1
    return (at_least + 1) / (permutations + 1)


def holm(pvalues: Mapping[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values, monotone, capped at 1."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def paired_n(diffs: Sequence[float], delta: float, alpha_z: float = 1.959964,
             power_z: float = 0.841621, floor: int = 200) -> int:
    """Questions needed to detect a mean paired difference of `delta` (two-sided 5%, 80% power),
    from the development set's per-question differences, and never fewer than `floor`."""
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    n = math.ceil(((alpha_z + power_z) * sd / delta) ** 2) if delta > 0 else floor
    return max(floor, n)
