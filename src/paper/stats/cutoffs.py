"""Map continuous scores (e.g. NovAScore in [0, 1]) to integer ratings.

The thesis used equal-width bins. Here the cut-offs are instead fitted so that the
predicted rating distribution matches the gold rating distribution (quantile
matching). This uses only the marginal distribution of gold labels, not which paper
has which label, so it does not fit the per-paper outcomes it is evaluated on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np


def equal_width_rating(score: float) -> int:
    """Equal-width bins on [0, 1] to ratings 1-5, as in the thesis."""
    return min(5, int(score * 5) + 1)


def fit_quantile_cutoffs(scores: Sequence[float], gold: Sequence[int]) -> list[float]:
    """Fit cut-offs so predicted ratings follow the gold distribution.

    Args:
        scores: Continuous scores, one per paper. Higher means more novel.
        gold: Gold ratings for the same papers (only their distribution is used).

    Returns:
        Increasing thresholds `t_1..t_{K-1}` for the K distinct gold ratings, sorted
        ascending. A score below `t_1` maps to the lowest rating, and so on.
    """
    if len(scores) != len(gold):
        raise ValueError("scores and gold must have the same length")
    counts = Counter(gold)
    labels = sorted(counts)
    cumulative = np.cumsum([counts[label] for label in labels])[:-1] / len(gold)
    return [float(q) for q in np.quantile(np.asarray(scores), cumulative)]


def apply_cutoffs(score: float, cutoffs: Sequence[float], labels: Sequence[int]) -> int:
    """Map `score` to one of `labels` using ascending `cutoffs`.

    Args:
        score: Continuous score.
        cutoffs: Ascending thresholds, one fewer than `labels`.
        labels: Ratings in ascending order.
    """
    if len(cutoffs) != len(labels) - 1:
        raise ValueError("Need exactly one fewer cut-off than labels")
    for threshold, label in zip(cutoffs, labels, strict=False):
        if score < threshold:
            return label
    return labels[-1]
