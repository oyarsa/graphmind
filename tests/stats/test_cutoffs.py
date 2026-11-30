"""Tests for mapping continuous scores to ratings."""

from collections import Counter

import pytest

from paper.stats.cutoffs import apply_cutoffs, equal_width_rating, fit_quantile_cutoffs


def test_equal_width_rating() -> None:
    """Equal-width bins on [0, 1], with 1.0 mapped to the top rating."""
    assert [equal_width_rating(s) for s in (0.0, 0.19, 0.2, 0.79, 0.8, 1.0)] == [
        1,
        1,
        2,
        4,
        5,
        5,
    ]


def test_fitted_cutoffs_reproduce_gold_distribution() -> None:
    """With distinct scores, the predicted distribution equals the gold one."""
    scores = [i / 100 for i in range(100)]
    gold = [2] * 40 + [3] * 45 + [4] * 15
    cutoffs = fit_quantile_cutoffs(scores, gold)
    labels = sorted(set(gold))
    predicted = Counter(apply_cutoffs(s, cutoffs, labels) for s in scores)
    assert predicted == Counter(gold)


def test_apply_cutoffs_requires_matching_lengths() -> None:
    """There must be one fewer cut-off than labels."""
    with pytest.raises(ValueError, match="one fewer"):
        apply_cutoffs(0.5, [0.3, 0.6], [1, 2])
