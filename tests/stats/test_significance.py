"""Tests for paired permutation tests and Holm correction."""

import math

import numpy as np
import pytest

from paper.stats.significance import (
    Metric,
    compute_metric,
    holm_adjust,
    paired_permutation_test,
)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def test_compute_metric_matches_definitions() -> None:
    """Metrics agree with their textbook definitions on a small example."""
    gold = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.0, 3.0, 3.0, 5.0])
    assert _close(compute_metric(Metric.MAE, gold, pred), 0.5)
    assert _close(compute_metric(Metric.RMSE, gold, pred), math.sqrt(0.5))
    expected = float(np.corrcoef(gold, pred)[0, 1])
    assert _close(compute_metric(Metric.PEARSON, gold, pred), expected)
    assert _close(compute_metric(Metric.SPEARMAN, gold, gold), 1.0)


def test_identical_predictions_are_not_significant() -> None:
    """Swapping identical predictions never changes the metric, so p = 1."""
    rng = np.random.default_rng(1)
    gold = rng.integers(1, 6, 50).astype(float).tolist()
    pred = rng.integers(1, 6, 50).astype(float).tolist()
    for result in paired_permutation_test(gold, pred, pred, list(Metric), 500):
        assert _close(result.difference, 0.0)
        assert _close(result.p_value, 1.0)


def test_clearly_better_method_is_significant() -> None:
    """A near-perfect method beats random predictions with a small p-value."""
    rng = np.random.default_rng(2)
    gold = rng.integers(1, 6, 80).astype(float)
    good = (gold + rng.normal(0, 0.3, 80)).tolist()
    bad = rng.integers(1, 6, 80).astype(float).tolist()
    results = paired_permutation_test(gold.tolist(), good, bad, list(Metric), 2000)
    for result in results:
        assert result.p_value < 0.01
        assert result.a_better


def test_permutation_test_rejects_mismatched_lengths() -> None:
    """Inputs must be aligned."""
    with pytest.raises(ValueError, match="same length"):
        paired_permutation_test([1.0, 2.0], [1.0], [2.0, 3.0], [Metric.MAE])


def test_holm_adjust() -> None:
    """Holm multiplies sorted p-values by m, m-1, ... and keeps them monotone."""
    for got, want in zip(
        holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], strict=True
    ):
        assert _close(got, want)
    assert holm_adjust([0.5, 0.9]) == [1.0, 1.0]
