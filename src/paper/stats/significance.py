"""Paired permutation tests on per-paper predictions.

For two methods evaluated on the same papers against the same gold labels, the test
asks whether the difference in a metric is larger than expected if the two methods
were interchangeable. Under the null hypothesis, swapping the two methods' predictions
for any paper leaves the joint distribution unchanged. Each permutation swaps a random
subset of papers and recomputes the metric difference. The p-value is the fraction of
permutations with an absolute difference at least as large as the observed one.

Each method's per-paper prediction is the mean of its valid predictions across runs,
so the test compares the methods' expected outputs rather than single runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy import stats

type FloatArray = npt.NDArray[np.float64]


class Metric(StrEnum):
    """Metrics compared by the tests. Higher is better for correlations only."""

    PEARSON = "pearson"
    SPEARMAN = "spearman"
    MAE = "mae"
    RMSE = "rmse"

    @property
    def higher_is_better(self) -> bool:
        """Whether a larger value of the metric is better."""
        return self in {Metric.PEARSON, Metric.SPEARMAN}


def _pearson_rows(y: FloatArray, preds: FloatArray) -> FloatArray:
    """Pearson correlation between `y` (n,) and each row of `preds` (k, n)."""
    yc = y - y.mean()
    pc = preds - preds.mean(axis=1, keepdims=True)
    denom = np.sqrt((pc**2).sum(axis=1) * (yc**2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray((pc @ yc) / denom, dtype=np.float64)


def _spearman_rows(y: FloatArray, preds: FloatArray) -> FloatArray:
    """Spearman correlation between `y` and each row of `preds` (average ranks)."""
    y_rank = np.asarray(stats.rankdata(y), dtype=np.float64)
    pred_ranks = np.asarray(stats.rankdata(preds, axis=1), dtype=np.float64)
    return _pearson_rows(y_rank, pred_ranks)


def _mae_rows(y: FloatArray, preds: FloatArray) -> FloatArray:
    return np.asarray(np.abs(preds - y).mean(axis=1), dtype=np.float64)


def _rmse_rows(y: FloatArray, preds: FloatArray) -> FloatArray:
    return np.asarray(np.sqrt(((preds - y) ** 2).mean(axis=1)), dtype=np.float64)


METRIC_FUNCTIONS: Mapping[Metric, Callable[[FloatArray, FloatArray], FloatArray]] = {
    Metric.PEARSON: _pearson_rows,
    Metric.SPEARMAN: _spearman_rows,
    Metric.MAE: _mae_rows,
    Metric.RMSE: _rmse_rows,
}


def compute_metric(metric: Metric, gold: FloatArray, pred: FloatArray) -> float:
    """Compute `metric` for a single prediction vector."""
    return float(METRIC_FUNCTIONS[metric](gold, pred[np.newaxis, :])[0])


class PairedResult(BaseModel):
    """Result of a paired permutation test for one metric."""

    model_config = ConfigDict(frozen=True)

    metric: Metric
    n_papers: int
    value_a: float
    value_b: float
    difference: float
    """`value_a - value_b`."""
    p_value: float
    p_holm: float | None = None
    """Holm-adjusted p-value across the family of tests it was corrected with."""

    @property
    def a_better(self) -> bool:
        """Whether method A has the better value of the metric."""
        return (self.difference > 0) == self.metric.higher_is_better


def paired_permutation_test(
    gold: Sequence[float],
    pred_a: Sequence[float],
    pred_b: Sequence[float],
    metrics: Sequence[Metric],
    n_permutations: int = 10_000,
    seed: int = 0,
) -> list[PairedResult]:
    """Two-sided paired permutation test of the difference in each metric.

    All metrics share the same random swaps.

    Args:
        gold: Gold ratings, one per paper.
        pred_a: Method A's predictions, aligned with `gold`.
        pred_b: Method B's predictions, aligned with `gold`.
        metrics: Metrics to test.
        n_permutations: Number of random swap patterns.
        seed: Random seed for the swap patterns.

    Returns:
        One result per metric. The p-value uses the (count + 1) / (n + 1) estimate, so
        it is never zero.
    """
    y = np.asarray(gold, dtype=np.float64)
    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    if not (y.shape == a.shape == b.shape):
        raise ValueError("gold, pred_a and pred_b must have the same length")

    rng = np.random.default_rng(seed)
    swap = rng.random((n_permutations, y.size)) < 0.5
    perm_a = np.where(swap, b, a)
    perm_b = np.where(swap, a, b)

    results: list[PairedResult] = []
    for metric in metrics:
        fn = METRIC_FUNCTIONS[metric]
        value_a = compute_metric(metric, y, a)
        value_b = compute_metric(metric, y, b)
        observed = value_a - value_b
        null = fn(y, perm_a) - fn(y, perm_b)
        extreme = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
        results.append(
            PairedResult(
                metric=metric,
                n_papers=int(y.size),
                value_a=value_a,
                value_b=value_b,
                difference=observed,
                p_value=(extreme + 1) / (n_permutations + 1),
            )
        )
    return results


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted
