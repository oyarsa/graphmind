"""Inter-reviewer agreement as a ceiling for novelty-score prediction.

For each paper, each reviewer's score is compared with the gold rating computed from
the *other* reviewers using the same rule as the evaluation gold (leave-one-reviewer-
out). This estimates how well a single human reviewer predicts the label that the
models are scored against.

A reviewer's own score uses the same definition as the gold: their recommendation
scaled to 1-4 when the venue provides one, otherwise their originality rating.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict

from paper.peerread.model import PaperReview, scale_recommendation
from paper.stats.significance import Metric, compute_metric
from paper.util.serde import replace_fields

if TYPE_CHECKING:
    from paper import gpt


class ReviewerPair(BaseModel):
    """One reviewer's score and the gold rating from the remaining reviewers."""

    model_config = ConfigDict(frozen=True)

    paper_id: str
    reviewer_score: int
    others_gold: int


def reviewer_score(review: PaperReview) -> int:
    """A single review's score under the gold definition."""
    rec = review.other_ratings.get("recommendation")
    if rec is not None:
        return scale_recommendation(rec)
    return review.rating


def _dedupe(reviews: Sequence[PaperReview]) -> list[PaperReview]:
    """Drop exact duplicate reviews (PeerRead repeats some reviews verbatim)."""
    seen: set[tuple[int, int | None, str]] = set()
    unique: list[PaperReview] = []
    for r in reviews:
        key = (r.rating, r.confidence, r.rationale)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def leave_one_out_pairs(
    papers: Sequence[gpt.PaperWithRelatedSummary],
) -> list[ReviewerPair]:
    """Build (reviewer score, others' gold) pairs for papers with 2+ unique reviews."""
    pairs: list[ReviewerPair] = []
    for item in papers:
        paper = item.paper.paper
        reviews = _dedupe(paper.reviews)
        if len(reviews) < 2:
            continue
        for i, review in enumerate(reviews):
            others = reviews[:i] + reviews[i + 1 :]
            others_paper = replace_fields(paper, reviews=others)
            pairs.append(
                ReviewerPair(
                    paper_id=paper.id,
                    reviewer_score=reviewer_score(review),
                    others_gold=others_paper.rating,
                )
            )
    return pairs


class AgreementSummary(BaseModel):
    """Single-reviewer agreement with the leave-one-out gold."""

    model_config = ConfigDict(frozen=True)

    n_papers: int
    n_pairs: int
    pooled: dict[Metric, float]
    """Metrics over all (reviewer, paper) pairs."""
    single_mean: dict[Metric, float]
    """Mean over draws picking one random reviewer per paper."""
    single_sd: dict[Metric, float]
    """Standard deviation of the metrics across those draws."""


def summarise_agreement(
    pairs: Sequence[ReviewerPair], n_draws: int = 1000, seed: int = 0
) -> AgreementSummary:
    """Compute pooled and one-reviewer-per-paper agreement metrics."""
    metrics = list(Metric)

    def score(subset: Sequence[ReviewerPair]) -> dict[Metric, float]:
        gold = np.asarray([p.others_gold for p in subset], dtype=np.float64)
        pred = np.asarray([p.reviewer_score for p in subset], dtype=np.float64)
        return {m: compute_metric(m, gold, pred) for m in metrics}

    by_paper: dict[str, list[ReviewerPair]] = {}
    for p in pairs:
        by_paper.setdefault(p.paper_id, []).append(p)

    rng = random.Random(seed)
    draws = [
        score([rng.choice(group) for group in by_paper.values()])
        for _ in range(n_draws)
    ]
    return AgreementSummary(
        n_papers=len(by_paper),
        n_pairs=len(pairs),
        pooled=score(pairs),
        single_mean={m: statistics.fmean(d[m] for d in draws) for m in metrics},
        single_sd={m: statistics.stdev(d[m] for d in draws) for m in metrics},
    )
