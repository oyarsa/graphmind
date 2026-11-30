"""Significance and uncertainty for the pairwise rationale tournament.

Works on the raw comparisons saved by `gpt eval rationale-tournament run`
(`raw_comparisons.json.zst`): for each paper, metric and ordered pair of players, the
judge's choice of A or B.

- Head-to-head test: for players X and Y and one metric, each paper gets X's share of
  wins over the comparisons between X and Y (both presentation orders): 1, 0.5 or 0. The
  test asks whether the mean share differs from 0.5, with a sign-flip permutation test
  over papers (two-sided). Grouping by paper keeps the two orders of a paper together.
- Bootstrap: resample papers with replacement and refit Bradley-Terry each time, giving
  95% intervals for each player's rating (1500 + 400 log10 of the strength, strengths
  normalised to mean 1, as in the thesis table).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from paper.util.serde import read_file_bytes

BT_ITERATIONS = 1000
BT_TOLERANCE = 1e-10


class _Lenient(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class _Result(_Lenient):
    winner: str


class _PaperInner(_Lenient):
    title: str


class _Paper(_Lenient):
    paper: _PaperInner


class _ComparisonItem(_Lenient):
    item_a: str
    item_b: str
    metric: str
    paper: _Paper
    result: _Result


class _Comparison(_Lenient):
    item: _ComparisonItem


class _RawFile(_Lenient):
    item_names: list[str]
    metrics: list[str]
    comparisons: list[_Comparison]


class Match(BaseModel):
    """One judged comparison: who won, on which paper and metric."""

    model_config = ConfigDict(frozen=True)

    paper: str
    metric: str
    winner: str
    loser: str


def load_matches(path: Path) -> tuple[list[str], list[str], list[Match]]:
    """Players, metrics and matches from a `raw_comparisons` file."""
    raw = _RawFile.model_validate_json(read_file_bytes(path))
    matches: list[Match] = []
    for c in raw.comparisons:
        it = c.item
        a_won = it.result.winner.strip().upper() == "A"
        matches.append(
            Match(
                paper=it.paper.paper.title,
                metric=it.metric,
                winner=it.item_a if a_won else it.item_b,
                loser=it.item_b if a_won else it.item_a,
            )
        )
    return raw.item_names, raw.metrics, matches


def fit_bradley_terry(
    players: Sequence[str], matches: Sequence[Match]
) -> dict[str, float]:
    """Maximum-likelihood Bradley-Terry strengths (MM algorithm), normalised to mean 1."""
    wins: dict[str, float] = defaultdict(float)
    games: dict[tuple[str, str], float] = defaultdict(float)
    for m in matches:
        wins[m.winner] += 1
        games[m.winner, m.loser] += 1
        games[m.loser, m.winner] += 1

    strength = dict.fromkeys(players, 1.0)
    for _ in range(BT_ITERATIONS):
        new: dict[str, float] = {}
        for p in players:
            denom = sum(
                games[p, q] / (strength[p] + strength[q])
                for q in players
                if q != p and games[p, q]
            )
            new[p] = max(wins[p], 1e-9) / denom if denom else strength[p]
        scale = len(players) / sum(new.values())
        new = {p: s * scale for p, s in new.items()}
        done = max(abs(new[p] - strength[p]) for p in players) < BT_TOLERANCE
        strength = new
        if done:
            break
    return strength


def to_rating(strength: float) -> float:
    """The thesis rating scale: 1500 + 400 log10(strength)."""
    return 1500 + 400 * math.log10(strength)


class HeadToHead(BaseModel):
    """Head-to-head result of player `a` against player `b` on one metric."""

    model_config = ConfigDict(frozen=True)

    metric: str
    a: str
    b: str
    n_papers: int
    win_rate: float
    """Mean over papers of a's share of wins against b."""
    p_value: float


def head_to_head(
    matches: Sequence[Match],
    metric: str,
    a: str,
    b: str,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> HeadToHead:
    """Sign-flip permutation test of a's per-paper win share against 0.5."""
    share: dict[str, list[float]] = defaultdict(list)
    for m in matches:
        if m.metric != metric or {m.winner, m.loser} != {a, b}:
            continue
        share[m.paper].append(1.0 if m.winner == a else 0.0)
    centred = np.asarray([np.mean(v) - 0.5 for v in share.values()], dtype=np.float64)
    observed = float(centred.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_permutations, centred.size))
    null = (signs * centred).mean(axis=1)
    extreme = int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
    return HeadToHead(
        metric=metric,
        a=a,
        b=b,
        n_papers=int(centred.size),
        win_rate=observed + 0.5,
        p_value=(extreme + 1) / (n_permutations + 1),
    )


def bootstrap_ratings(
    players: Sequence[str],
    matches: Sequence[Match],
    metric: str,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Point estimate and 95% bootstrap interval of each player's rating for `metric`."""
    by_paper: dict[str, list[Match]] = defaultdict(list)
    for m in matches:
        if m.metric == metric:
            by_paper[m.paper].append(m)
    papers = list(by_paper)
    point = fit_bradley_terry(players, [m for p in papers for m in by_paper[p]])

    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        chosen = rng.choice(len(papers), size=len(papers), replace=True)
        fit = fit_bradley_terry(
            players, [m for i in chosen for m in by_paper[papers[int(i)]]]
        )
        for p in players:
            samples[p].append(to_rating(fit[p]))
    return {
        p: (
            to_rating(point[p]),
            float(np.percentile(samples[p], 2.5)),
            float(np.percentile(samples[p], 97.5)),
        )
        for p in players
    }


def all_head_to_heads(
    players: Sequence[str], metrics: Sequence[str], matches: Sequence[Match]
) -> list[HeadToHead]:
    """Head-to-head tests for every metric and unordered pair of players."""
    return [
        head_to_head(matches, metric, a, b)
        for metric in metrics
        for a, b in combinations(players, 2)
    ]


def ratings_table(
    players: Sequence[str],
    metrics: Sequence[str],
    intervals: Mapping[str, Mapping[str, tuple[float, float, float]]],
) -> str:
    """Markdown table of ratings with 95% intervals, players as rows."""
    lines = ["| Model | " + " | ".join(m.capitalize() for m in metrics) + " |"]
    lines.append("|" + "---|" * (1 + len(metrics)))
    for p in players:
        cells = [
            f"{intervals[m][p][0]:.0f} [{intervals[m][p][1]:.0f}, {intervals[m][p][2]:.0f}]"
            for m in metrics
        ]
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
