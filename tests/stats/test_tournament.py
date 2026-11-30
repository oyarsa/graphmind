"""Tests for tournament significance and rating fits."""

import math

from paper.stats.tournament import Match, fit_bradley_terry, head_to_head, to_rating


def _matches(paper: str, metric: str, a_wins: int, b_wins: int) -> list[Match]:
    return [Match(paper=paper, metric=metric, winner="A", loser="B")] * a_wins + [
        Match(paper=paper, metric=metric, winner="B", loser="A")
    ] * b_wins


def test_bradley_terry_equal_records_give_equal_ratings() -> None:
    """Balanced records fit to strength 1 (rating 1500) for every player."""
    matches = [m for i in range(10) for m in _matches(f"p{i}", "m", 1, 1)]
    fit = fit_bradley_terry(["A", "B"], matches)
    assert math.isclose(fit["A"], 1.0, rel_tol=1e-6)
    assert math.isclose(to_rating(fit["B"]), 1500.0, rel_tol=1e-6)


def test_bradley_terry_two_players_matches_win_odds() -> None:
    """With two players, the strength ratio equals the win ratio."""
    matches = [m for i in range(10) for m in _matches(f"p{i}", "m", 3, 1)]
    fit = fit_bradley_terry(["A", "B"], matches)
    assert math.isclose(fit["A"] / fit["B"], 3.0, rel_tol=1e-6)


def test_head_to_head_detects_dominance_and_balance() -> None:
    """A player winning every paper is significant; a split record is not."""
    dominant = [m for i in range(30) for m in _matches(f"p{i}", "m", 2, 0)]
    result = head_to_head(dominant, "m", "A", "B", n_permutations=2000)
    assert result.win_rate == 1.0
    assert result.p_value < 0.01

    split = [m for i in range(30) for m in _matches(f"p{i}", "m", 1, 1)]
    assert head_to_head(split, "m", "A", "B", n_permutations=2000).p_value > 0.9
