"""Tests for the NovAScore reproduction on TAP-DLND."""

import math

from paper.baselines.novascore_tapdlnd import _label, novascore


def test_label_parsing_handles_case_and_garbled_values() -> None:
    """Labels are case-insensitive; garbled release labels are dropped."""
    assert _label('<feature DLA="Novel" />') == 1
    assert _label('<feature DLA="non-novel" />') == 0
    assert _label('<feature DLA="NovNon-Novelel" />') is None
    assert _label("<document/>") is None


def test_novascore_tapdlnd_weights_are_uniform() -> None:
    """With alpha=0 and gamma=1 every ACU has weight 1: the novel fraction."""
    novel = [True, False, True, True]
    salient = [True, True, False, False]
    assert math.isclose(novascore(novel, salient), 0.75)


def test_novascore_downweights_non_salient_acus() -> None:
    """With alpha=1, gamma=0.7 (the APWSJ setting) non-salient ACUs count less."""
    novel = [True, True]
    salient = [True, False]
    # salience ratio 0.5 -> w_ns = min(1, 1 * 0 ** 3 + 0.7) = 0.7
    assert math.isclose(novascore(novel, salient, alpha=1.0, gamma=0.7), 0.85)
    assert novascore([], []) == 0.0
