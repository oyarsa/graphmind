"""Tests for the RAG-Novelty reproduction on SchNovel."""

import math

import numpy as np
import pytest

from paper.baselines.schnovel import parse_answer, retrieval_context


def test_parse_answer_variants() -> None:
    """The original regex handles markdown emphasis and a bare letter."""
    assert parse_answer("... The more novel and impactful paper is **Paper Y**.") == "Y"
    assert parse_answer("The more novel and impactful paper is X") == "X"
    assert parse_answer("the more novel and impactful paper is paper x.") == "X"
    assert parse_answer("No conclusion here.") is None
    assert parse_answer(None) is None


def test_retrieval_context_uses_only_earlier_papers() -> None:
    """Only corpus papers before the cut-off count; top-k by cosine similarity."""
    corpus = np.eye(4, dtype=np.float32)
    timestamps = np.array([0.0, 100.0, 200.0, 300.0])
    query = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)  # matches paper 3 only

    ctx = retrieval_context(query, corpus, timestamps, before=250.0, k=2)
    # Paper 3 (t=300) is excluded; the remaining similarities are all 0.
    assert math.isclose(ctx.avg_similarity, 0.0)

    ctx_all = retrieval_context(query, corpus, timestamps, before=1000.0, k=1)
    assert math.isclose(ctx_all.avg_similarity, 1.0)
    assert ctx_all.avg_date.startswith("1970-01-01 00:05:00")


def test_retrieval_context_needs_earlier_papers() -> None:
    """A cut-off before every corpus paper is an error."""
    corpus = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="No corpus papers"):
        retrieval_context(corpus[0], corpus, np.array([5.0, 6.0]), before=1.0)
