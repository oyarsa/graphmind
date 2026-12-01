"""Tests for loading per-paper predictions from the different result formats."""

import json
from pathlib import Path

from paper.stats.data import (
    EvalPaper,
    EvalSet,
    InvalidPolicy,
    RowKind,
    RowSpec,
    check_gold,
    load_row,
    mean_predictions,
)


def _eval_set() -> EvalSet:
    papers = [EvalPaper(id=pid, gold=g) for pid, g in (("a", 1), ("b", 2), ("c", 3))]
    return EvalSet(papers=papers, all_ids=["a", "b", "c", "z"])


def _row(tmp_path: Path, kind: RowKind, data: object) -> RowSpec:
    (tmp_path / "result.json").write_text(json.dumps(data))
    return RowSpec(name="row", dataset="d", kind=kind, paths=["result.json"])


def test_prompting_nested_and_flat_items(tmp_path: Path) -> None:
    """Fields may sit under `item.paper` or directly on `item`; 0 is a parse failure."""
    data = [
        {"item": {"paper": {"id": "a", "y_true": 1, "y_pred": 2}}},
        {"item": {"id": "b", "y_true": 2, "y_pred": 0}},
        {"item": {"id": "x", "y_true": 2, "y_pred": 2}},
    ]
    spec = _row(tmp_path, RowKind.PROMPTING, data)
    run = load_row(tmp_path, spec, _eval_set()).runs[0]
    assert run.pred == {"a": 2, "b": 0}  # failures kept as stored by default
    assert run.file_gold == {"a": 1, "b": 2}

    excluded = load_row(tmp_path, spec, _eval_set(), InvalidPolicy.EXCLUDE)
    assert excluded.runs[0].pred == {"a": 2}


def test_sft_gen_assigns_ids_by_position(tmp_path: Path) -> None:
    """SFT outputs have no IDs and follow the full evaluation-file order."""
    data = [{"y_true": 1, "y_pred": 1}, {"y_true": 9, "y_pred": 3}, {"y_true": 3}]
    spec = _row(tmp_path, RowKind.SFT_GEN, data)
    row = load_row(tmp_path, spec, _eval_set(), InvalidPolicy.EXCLUDE)
    assert row.runs[0].pred == {"a": 1, "b": 3}
    kept = load_row(tmp_path, spec, _eval_set())
    assert kept.runs[0].pred == {"a": 1, "b": 3, "c": 0}
    check = check_gold(row, _eval_set().gold)
    assert check.n_mismatched == 1
    assert not check.matches


def test_mean_predictions_ignores_missing_runs() -> None:
    """A paper's mean uses only the runs that predicted it."""
    assert mean_predictions([{"a": 1, "b": 4}, {"a": 3}]) == {"a": 2.0, "b": 4.0}


def test_needs_retraining_only_for_unverified_sft_rows() -> None:
    sft = RowSpec(name="sft", dataset="d", kind=RowKind.SFT_GEN, paths=["p"])
    verified = sft.model_copy(update={"training_gold_matches": True})
    prompting = RowSpec(name="gpt", dataset="d", kind=RowKind.PROMPTING, paths=["p"])

    assert sft.needs_retraining
    assert not verified.needs_retraining
    assert not prompting.needs_retraining
