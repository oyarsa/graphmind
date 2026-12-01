"""Load per-paper predictions for each evaluated method (a "row" of a results table).

Each method stores its outputs in a different format. This module reads all of them
into a common shape: for each run, a mapping from paper ID to predicted rating, plus
the gold rating each file was scored against.

Generative and classifier SFT outputs have no paper IDs, but they are stored in the
order of the evaluation set, so IDs are assigned from the evaluation set by position.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from paper import gpt
from paper.stats.cutoffs import apply_cutoffs, fit_quantile_cutoffs
from paper.util.serde import load_data, read_file_bytes

VALID_RATINGS = frozenset(range(1, 6))
"""Ratings outside this set are parse failures (stored as 0)."""


class InvalidPolicy(StrEnum):
    """How to treat predictions that failed to parse (stored as 0 or missing)."""

    KEEP = "keep"
    """Score them as stored (missing becomes 0), as the original metric code did. A
    deployed system must output something on failure, so this is the default."""
    EXCLUDE = "exclude"
    """Drop them, so the paper is scored only by that run's valid predictions."""


class _Lenient(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class RowKind(StrEnum):
    """File format of a row's prediction files."""

    PROMPTING = "prompting"
    """`result.json.zst` from `paper gpt eval graph` (and search baselines)."""
    SCIMON = "scimon"
    """`result.json.zst` from the SciMON baseline (fields at `item` level)."""
    NOVASCORE = "novascore"
    """`result.json.zst` from `paper baselines nova evaluate --save`."""
    SFT_GEN = "sft-gen"
    """`predictions.json.zst` list of `{y_true, y_pred}` from generative SFT."""
    SFT_CLS = "sft-cls"
    """`predictions.json.zst` with `true_labels`/`predicted_labels` (classifier SFT)."""

    @property
    def trained_on_gold(self) -> bool:
        """Whether predictions depend on the gold label (so rescoring is unfair)."""
        return self in {RowKind.SFT_GEN, RowKind.SFT_CLS}


class NovaBins(StrEnum):
    """How NovAScore's continuous score is mapped to ratings."""

    FILE = "file"
    """Use the ratings stored in the file (equal-width bins)."""
    FITTED = "fitted"
    """Refit cut-offs to match the reference gold distribution."""


class RowSpec(_Lenient):
    """A table row: a method evaluated on one dataset, possibly over several runs."""

    name: str
    dataset: str
    kind: RowKind
    paths: Annotated[
        Sequence[str], Field(description="Glob patterns relative to the root dir.")
    ]
    bins: Annotated[
        NovaBins,
        Field(description="NovAScore only: rating bins from the file or fitted."),
    ] = NovaBins.FILE
    compare: Annotated[
        bool,
        Field(description="Include in significance tests (false: summary only)."),
    ] = True
    training_gold_matches: Annotated[
        bool,
        Field(
            description="SFT only: the training labels are identical under the"
            " reference gold (checked), so differing test labels can be rescored."
        ),
    ] = False

    @property
    def needs_retraining(self) -> bool:
        """Whether a gold mismatch in this row's files would make rescoring unfair."""
        return self.kind.trained_on_gold and not self.training_gold_matches


class DatasetSpec(_Lenient):
    """Evaluation set for a dataset name used by rows."""

    eval: Annotated[str, Field(description="Evaluation set path relative to root.")]
    limit: Annotated[int | None, Field(description="Use the first N papers.")] = None


class StatsSpec(_Lenient):
    """Full specification file: datasets and rows."""

    datasets: Mapping[str, DatasetSpec]
    rows: Sequence[RowSpec]


def read_spec(path: Path) -> StatsSpec:
    """Read a TOML specification file."""
    return StatsSpec.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


class EvalPaper(_Lenient):
    """A paper from the evaluation set with the gold rating used across rows."""

    id: str
    gold: int


class EvalSet(_Lenient):
    """Evaluation set papers, in file order."""

    papers: Sequence[EvalPaper]
    """Papers used for evaluation (after the dataset's `limit`)."""
    all_ids: Sequence[str]
    """IDs of every paper in the file, in order. Used to assign IDs by position."""

    @property
    def gold(self) -> dict[str, int]:
        """Mapping of paper ID to gold rating."""
        return {p.id: p.gold for p in self.papers}

    @property
    def ids(self) -> list[str]:
        """Paper IDs in evaluation-set order."""
        return [p.id for p in self.papers]


def _load_all_eval_papers(
    root: Path, spec: DatasetSpec
) -> list[gpt.PaperWithRelatedSummary]:
    return list(
        gpt.PromptResult.unwrap(
            load_data(root / spec.eval, gpt.PromptResult[gpt.PaperWithRelatedSummary])
        )
    )


def load_eval_papers(
    root: Path, spec: DatasetSpec
) -> list[gpt.PaperWithRelatedSummary]:
    """Load the evaluation set papers (first `spec.limit` if given)."""
    data = _load_all_eval_papers(root, spec)
    return data[: spec.limit] if spec.limit is not None else data


def load_eval_set(root: Path, spec: DatasetSpec) -> EvalSet:
    """Load the evaluation set and its gold ratings.

    The gold rating is `PeerReadPaper.rating`, the rating used by the prompting
    pipelines: the median-originality review's recommendation scaled to 1-4 when
    available, otherwise its originality rating.
    """
    all_papers = _load_all_eval_papers(root, spec)
    used = all_papers[: spec.limit] if spec.limit is not None else all_papers
    return EvalSet(
        papers=[
            EvalPaper(id=p.paper.paper.id, gold=p.paper.paper.rating) for p in used
        ],
        all_ids=[p.paper.paper.id for p in all_papers],
    )


class RunPredictions(_Lenient):
    """Predictions from one run of a method."""

    path: str
    pred: Mapping[str, int]
    file_gold: Mapping[str, int]
    """Gold rating stored in the file, which may differ from the reference gold."""
    score: Mapping[str, float] | None = None
    """Continuous score (NovAScore only)."""


class RowData(_Lenient):
    """All runs of a row, with predictions keyed by paper ID."""

    spec: RowSpec
    runs: Sequence[RunPredictions]


class _PromptingPaper(_Lenient):
    id: str
    y_true: int
    y_pred: int


class _PromptingItem(_Lenient):
    """Prediction fields are either nested in `paper` or directly on the item."""

    paper: _PromptingPaper | None = None
    id: str | None = None
    y_true: int | None = None
    y_pred: int | None = None

    def flat(self) -> _PromptingPaper:
        """Return the prediction fields regardless of nesting."""
        if self.paper is not None:
            return self.paper
        if self.id is None or self.y_true is None or self.y_pred is None:
            raise ValueError("Item has neither `paper` nor id/y_true/y_pred fields")
        return _PromptingPaper(id=self.id, y_true=self.y_true, y_pred=self.y_pred)


class _PromptingRecord(_Lenient):
    item: _PromptingItem


class _NovaPaperInner(_Lenient):
    id: str


class _NovaPaper(_Lenient):
    paper: _NovaPaperInner


class _NovaRecord(_Lenient):
    paper: _NovaPaper
    novascore: float
    y_true: int
    y_pred: int


class _SftGenRecord(_Lenient):
    y_true: int
    y_pred: int | None = None


class _SftClsFile(_Lenient):
    true_labels: Sequence[int]
    predicted_labels: Sequence[int]


def _load_run(
    path: Path, kind: RowKind, eval_ids: Sequence[str], invalid: InvalidPolicy
) -> RunPredictions:
    raw = read_file_bytes(path)
    pred: dict[str, int] = {}

    def add(pid: str, value: int | None) -> None:
        if value is not None and value in VALID_RATINGS:
            pred[pid] = value
        elif invalid is InvalidPolicy.KEEP:
            pred[pid] = value or 0

    gold: dict[str, int] = {}
    score: dict[str, float] | None = None

    match kind:
        case RowKind.PROMPTING | RowKind.SCIMON:
            for rec in TypeAdapter(list[_PromptingRecord]).validate_json(raw):
                p = rec.item.flat()
                gold[p.id] = p.y_true
                add(p.id, p.y_pred)
        case RowKind.NOVASCORE:
            score = {}
            for rec in TypeAdapter(list[_NovaRecord]).validate_json(raw):
                pid = rec.paper.paper.id
                gold[pid] = rec.y_true
                score[pid] = rec.novascore
                add(pid, rec.y_pred)
        case RowKind.SFT_GEN:
            records = TypeAdapter(list[_SftGenRecord]).validate_json(raw)
            _check_length(path, len(records), len(eval_ids))
            for pid, rec in zip(eval_ids, records, strict=False):
                gold[pid] = rec.y_true
                add(pid, rec.y_pred)
        case RowKind.SFT_CLS:
            cls = _SftClsFile.model_validate_json(raw)
            _check_length(path, len(cls.true_labels), len(eval_ids))
            for pid, y_true, y_pred in zip(
                eval_ids, cls.true_labels, cls.predicted_labels, strict=False
            ):
                gold[pid] = y_true
                add(pid, y_pred)

    return RunPredictions(path=str(path), pred=pred, file_gold=gold, score=score)


def _check_length(path: Path, n_file: int, n_eval: int) -> None:
    if n_file > n_eval:
        raise ValueError(
            f"{path}: {n_file} predictions but the evaluation set has {n_eval} papers."
            " Position-based ID assignment would be wrong."
        )


def resolve_paths(root: Path, patterns: Sequence[str]) -> list[Path]:
    """Expand glob patterns relative to `root`, sorted and de-duplicated."""
    found: set[Path] = set()
    for pattern in patterns:
        found.update(root.glob(pattern))
    return sorted(found)


def load_row(
    root: Path,
    spec: RowSpec,
    eval_set: EvalSet,
    invalid: InvalidPolicy = InvalidPolicy.KEEP,
) -> RowData:
    """Load every run of `spec`, restricted to papers in `eval_set`."""
    paths = resolve_paths(root, spec.paths)
    if not paths:
        raise FileNotFoundError(f"Row {spec.name!r}: no files match {spec.paths}")

    allowed = set(eval_set.ids)
    runs: list[RunPredictions] = []
    for path in paths:
        run = _load_run(path, spec.kind, eval_set.all_ids, invalid)
        runs.append(
            RunPredictions(
                path=run.path,
                pred={k: v for k, v in run.pred.items() if k in allowed},
                file_gold={k: v for k, v in run.file_gold.items() if k in allowed},
                score=(
                    {k: v for k, v in run.score.items() if k in allowed}
                    if run.score is not None
                    else None
                ),
            )
        )
    return RowData(spec=spec, runs=runs)


class GoldCheck(_Lenient):
    """Comparison between a row's stored gold and the reference gold."""

    n_papers: int
    n_mismatched: int

    @property
    def matches(self) -> bool:
        """Whether every paper's stored gold equals the reference gold."""
        return self.n_mismatched == 0


def check_gold(row: RowData, reference: Mapping[str, int]) -> GoldCheck:
    """Count papers whose stored gold differs from `reference`, across all runs."""
    mismatched: set[str] = set()
    papers: set[str] = set()
    for run in row.runs:
        for pid, g in run.file_gold.items():
            papers.add(pid)
            if reference.get(pid) != g:
                mismatched.add(pid)
    return GoldCheck(n_papers=len(papers), n_mismatched=len(mismatched))


def run_predictions(row: RowData, reference: Mapping[str, int]) -> list[dict[str, int]]:
    """Per-run predictions, with NovAScore bins refitted if the row asks for it.

    Fitted cut-offs match the distribution of `reference` gold ratings over the papers
    the run scores.
    """
    if row.spec.kind is not RowKind.NOVASCORE or row.spec.bins is NovaBins.FILE:
        return [dict(run.pred) for run in row.runs]

    out: list[dict[str, int]] = []
    for run in row.runs:
        if run.score is None:
            raise ValueError(f"{run.path}: NovAScore file has no continuous scores")
        ids = [pid for pid in run.score if pid in reference]
        if not ids:
            out.append({})
            continue
        scores = [run.score[pid] for pid in ids]
        gold = [reference[pid] for pid in ids]
        cutoffs = fit_quantile_cutoffs(scores, gold)
        labels = sorted(set(gold))
        out.append({
            pid: apply_cutoffs(s, cutoffs, labels)
            for pid, s in zip(ids, scores, strict=True)
        })
    return out


def mean_predictions(runs: Sequence[Mapping[str, int]]) -> dict[str, float]:
    """Average each paper's valid predictions over runs.

    Papers with no valid prediction in any run are omitted.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for run in runs:
        for pid, p in run.items():
            sums[pid] = sums.get(pid, 0.0) + p
            counts[pid] = counts.get(pid, 0) + 1
    return {pid: sums[pid] / counts[pid] for pid in sums}
