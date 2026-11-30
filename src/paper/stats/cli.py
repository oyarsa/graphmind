"""CLI for statistical analysis of results tables.

Rows (methods) and datasets are declared in a TOML specification file; see
`labs/ch4_stats_rows.toml`. All metrics are computed against a single reference gold
per dataset (`PeerReadPaper.rating` from the evaluation set), so rows stored with a
different gold are rescored. Rows whose predictions depend on the gold (SFT) are
flagged instead, since rescoring them would be unfair.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from paper.stats.agreement import leave_one_out_pairs, summarise_agreement
from paper.stats.data import (
    EvalSet,
    InvalidPolicy,
    RowData,
    StatsSpec,
    check_gold,
    load_eval_papers,
    load_eval_set,
    load_row,
    mean_predictions,
    read_spec,
    run_predictions,
)
from paper.stats.significance import (
    Metric,
    PairedResult,
    compute_metric,
    holm_adjust,
    paired_permutation_test,
)
from paper.stats.tournament import (
    all_head_to_heads,
    bootstrap_ratings,
    load_matches,
    ratings_table,
)

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
    help="Significance tests, cut-off fitting and reviewer agreement.",
)

SpecOption = Annotated[
    Path, typer.Option("--spec", help="TOML file declaring datasets and rows.")
]
RootOption = Annotated[
    Path, typer.Option("--root", help="Directory the spec's paths are relative to.")
]
DatasetOption = Annotated[str, typer.Option("--dataset", help="Dataset name.")]
InvalidOption = Annotated[
    InvalidPolicy,
    typer.Option(
        "--invalid",
        help="Failed predictions: 'keep' scores them as stored (0), as the original"
        " metrics did; 'exclude' drops them.",
    ),
]
OutputOption = Annotated[
    Path | None, typer.Option("--output", help="Write results as JSON to this file.")
]

METRICS = list(Metric)
MIN_SHARED_PAPERS = 10
"""Rows sharing fewer papers with the reference are not tested."""


def _load(
    spec: StatsSpec, root: Path, dataset: str, invalid: InvalidPolicy
) -> tuple[EvalSet, list[RowData]]:
    if dataset not in spec.datasets:
        raise typer.BadParameter(f"Unknown dataset {dataset!r}")
    eval_set = load_eval_set(root, spec.datasets[dataset])
    rows: list[RowData] = []
    for row_spec in spec.rows:
        if row_spec.dataset != dataset:
            continue
        try:
            rows.append(load_row(root, row_spec, eval_set, invalid))
        except FileNotFoundError as e:
            print(f"MISSING: {e}")
    return eval_set, rows


def _aligned(
    gold: Mapping[str, int], pred: Mapping[str, float], ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([gold[i] for i in ids], dtype=np.float64),
        np.asarray([pred[i] for i in ids], dtype=np.float64),
    )


def _fmt(x: float) -> str:
    return f"{x:.3f}"


@app.command(no_args_is_help=True)
def summary(
    spec_path: SpecOption,
    root: RootOption,
    dataset: DatasetOption,
    invalid: InvalidOption = InvalidPolicy.KEEP,
) -> None:
    """Recompute each row's metrics (mean ± sd over runs) against the reference gold.

    Use this to check that the loaded files reproduce the reported numbers, and to see
    which rows were stored with a different gold label.
    """
    eval_set, rows = _load(read_spec(spec_path), root, dataset, invalid)
    gold = eval_set.gold

    print(f"Dataset {dataset}: {len(eval_set.papers)} papers")
    header = "| Row | Runs | n | Gold | " + " | ".join(m.value for m in METRICS) + " |"
    print(header)
    print("|" + "---|" * (4 + len(METRICS)))
    for row in rows:
        check = check_gold(row, gold)
        runs = run_predictions(row, gold)
        if not any(runs):
            print(
                f"| {row.spec.name} | {len(runs)} | 0 | no papers in the evaluation set |"
            )
            continue
        per_metric: dict[Metric, list[float]] = {m: [] for m in METRICS}
        ns: list[int] = []
        for run in runs:
            ids = [i for i in eval_set.ids if i in run]
            if not ids:
                continue
            y, p = _aligned(gold, run, ids)
            ns.append(len(ids))
            for m in METRICS:
                per_metric[m].append(compute_metric(m, y, p))
        cells = [
            _fmt(statistics.fmean(v))
            + (f" ± {_fmt(statistics.stdev(v))}" if len(v) > 1 else "")
            for v in per_metric.values()
        ]
        gold_note = (
            "ok"
            if check.matches
            else f"{check.n_mismatched} differ"
            + (
                " (TRAINED: retrain)"
                if row.spec.kind.trained_on_gold
                else " (rescored)"
            )
        )
        n_str = str(ns[0]) if len(set(ns)) == 1 else f"{min(ns)}-{max(ns)}"
        print(
            f"| {row.spec.name} | {len(runs)} | {n_str} | {gold_note} | "
            + " | ".join(cells)
            + " |"
        )


@app.command(no_args_is_help=True)
def compare(
    spec_path: SpecOption,
    root: RootOption,
    dataset: DatasetOption,
    reference: Annotated[
        str, typer.Option("--reference", help="Row name to compare all others with.")
    ],
    rows_filter: Annotated[
        list[str] | None,
        typer.Option("--row", help="Only compare with these rows (repeatable)."),
    ] = None,
    n_permutations: Annotated[
        int, typer.Option("--permutations", help="Number of permutations.")
    ] = 10_000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    allow_mismatched_sft: Annotated[
        bool,
        typer.Option(
            help="Include SFT rows trained on a different gold (normally skipped)."
        ),
    ] = False,
    invalid: InvalidOption = InvalidPolicy.KEEP,
    output: OutputOption = None,
) -> None:
    """Paired permutation tests of the reference row against every other row.

    Each row's per-paper prediction is its mean over runs. Tests use the papers both
    rows predicted. p-values are Holm-adjusted per metric across the compared rows.
    """
    eval_set, rows = _load(read_spec(spec_path), root, dataset, invalid)
    gold = eval_set.gold
    by_name = {r.spec.name: r for r in rows}
    if reference not in by_name:
        raise typer.BadParameter(f"Unknown reference row {reference!r}")

    ref_mean = mean_predictions(run_predictions(by_name[reference], gold))
    others = [
        r
        for r in rows
        if r.spec.name != reference
        and r.spec.compare
        and (not rows_filter or r.spec.name in rows_filter)
    ]

    results: dict[str, list[PairedResult]] = {}
    skipped: dict[str, str] = {}
    for row in others:
        check = check_gold(row, gold)
        if (
            row.spec.kind.trained_on_gold
            and not check.matches
            and not allow_mismatched_sft
        ):
            skipped[row.spec.name] = (
                f"trained on a different gold ({check.n_mismatched} papers differ)"
            )
            continue
        other_mean = mean_predictions(run_predictions(row, gold))
        ids = [i for i in eval_set.ids if i in ref_mean and i in other_mean]
        if len(ids) < MIN_SHARED_PAPERS:
            skipped[row.spec.name] = f"only {len(ids)} papers shared with the reference"
            continue
        y = [float(gold[i]) for i in ids]
        results[row.spec.name] = paired_permutation_test(
            y,
            [ref_mean[i] for i in ids],
            [other_mean[i] for i in ids],
            METRICS,
            n_permutations=n_permutations,
            seed=seed,
        )

    # Holm correction per metric across the compared rows.
    names = list(results)
    for m_idx, _metric in enumerate(METRICS):
        adjusted = holm_adjust([results[n][m_idx].p_value for n in names])
        for name, p_holm in zip(names, adjusted, strict=True):
            results[name][m_idx] = results[name][m_idx].model_copy(
                update={"p_holm": p_holm}
            )

    print(f"Reference: {reference} ({dataset}); {n_permutations} permutations")
    print("| Row | n | " + " | ".join(f"{m.value} (Δ, p_holm)" for m in METRICS) + " |")
    print("|" + "---|" * (2 + len(METRICS)))
    for name in names:
        res = results[name]
        cells = [
            f"{_fmt(r.value_b)} ({r.difference:+.3f}, {r.p_holm:.4f})"
            + ("*" if (r.p_holm or 1) < 0.05 else "")
            for r in res
        ]
        print(f"| {name} | {res[0].n_papers} | " + " | ".join(cells) + " |")
    if names:
        ref_values = {r.metric.value: round(r.value_a, 3) for r in results[names[0]]}
        print(f"\nReference values: {ref_values}")
    print("Δ = reference - row; * = Holm-adjusted p < 0.05.")
    for name, reason in skipped.items():
        print(f"SKIPPED {name}: {reason}")

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": dataset,
            "reference": reference,
            "n_permutations": n_permutations,
            "seed": seed,
            "invalid": invalid.value,
            "results": {
                n: [r.model_dump(mode="json") for r in res]
                for n, res in results.items()
            },
            "skipped": skipped,
        }
        output.write_text(json.dumps(payload, indent=2) + "\n")


def _fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


@app.command(no_args_is_help=True)
def pvalues(
    spec_path: SpecOption,
    results_file: Annotated[
        Path, typer.Option("--results", help="JSON written by `compare --output`.")
    ],
    latex: Annotated[bool, typer.Option(help="Print a LaTeX tabular too.")] = False,
) -> None:
    """Table of raw paired-permutation p-values against the reference row.

    Rows follow the spec order (the results table order); one column per metric. Rows
    that were skipped or not compared are left out.
    """
    payload = json.loads(results_file.read_text())
    dataset: str = payload["dataset"]
    results: dict[str, list[dict[str, object]]] = payload["results"]
    order = [
        r.name
        for r in read_spec(spec_path).rows
        if r.dataset == dataset and r.name in results
    ]

    def cells(name: str) -> list[str]:
        by_metric = {str(r["metric"]): r for r in results[name]}
        out: list[str] = []
        for m in METRICS:
            r = by_metric[m.value]
            diff = float(str(r["difference"]))
            ref_better = (diff > 0) == m.higher_is_better
            mark = "" if ref_better or diff == 0 else "†"
            out.append(_fmt_p(float(str(r["p_value"]))) + mark)
        return out

    print(f"p-values vs {payload['reference']} ({dataset}, paired permutation test,")
    print(f"{payload['n_permutations']} permutations, uncorrected;")
    print("† = the reference is worse than this row on that metric)\n")
    print("| Model | " + " | ".join(m.value for m in METRICS) + " |")
    print("|" + "---|" * (1 + len(METRICS)))
    for name in order:
        print(f"| {name} | " + " | ".join(cells(name)) + " |")

    if latex:
        print("\n\\begin{tabular}{l" + "r" * len(METRICS) + "}")
        print("\\toprule")
        print("Model & " + " & ".join(m.value.capitalize() for m in METRICS) + " \\\\")
        print("\\midrule")
        for name in order:
            row = " & ".join(
                c.replace("<", "$<$").replace("†", "$^\\dagger$") for c in cells(name)
            )
            print(f"{name} & {row} \\\\")
        print("\\bottomrule")
        print("\\end{tabular}")


@app.command(no_args_is_help=True)
def agreement(
    spec_path: SpecOption,
    root: RootOption,
    dataset: DatasetOption,
    n_draws: Annotated[int, typer.Option(help="Random one-reviewer draws.")] = 1000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    output: OutputOption = None,
) -> None:
    """Leave-one-reviewer-out agreement: a ceiling for single-score prediction."""
    spec = read_spec(spec_path)
    if dataset not in spec.datasets:
        raise typer.BadParameter(f"Unknown dataset {dataset!r}")
    papers = load_eval_papers(root, spec.datasets[dataset])
    pairs = leave_one_out_pairs(papers)
    result = summarise_agreement(pairs, n_draws=n_draws, seed=seed)

    print(
        f"Dataset {dataset}: {result.n_papers} papers with 2+ unique reviews,"
        f" {result.n_pairs} reviewer-paper pairs"
    )
    print("| Estimate | " + " | ".join(m.value for m in METRICS) + " |")
    print("|" + "---|" * (1 + len(METRICS)))
    print(
        "| Pooled pairs | " + " | ".join(_fmt(result.pooled[m]) for m in METRICS) + " |"
    )
    print(
        "| One reviewer per paper | "
        + " | ".join(
            f"{_fmt(result.single_mean[m])} ± {_fmt(result.single_sd[m])}"
            for m in METRICS
        )
        + " |"
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result.model_dump_json(indent=2) + "\n")


@app.command(no_args_is_help=True)
def tournament(
    raw_file: Annotated[
        Path, typer.Option("--raw", help="raw_comparisons.json(.zst) of a tournament.")
    ],
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples.")] = 1000,
    output: OutputOption = None,
) -> None:
    """Head-to-head permutation tests and bootstrap rating intervals."""
    players, metrics, matches = load_matches(raw_file)
    tests = all_head_to_heads(players, metrics, matches)
    intervals = {
        m: bootstrap_ratings(players, matches, m, n_boot=n_boot) for m in metrics
    }

    print("Ratings (1500 + 400 log10 strength), converged MLE, 95% bootstrap CI:\n")
    print(ratings_table(players, metrics, intervals))
    print("\nHead-to-head (win rate of the first player; two-sided sign-flip test):\n")
    print("| Metric | Pair | Papers | Win rate | p |")
    print("|---|---|---|---|---|")
    for t in tests:
        p_str = "<0.001" if t.p_value < 0.001 else f"{t.p_value:.3f}"
        print(
            f"| {t.metric} | {t.a} vs {t.b} | {t.n_papers} | {t.win_rate:.3f} | {p_str} |"
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "intervals": {
                m: {p: list(v) for p, v in iv.items()} for m, iv in intervals.items()
            },
            "head_to_head": [t.model_dump() for t in tests],
        }
        output.write_text(json.dumps(payload, indent=2) + "\n")


@app.callback()
def main() -> None:
    """Statistical analysis of results tables."""
