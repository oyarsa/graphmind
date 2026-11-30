"""RAG-Novelty with its original prompt context, adapted to single-paper scoring.

The original RAG-Novelty (see `paper.baselines.schnovel`) does not show the model the
retrieved papers. For each paper it retrieves the 10 most similar papers (cosine
similarity of `text-embedding-3-small` abstract embeddings) published before it, and
gives the model only their average similarity and average publication date.

Our first adaptation (`rag-novelty` prompt) listed the retrieved papers instead. This
module reproduces the original context for the 1-5 score-prediction setting:

- Retrieval pool: the related papers already collected for each target paper (we do not
  have the original's large per-field corpus), restricted to those published no later
  than the target paper (publication years only, so "before" is "same year or
  earlier").
- Similarity: cosine similarity between `text-embedding-3-small` embeddings of the
  target and related abstracts, as in the original.
- Context: the average similarity and average publication year of the top 10.

`prepare` writes a copy of the evaluation file in which each related paper's `score`
is replaced by that embedding similarity and its `year` is filled from Semantic
Scholar, and each target paper's `year` is set (from its venue when missing). The
`rag-novelty-original` prompt then reads those fields.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import httpx
import numpy as np
import typer
from pydantic import BaseModel, ConfigDict, TypeAdapter

from paper.baselines.schnovel import Provider, embed_texts
from paper.util import dotenv, ensure_envvar, setup_logging
from paper.util.serde import read_file_bytes, write_file_bytes

if TYPE_CHECKING:
    from paper.gpt.model import PaperRelatedSummarised


class _S2Year(BaseModel):
    model_config = ConfigDict(extra="ignore")

    year: int | None = None


_S2_BATCH = TypeAdapter(list[_S2Year | None])

TOP_K = 10
S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
S2_BATCH_SIZE = 500

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
    help="RAG-Novelty with the original prompt context (score prediction).",
)


def original_context(
    paper_year: int | None,
    related: Sequence[PaperRelatedSummarised],
    k: int = TOP_K,
) -> tuple[str, str]:
    """Average similarity and publication year of the top-k earlier related papers.

    Expects `related[i].score` to hold the abstract-embedding cosine similarity (see
    `prepare`).

    Returns:
        Formatted (average similarity, average year) strings, or "unknown" for both if
        no related paper has a known year no later than the target's.
    """
    eligible = [
        r
        for r in related
        if r.year is not None and (paper_year is None or r.year <= paper_year)
    ]
    top = sorted(eligible, key=lambda r: r.score, reverse=True)[:k]
    if not top:
        return "unknown", "unknown"
    avg_sim = sum(r.score for r in top) / len(top)
    avg_year = sum(r.year or 0 for r in top) / len(top)
    return f"{avg_sim:.4f}", f"{avg_year:.1f}"


def venue_year(conference: str | None) -> int | None:
    """Year from a venue string such as 'neurips2023' or 'iclr_2017'."""
    if conference and (m := re.search(r"(19|20)\d{2}", conference)):
        return int(m.group(0))
    return None


def fetch_years(paper_ids: Sequence[str], api_key: str) -> dict[str, int | None]:
    """Publication years from the Semantic Scholar batch endpoint."""
    years: dict[str, int | None] = {}
    with httpx.Client(timeout=60, headers={"x-api-key": api_key}) as client:
        for start in range(0, len(paper_ids), S2_BATCH_SIZE):
            batch = list(paper_ids[start : start + S2_BATCH_SIZE])
            resp = client.post(
                S2_BATCH_URL, params={"fields": "year"}, json={"ids": batch}
            )
            for attempt in range(10):
                if resp.status_code != 429:
                    break
                time.sleep(min(60.0, 2.0 ** (attempt + 1)))
                resp = client.post(
                    S2_BATCH_URL, params={"fields": "year"}, json={"ids": batch}
                )
            resp.raise_for_status()
            time.sleep(1.5)  # S2 keys allow about one request per second
            entries = _S2_BATCH.validate_json(resp.content)
            for pid, entry in zip(batch, entries, strict=True):
                years[pid] = entry.year if entry is not None else None
    return years


def _text(paper: dict[str, Any]) -> str:
    """Abstract to embed, falling back to the title when the abstract is empty."""
    return str(paper.get("abstract") or "").strip() or str(paper["title"])


def _target(item: dict[str, Any]) -> dict[str, Any]:
    return item["item"]["paper"]["paper"]


@app.command(no_args_is_help=True)
def prepare(
    papers_file: Annotated[Path, typer.Option("--papers", help="Evaluation file.")],
    output_file: Annotated[Path, typer.Option("--output", help="Derived file.")],
    model: Annotated[str, typer.Option(help="Embedding model.")] = (
        "text-embedding-3-small"
    ),
) -> None:
    """Fill related-paper years and embedding similarities for the original context."""
    setup_logging()
    dotenv.load_dotenv()
    data: list[dict[str, Any]] = json.loads(read_file_bytes(papers_file))

    related_ids = sorted({
        r["paper_id"] for item in data for r in item["item"]["related"]
    })
    years = fetch_years(related_ids, ensure_envvar("SEMANTIC_SCHOLAR_API_KEY"))

    targets = [_text(_target(item)) for item in data]
    related_abstracts = [_text(r) for item in data for r in item["item"]["related"]]
    vectors = asyncio.run(
        embed_texts(targets + related_abstracts, model, Provider.OPENAI)
    )
    target_vecs = vectors[: len(targets)]
    related_vecs = iter(vectors[len(targets) :])

    n_missing_year = 0
    for item, t_vec in zip(data, target_vecs, strict=True):
        target = _target(item)
        if target.get("year") is None:
            target["year"] = venue_year(target.get("conference"))
        for r in item["item"]["related"]:
            r["score"] = float(np.dot(t_vec, next(related_vecs)))
            r["year"] = years.get(r["paper_id"])
            n_missing_year += r["year"] is None

    write_file_bytes(output_file, json.dumps(data).encode())
    print(
        f"{len(data)} papers, {len(related_ids)} related papers"
        f" ({n_missing_year} related entries without a year) -> {output_file}"
    )


@app.callback()
def main() -> None:
    """RAG-Novelty with the original prompt context."""
