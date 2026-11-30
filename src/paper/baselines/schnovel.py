"""Reproduce RAG-Novelty (Lin, Peng & Fang, AISD@NAACL 2025) on SchNovel.

This follows the original code (github.com/ethannlin/SchNovel, `rag-novelty/`):

- Task: given two arXiv papers (title + abstract) from the same field, published a gap
  of 2-10 years apart, decide which is more novel. The newer paper is the gold answer.
  Each pair is asked twice, with the papers in both orders.
- Retrieval: for each paper, the 10 corpus papers most similar to its abstract
  (cosine similarity of `text-embedding-3-small` embeddings) among those published
  before the newer paper of the pair. The prompt receives only the average similarity
  and the average publication date of those 10 papers, not their content.
- Prompt: the original system prompt and user message, verbatim.
- Answer: parsed with the original regex for "The more novel and impactful paper is
  Paper X/Y".

Differences from the original, by necessity:

- The original builds a Chroma (HNSW) index; we use exact cosine search with numpy.
- The released index builder stores `published_date` but filters on `unix_timestamp`,
  so it cannot have produced the original index as written. We use the
  `unix_timestamp` field of the released corpus files.
- The original queries the OpenAI Batch API with the default temperature (1.0); we use
  the regular API with temperature 1.0.
- Unparsable answers are counted as wrong instead of being labelled by hand.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import numpy.typing as npt
import typer
from openai import AsyncAzureOpenAI, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, ConfigDict, TypeAdapter
from tqdm import tqdm

from paper.gpt.clients.openai import OpenAIClient
from paper.util import dotenv, setup_logging

FIELDS = ("cs", "math", "physics", "qbio", "qfin", "stat")
TOP_K = 10

SYSTEM_PROMPT = """You are an advanced language model tasked with determining the novelty of research papers in 2024. Your goal is to evaluate and compare the novelty of two research papers based on their titles and abstracts. The order in which the papers are presented is random and should not influence your evaluation.

Step 1: Independent Evaluation

Analyze each research paper’s title and abstract independently. Treat each paper as if it is the only one under review at that moment.
Retrieve similar abstracts from a vector database based on the provided abstracts.
Contextual Date Analysis: Average the published dates of the retrieved documents. Use this average date as additional context for your evaluation.
Consider that papers with an average date that is later or more recent in time are generally more novel.
Consider the following aspects for each paper:
Novelty of Methodology: Are the methods used new and innovative?
Surprisingness of Findings: Are the findings unexpected or counterintuitive?
Impact on Existing Knowledge: How does the research challenge or expand current scientific understanding?
Potential for Future Research: Does the paper open up new directions for research?
Relevance to 2024 Scientific Understanding: How well does the paper align with or push the boundaries of current trends?
Step 2: Quantitative Assessment

Assign a score from 1-10 to each research paper for its novelty, with 10 being the most novel. This score should be based on the content of the title and abstract, as well as the contextual information from the average published dates.
Provide a brief justification for the score, using specific quotes and context.
Step 3: Final Comparison

After independently scoring each paper, compare the scores.
Determine which paper exhibits greater novelty based on the higher score, and conclude with: "The more novel and impactful paper is [Paper X or Paper Y].
Important: The order of presentation is random and should not influence your decision. Evaluate each paper strictly on its content and merit, incorporating the additional context from the vector database as described."""  # noqa: RUF001

ANSWER_PATTERN = re.compile(
    r"The more novel and impactful paper is[\s\*\.\,]*(?:Paper\s*)?([XY])[\s\*\.\,]*",
    re.IGNORECASE,
)

type FloatMatrix = npt.NDArray[np.float32]

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
    help="Reproduce RAG-Novelty on the SchNovel benchmark.",
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class SchPaper(_Model):
    """A SchNovel paper (pair member or retrieval corpus entry)."""

    id: str
    title: str
    abstract: str
    unix_timestamp: float


class SchPair(_Model):
    """A SchNovel pair. The newer paper is the more novel one by construction."""

    paper1: SchPaper
    paper2: SchPaper


class SampledPair(_Model):
    """A pair selected for evaluation, with its position in the benchmark."""

    field: str
    year: str
    gap: str
    index: int
    pair: SchPair

    @property
    def newer(self) -> SchPaper:
        """The paper published later (the gold answer)."""
        p1, p2 = self.pair.paper1, self.pair.paper2
        return p1 if p1.unix_timestamp > p2.unix_timestamp else p2


class Context(_Model):
    """Retrieval context given to the model for one paper."""

    avg_similarity: float
    avg_date: str


class Answer(_Model):
    """One query (pair in one order) and the model's answer."""

    field: str
    year: str
    gap: str
    index: int
    order: int
    """0: paper1 is X; 1: paper2 is X."""
    x_id: str
    y_id: str
    gold: str
    """'X' or 'Y': which presented paper is newer."""
    answer: str | None
    response: str | None
    cost: float

    @property
    def correct(self) -> bool:
        """Whether the parsed answer is the newer paper."""
        return self.answer == self.gold


class Provider(StrEnum):
    """Embedding API provider."""

    OPENAI = "openai"
    AZURE = "azure"


def load_pairs(data_dir: Path, field: str) -> dict[str, dict[str, list[SchPair]]]:
    """Load `{start year: {gap: [pairs]}}` for a field."""
    raw = json.loads((data_dir / f"{field}_dataset.json").read_text())["data"]
    adapter = TypeAdapter(list[SchPair])
    return {
        year: {gap: adapter.validate_python(pairs) for gap, pairs in gaps.items()}
        for year, gaps in raw.items()
    }


def sample_pairs(
    data_dir: Path, field: str, per_cell: int, seed: int
) -> list[SampledPair]:
    """Sample `per_cell` pairs from every (start year, gap) cell of a field."""
    rng = random.Random(f"{seed}-{field}")
    sampled: list[SampledPair] = []
    for year, gaps in sorted(load_pairs(data_dir, field).items()):
        for gap, pairs in sorted(gaps.items(), key=lambda kv: int(kv[0])):
            indices = sorted(rng.sample(range(len(pairs)), min(per_cell, len(pairs))))
            sampled.extend(
                SampledPair(field=field, year=year, gap=gap, index=i, pair=pairs[i])
                for i in indices
            )
    return sampled


def load_corpus(data_dir: Path, field: str) -> list[SchPaper]:
    """Load the retrieval corpus of a field."""
    path = data_dir / "vector-db-data" / f"{field}_rag_data.jsonl"
    with path.open() as f:
        return [SchPaper.model_validate_json(line) for line in f if line.strip()]


def _embedding_client(provider: Provider) -> AsyncOpenAI:
    dotenv.load_dotenv()
    match provider:
        case Provider.AZURE:
            return AsyncAzureOpenAI(
                azure_endpoint=os.environ["AZURE_BASE_URL"],
                api_key=os.environ["AZURE_API_KEY"],
                api_version="2024-12-01-preview",
            )
        case Provider.OPENAI:
            return AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])


async def embed_texts(
    texts: Sequence[str], model: str, provider: Provider, batch_size: int = 256
) -> FloatMatrix:
    """Embed `texts` and L2-normalise the vectors."""
    client = _embedding_client(provider)
    sem = asyncio.Semaphore(2)

    async def one(batch: Sequence[str]) -> list[list[float]]:
        async with sem:
            for attempt in range(8):
                try:
                    resp = await client.embeddings.create(
                        model=model, input=list(batch)
                    )
                    return [d.embedding for d in resp.data]
                except RateLimitError:
                    await asyncio.sleep(min(60.0, 2.0 ** (attempt + 1)))
            raise RuntimeError("Embedding request kept hitting the rate limit")

    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    results = await asyncio.gather(*(one(b) for b in batches))
    await client.close()
    matrix = np.asarray([v for r in results for v in r], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


class EmbeddingIndex(_Model):
    """Paths to a field's saved corpus and query embeddings."""

    path: Path

    def save(
        self, ids: Sequence[str], timestamps: Sequence[float], vectors: FloatMatrix
    ) -> None:
        """Save embeddings with their paper IDs and timestamps."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.path,
            ids=np.asarray(ids),
            timestamps=np.asarray(timestamps, dtype=np.float64),
            vectors=vectors,
        )

    def load(self) -> tuple[list[str], npt.NDArray[np.float64], FloatMatrix]:
        """Load IDs, timestamps and vectors."""
        with np.load(self.path) as f:
            return (
                [str(x) for x in f["ids"]],
                np.asarray(f["timestamps"], dtype=np.float64),
                np.asarray(f["vectors"], dtype=np.float32),
            )


def retrieval_context(
    query: npt.NDArray[np.float32],
    corpus: FloatMatrix,
    corpus_ts: npt.NDArray[np.float64],
    before: float,
    k: int = TOP_K,
) -> Context:
    """Average similarity and date of the top-k corpus papers published before `before`."""
    mask = corpus_ts < before
    if not mask.any():
        raise ValueError("No corpus papers before the cut-off date")
    sims = corpus[mask] @ query
    ts = corpus_ts[mask]
    top = np.argsort(-sims)[:k]
    avg_ts = float(ts[top].mean())
    return Context(
        avg_similarity=float(sims[top].mean()),
        avg_date=str(datetime.fromtimestamp(avg_ts, tz=UTC).replace(tzinfo=None)),
    )


def user_prompt(x: SchPaper, cx: Context, y: SchPaper, cy: Context) -> str:
    """The original user message, with paper X and paper Y."""
    return (
        f"Paper X Average Cosine Similarity (higher is better): {cx.avg_similarity}\n"
        f"Paper X Average Contextual Date (more recent is better): {cx.avg_date}\n"
        f"Paper Y Average Cosine Similarity (higher is better): {cy.avg_similarity}\n"
        f"Paper Y Average Contextual Date (more recent is better): {cy.avg_date}\n"
        f"Paper X Title: {x.title}\n"
        f"Paper X Abstract: {x.abstract}\n"
        f"Paper Y Title: {y.title}\n"
        f"Paper Y Abstract: {y.abstract}"
    )


def parse_answer(text: str | None) -> str | None:
    """Extract 'X' or 'Y' from the model's conclusion, as in the original notebook."""
    if text is None:
        return None
    match = ANSWER_PATTERN.search(text)
    return match.group(1).upper() if match else None


@app.command(no_args_is_help=True)
def embed(
    data_dir: Annotated[Path, typer.Option(help="SchNovel dataset directory.")],
    output_dir: Annotated[Path, typer.Option(help="Where to save embeddings.")],
    fields: Annotated[
        list[str] | None, typer.Option("--field", help="Fields (default: all).")
    ] = None,
    per_cell: Annotated[int, typer.Option(help="Pairs per (year, gap) cell.")] = 20,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
    model: Annotated[str, typer.Option(help="Embedding model.")] = (
        "text-embedding-3-small"
    ),
    provider: Annotated[Provider, typer.Option(help="Embedding API.")] = (
        Provider.OPENAI
    ),
) -> None:
    """Embed each field's corpus and the abstracts of the sampled pair papers."""
    setup_logging()
    for field in fields or FIELDS:
        corpus = load_corpus(data_dir, field)
        corpus_index = EmbeddingIndex(path=output_dir / f"{field}_corpus.npz")
        if not corpus_index.path.exists():
            vectors = asyncio.run(
                embed_texts([p.abstract for p in corpus], model, provider)
            )
            corpus_index.save(
                [p.id for p in corpus], [p.unix_timestamp for p in corpus], vectors
            )

        papers = {
            p.id: p
            for s in sample_pairs(data_dir, field, per_cell, seed)
            for p in (s.pair.paper1, s.pair.paper2)
        }
        query_index = EmbeddingIndex(path=output_dir / f"{field}_queries.npz")
        ids = sorted(papers)
        vectors = asyncio.run(
            embed_texts([papers[i].abstract for i in ids], model, provider)
        )
        query_index.save(ids, [papers[i].unix_timestamp for i in ids], vectors)
        print(f"{field}: {len(corpus)} corpus papers, {len(ids)} pair papers embedded")


async def _ask_all(
    client: OpenAIClient,
    queries: Sequence[tuple[SampledPair, int, SchPaper, SchPaper, str]],
    out_file: Path,
    done: set[tuple[str, str, str, int, int]],
    concurrency: int,
) -> None:
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(item: tuple[SampledPair, int, SchPaper, SchPaper, str]) -> None:
        s, order, x, y, prompt = item
        async with sem:
            result = await client.plain(SYSTEM_PROMPT, prompt)
        answer = Answer(
            field=s.field,
            year=s.year,
            gap=s.gap,
            index=s.index,
            order=order,
            x_id=x.id,
            y_id=y.id,
            gold="X" if x.id == s.newer.id else "Y",
            answer=parse_answer(result.result),
            response=result.result,
            cost=result.cost,
        )
        async with lock:
            with out_file.open("a") as f:
                f.write(answer.model_dump_json() + "\n")

    todo = [
        q
        for q in queries
        if (q[0].field, q[0].year, q[0].gap, q[0].index, q[1]) not in done
    ]
    tasks = [asyncio.create_task(one(q)) for q in todo]
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="queries"):
        await task


def load_answers(path: Path) -> list[Answer]:
    """Load saved answers (one JSON object per line)."""
    if not path.exists():
        return []
    with path.open() as f:
        return [Answer.model_validate_json(line) for line in f if line.strip()]


@app.command(no_args_is_help=True)
def run(
    data_dir: Annotated[Path, typer.Option(help="SchNovel dataset directory.")],
    embeddings_dir: Annotated[Path, typer.Option(help="Output of `embed`.")],
    output_dir: Annotated[Path, typer.Option(help="Where to save answers.")],
    fields: Annotated[
        list[str] | None, typer.Option("--field", help="Fields (default: all).")
    ] = None,
    per_cell: Annotated[int, typer.Option(help="Pairs per (year, gap) cell.")] = 20,
    seed: Annotated[int, typer.Option(help="Sampling and API seed.")] = 0,
    model: Annotated[str, typer.Option(help="LLM.")] = "gpt-4o-mini",
    temperature: Annotated[float, typer.Option(help="Sampling temperature.")] = 1.0,
    concurrency: Annotated[int, typer.Option(help="Parallel requests.")] = 32,
    limit: Annotated[
        int | None, typer.Option(help="Only the first N pairs per field (testing).")
    ] = None,
) -> None:
    """Ask the LLM about every sampled pair in both orders. Resumes from saved answers."""
    setup_logging()
    dotenv.load_dotenv()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "answers.jsonl"
    done = {(a.field, a.year, a.gap, a.index, a.order) for a in load_answers(out_file)}
    client = OpenAIClient.from_env(model=model, seed=seed, temperature=temperature)

    queries: list[tuple[SampledPair, int, SchPaper, SchPaper, str]] = []
    for field in fields or FIELDS:
        _, corpus_ts, corpus = EmbeddingIndex(
            path=embeddings_dir / f"{field}_corpus.npz"
        ).load()
        q_ids, _, q_vecs = EmbeddingIndex(
            path=embeddings_dir / f"{field}_queries.npz"
        ).load()
        q_index = {pid: i for i, pid in enumerate(q_ids)}
        sampled = sample_pairs(data_dir, field, per_cell, seed)
        for s in sampled[:limit] if limit is not None else sampled:
            p1, p2 = s.pair.paper1, s.pair.paper2
            before = max(p1.unix_timestamp, p2.unix_timestamp)
            c1 = retrieval_context(q_vecs[q_index[p1.id]], corpus, corpus_ts, before)
            c2 = retrieval_context(q_vecs[q_index[p2.id]], corpus, corpus_ts, before)
            queries.append((s, 0, p1, p2, user_prompt(p1, c1, p2, c2)))
            queries.append((s, 1, p2, p1, user_prompt(p2, c2, p1, c1)))

    asyncio.run(_ask_all(client, queries, out_file, done, concurrency))
    answers = load_answers(out_file)
    print(f"{len(answers)} answers; cost ${sum(a.cost for a in answers):.4f}")


@app.command(no_args_is_help=True)
def score(
    output_dir: Annotated[Path, typer.Option(help="Output of `run`.")],
) -> None:
    """Accuracy per field and overall (each order counted, as in the original)."""
    answers = load_answers(output_dir / "answers.jsonl")
    by_field: dict[str, list[Answer]] = defaultdict(list)
    for a in answers:
        by_field[a.field].append(a)

    print("| Field | Queries | Unparsed | Accuracy |")
    print("|---|---|---|---|")
    for field in sorted(by_field):
        items = by_field[field]
        unparsed = sum(a.answer is None for a in items)
        acc = sum(a.correct for a in items) / len(items)
        print(f"| {field} | {len(items)} | {unparsed} | {acc:.3f} |")
    accs = [sum(a.correct for a in v) / len(v) for v in by_field.values()]
    total = sum(a.correct for a in answers) / max(len(answers), 1)
    print(
        f"\nOverall accuracy: {total:.3f}; mean of field accuracies: {np.mean(accs):.3f}"
    )


@app.callback()
def main() -> None:
    """Reproduce RAG-Novelty on SchNovel."""
