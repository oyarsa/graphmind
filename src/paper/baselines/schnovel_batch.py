"""Run SchNovel baselines through the OpenAI Batch API (half the price of the normal API).

The Batch API takes a JSONL file of requests, processes it within 24 hours, and returns a
JSONL file of responses. It uses the same models, so outputs follow the same
distribution as regular requests; the original SchNovel experiments used it too.

Methods:
- `zero-shot`: the original zero-shot baseline (`SchNovel/zero-shot/generate_batch.py`):
  its system prompt verbatim, the user message with both papers' titles and abstracts,
  answer "1" or "2". The released script indexes `papers` instead of `paper`, so it
  cannot run as published; we use the evident intent. Scoring follows their notebook:
  only an exact "1"/"2" response counts (a lenient parse is also reported).
- `rag-novelty`: the RAG-Novelty prompt and retrieval context from
  `paper.baselines.schnovel`.

Both use the same sampled pairs as `schnovel run`, asked in both orders.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np  # noqa: TC002 (pydantic field types)
import numpy.typing as npt  # noqa: TC002
import typer
from openai import AsyncOpenAI, OpenAI, RateLimitError
from pydantic import BaseModel, ConfigDict

from paper.baselines.schnovel import (
    FIELDS,
    SYSTEM_PROMPT,
    Answer,
    Context,
    EmbeddingIndex,
    FloatMatrix,
    SampledPair,
    SchPaper,
    parse_answer,
    retrieval_context,
    sample_pairs,
    user_prompt,
)
from paper.util import dotenv

ZERO_SHOT_PROMPT = """You will be provided 2 research paper’s title and abstract. Please determine which of the 2 articles is more novel. Follow these steps for evaluation.
            Step 1: Identity the problem and solution that the research paper attempts to solve.
            Step 2: Determine how unique the solution is given the current research landscape in 2024. Does the paper introduce a new idea, theory, or concept that has not been previously discussed in literature?
            Step 3: Determine how creative the solution is given the current research landscape in 2024. Does it apply a known idea in a completely new context or in a way that has not been done before?
            Step 4: Using the findings from steps 1-3, determine which paper is more novel.
            In your response please only state which paper is move novel. (e.g. 1 if paper 1 is more novel; 2 if paper 2 is more novel)"""  # noqa: RUF001

MODEL = "gpt-4o-mini-2024-07-18"
# Batch API prices (USD per 1M tokens): half of the regular gpt-4o-mini prices.
BATCH_PRICE_INPUT = 0.075
BATCH_PRICE_OUTPUT = 0.30
LENIENT_DIGIT = re.compile(r"\b([12])\b")

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
    help="Run SchNovel baselines through the OpenAI Batch API.",
)


class Method(StrEnum):
    """Which SchNovel method to run."""

    ZERO_SHOT = "zero-shot"
    RAG_NOVELTY = "rag-novelty"


class _Lenient(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class _Message(_Lenient):
    content: str | None = None


class _Choice(_Lenient):
    message: _Message | None = None


class _Usage(_Lenient):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _Body(_Lenient):
    choices: list[_Choice] = []
    usage: _Usage | None = None


class _Response(_Lenient):
    body: _Body | None = None


class _BatchLine(_Lenient):
    """One line of a Batch API output file."""

    custom_id: str
    response: _Response | None = None


class _ChatMessage(_Lenient):
    role: str
    content: str


class _RequestBody(_Lenient):
    model: str
    messages: list[_ChatMessage]


class BatchInfo(BaseModel):
    """Saved identifiers of a submitted batch."""

    model_config = ConfigDict(frozen=True)

    method: Method
    batch_id: str
    input_file_id: str
    n_requests: int


def _custom_id(s: SampledPair, order: int, x_id: str) -> str:
    gold = "X" if x_id == s.newer.id else "Y"
    return f"{s.field}|{s.year}|{s.gap}|{s.index}|{order}|{gold}"


class _RagIndex(BaseModel):
    """A field's corpus and query embeddings for the RAG-Novelty context."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    corpus: FloatMatrix
    corpus_ts: npt.NDArray[np.float64]
    queries: FloatMatrix
    query_index: dict[str, int]

    @classmethod
    def load(cls, embeddings_dir: Path, field: str) -> _RagIndex:
        """Load the saved embeddings of `field`."""
        _, corpus_ts, corpus = EmbeddingIndex(
            path=embeddings_dir / f"{field}_corpus.npz"
        ).load()
        q_ids, _, queries = EmbeddingIndex(
            path=embeddings_dir / f"{field}_queries.npz"
        ).load()
        return cls(
            corpus=corpus,
            corpus_ts=corpus_ts,
            queries=queries,
            query_index={pid: i for i, pid in enumerate(q_ids)},
        )

    def context(self, paper: SchPaper, before: float) -> Context:
        """Retrieval context of `paper` among corpus papers published before `before`."""
        query = self.queries[self.query_index[paper.id]]
        return retrieval_context(query, self.corpus, self.corpus_ts, before)


def _messages(
    method: Method, x: SchPaper, y: SchPaper, rag: _RagIndex | None, before: float
) -> tuple[str, str]:
    if method is Method.ZERO_SHOT:
        user = (
            f"Paper 1 Title: {x.title}\nPaper 1 Abstract: {x.abstract}\n\n"
            f"Paper 2 Title: {y.title}\nPaper 2 Abstract: {y.abstract}"
        )
        return ZERO_SHOT_PROMPT, user
    if rag is None:
        raise ValueError("RAG-Novelty needs the retrieval index")
    return SYSTEM_PROMPT, user_prompt(
        x, rag.context(x, before), y, rag.context(y, before)
    )


def build_requests(
    method: Method,
    data_dir: Path,
    embeddings_dir: Path,
    per_cell: int,
    seed: int,
) -> list[dict[str, object]]:
    """Batch request lines for every sampled pair, in both orders."""
    requests: list[dict[str, object]] = []
    for field in FIELDS:
        rag = (
            _RagIndex.load(embeddings_dir, field)
            if method is Method.RAG_NOVELTY
            else None
        )
        for s in sample_pairs(data_dir, field, per_cell, seed):
            p1, p2 = s.pair.paper1, s.pair.paper2
            before = max(p1.unix_timestamp, p2.unix_timestamp)
            for order, (x, y) in enumerate(((p1, p2), (p2, p1))):
                system, user = _messages(method, x, y, rag, before)
                requests.append({
                    "custom_id": _custom_id(s, order, x.id),
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": MODEL,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    },
                })
    return requests


def _client() -> OpenAI:
    dotenv.load_dotenv()
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


@app.command(no_args_is_help=True)
def submit(
    method: Annotated[Method, typer.Option(help="Method to run.")],
    data_dir: Annotated[Path, typer.Option(help="SchNovel dataset directory.")],
    output_dir: Annotated[Path, typer.Option(help="Where to save batch files.")],
    embeddings_dir: Annotated[
        Path, typer.Option(help="Output of `schnovel embed` (RAG-Novelty only).")
    ] = Path("output/baselines/schnovel/embeddings"),
    per_cell: Annotated[int, typer.Option(help="Pairs per (year, gap) cell.")] = 20,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
) -> None:
    """Build the request file, upload it and create the batch."""
    requests = build_requests(method, data_dir, embeddings_dir, per_cell, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    request_file = output_dir / "requests.jsonl"
    request_file.write_text("".join(json.dumps(r) + "\n" for r in requests))

    client = _client()
    with request_file.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    info = BatchInfo(
        method=method,
        batch_id=batch.id,
        input_file_id=uploaded.id,
        n_requests=len(requests),
    )
    (output_dir / "batch.json").write_text(info.model_dump_json(indent=2) + "\n")
    print(f"Submitted {len(requests)} requests as batch {batch.id} ({batch.status})")


def _to_answer(method: Method, custom_id: str, content: str | None) -> Answer:
    field, year, gap, index, order, gold = custom_id.split("|")
    if method is Method.ZERO_SHOT:
        text = (content or "").strip()
        answer = {"1": "X", "2": "Y"}.get(text)
    else:
        answer = parse_answer(content)
    return Answer(
        field=field,
        year=year,
        gap=gap,
        index=int(index),
        order=int(order),
        x_id="",
        y_id="",
        gold=gold,
        answer=answer,
        response=content,
        cost=0.0,
    )


@app.command(no_args_is_help=True)
def collect(
    output_dir: Annotated[Path, typer.Option(help="Output of `submit`.")],
) -> None:
    """Check the batch; when it is done, save answers in the `schnovel score` format."""
    info = BatchInfo.model_validate_json((output_dir / "batch.json").read_text())
    client = _client()
    batch = client.batches.retrieve(info.batch_id)
    counts = batch.request_counts
    print(
        f"Batch {batch.id}: {batch.status}"
        + (f" ({counts.completed}/{counts.total} done)" if counts else "")
    )
    if batch.status != "completed" or batch.output_file_id is None:
        return

    lines = client.files.content(batch.output_file_id).text.splitlines()
    answers: list[Answer] = []
    tokens_in = tokens_out = 0
    lenient_correct = 0
    for line in lines:
        rec = _BatchLine.model_validate_json(line)
        body = rec.response.body if rec.response else None
        content = (
            body.choices[0].message.content
            if body and body.choices and body.choices[0].message
            else None
        )
        if body and body.usage:
            tokens_in += body.usage.prompt_tokens
            tokens_out += body.usage.completion_tokens
        answer = _to_answer(info.method, rec.custom_id, content)
        answers.append(answer)
        if info.method is Method.ZERO_SHOT and content:
            m = LENIENT_DIGIT.search(content)
            lenient = {"1": "X", "2": "Y"}.get(m.group(1)) if m else None
            lenient_correct += lenient == answer.gold

    (output_dir / "answers.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in answers)
    )
    cost = (tokens_in * BATCH_PRICE_INPUT + tokens_out * BATCH_PRICE_OUTPUT) / 1e6
    print(f"{len(answers)} answers saved; cost ${cost:.4f}")
    if info.method is Method.ZERO_SHOT and answers:
        print(f"Lenient accuracy (any lone 1/2): {lenient_correct / len(answers):.3f}")


async def _run_direct(
    requests: list[dict[str, object]], concurrency: int
) -> list[tuple[str, str | None, int, int]]:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    sem = asyncio.Semaphore(concurrency)

    async def one(req: dict[str, object]) -> tuple[str, str | None, int, int]:
        body = _RequestBody.model_validate(req["body"])
        for attempt in range(8):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=body.model,
                        messages=[
                            {"role": "system", "content": body.messages[0].content},
                            {"role": "user", "content": body.messages[1].content},
                        ],
                    )
                usage = resp.usage
                return (
                    str(req["custom_id"]),
                    resp.choices[0].message.content,
                    usage.prompt_tokens if usage else 0,
                    usage.completion_tokens if usage else 0,
                )
            except RateLimitError:
                await asyncio.sleep(min(60.0, 2.0 ** (attempt + 1)))
        return str(req["custom_id"]), None, 0, 0

    results = await asyncio.gather(*(one(r) for r in requests))
    await client.close()
    return list(results)


@app.command(no_args_is_help=True)
def run(
    method: Annotated[Method, typer.Option(help="Method to run.")],
    data_dir: Annotated[Path, typer.Option(help="SchNovel dataset directory.")],
    output_dir: Annotated[Path, typer.Option(help="Where to save answers.")],
    embeddings_dir: Annotated[
        Path, typer.Option(help="Output of `schnovel embed` (RAG-Novelty only).")
    ] = Path("output/baselines/schnovel/embeddings"),
    per_cell: Annotated[int, typer.Option(help="Pairs per (year, gap) cell.")] = 20,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
    concurrency: Annotated[int, typer.Option(help="Parallel requests.")] = 32,
) -> None:
    """Send the same requests through the regular API (no 24-hour batch window)."""
    dotenv.load_dotenv()
    requests = build_requests(method, data_dir, embeddings_dir, per_cell, seed)
    results = asyncio.run(_run_direct(requests, concurrency))
    answers = [_to_answer(method, cid, content) for cid, content, _, _ in results]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "answers.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in answers)
    )
    tokens_in = sum(r[2] for r in results)
    tokens_out = sum(r[3] for r in results)
    cost = (
        tokens_in * 2 * BATCH_PRICE_INPUT + tokens_out * 2 * BATCH_PRICE_OUTPUT
    ) / 1e6
    print(f"{len(answers)} answers saved; cost ${cost:.4f}")
    if method is Method.ZERO_SHOT:
        lenient = 0
        for a in answers:
            m = LENIENT_DIGIT.search(a.response or "")
            lenient += ({"1": "X", "2": "Y"}.get(m.group(1)) if m else None) == a.gold
        print(f"Lenient accuracy (any lone 1/2): {lenient / len(answers):.3f}")


@app.callback()
def main() -> None:
    """Run SchNovel baselines through the OpenAI Batch API."""
