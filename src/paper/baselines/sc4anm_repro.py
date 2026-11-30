"""Reproduce SC4ANM's LLM experiment (Wu et al., ESWA 2025) on ICLR 2022-23 papers.

Follows the original script (github.com/njust-winchy/SC4ANM, `llm_predict/gpt_test.py`):

- Labels: ICLR Technical Novelty and Significance (TNS) merged into three classes:
  TNS 1-2 -> 0 (basic), 3 -> 1 (moderate), 4 -> 2 (highly novel).
- Input: the Introduction, Results and Discussion sections (their best combination),
  each prefixed with its upper-case name, lower-cased with punctuation removed, and
  truncated to 10,000 `cl100k_base` tokens in total.
- Prompt: the original three-label classification prompt ("Just return the label
  number"), system prompt "you are a helpful assistant.", at most 50 output tokens,
  the API's default temperature (1.0).
- Runs: 5, combined by majority vote (as in the paper).

Differences, by necessity:

- Data: the original 3,500-paper dataset is not released (the repository's file is
  truncated), so we use the 87-paper ICLR 2022-23 novelty subset of SciNova. Its paper
  label is the median review's TNS (balanced 29/29/29 on TNS 2/3/4). The original
  sampled 40 papers per class.
- Sections: the original classifier (`howanching-clara/classifier_for_academic_texts`)
  is no longer available, so sections come from our heading heuristic
  (`paper.baselines.sc4anm.classify_sections`). Papers must have all three input
  sections; the original also required a methods section, which the heading heuristic
  often misses.
- Model: gpt-4o-mini instead of GPT-4o.

Paper targets (Intro+Results+Discussion): GPT-4o accuracy 0.2917, weighted F1 0.2296,
Pearson 0.0207, Spearman 0.0207, Kendall 0.0195; GPT-3.5 accuracy 0.2583,
Pearson -0.1129.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, ConfigDict, TypeAdapter
from scipy import stats

from paper.baselines.sc4anm import classify_sections
from paper.gpt.clients.openai import OpenAIClient
from paper.gpt.tokenizer import truncate_text
from paper.peerread.model import PaperSection  # noqa: TC001 (pydantic field type)
from paper.util import dotenv, setup_logging
from paper.util.serde import read_file_bytes

SYSTEM_PROMPT = "you are a helpful assistant."
PROMPT = (
    "You need to perform a text classification task with three labels "
    "[0: basic novelty, 1: moderate novelty, 2: highly novel]. "
    "The following is an academic paper text, assign corresponding labels to it:\n"
    " $insert\n Just return the label number."
)
SECTIONS = ("introduction", "results", "discussion")
MAX_TOKENS = 10_000
PUNCTUATION = "!()-[]{};:'\"\\<>/?@#$^&*_~+="
LABEL_PATTERN = re.compile(r"[012]")

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
    help="Reproduce SC4ANM's LLM experiment on ICLR 2022-23 papers.",
)


class Item(BaseModel):
    """A paper prepared for the SC4ANM prompt."""

    model_config = ConfigDict(frozen=True)

    title: str
    tns: int
    label: int
    text: str


class Prediction(BaseModel):
    """One run's prediction for one paper."""

    model_config = ConfigDict(frozen=True)

    title: str
    run: int
    label: int
    pred: int | None
    response: str | None
    cost: float


class _Paper(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    title: str
    rating: int
    """Median review's TNS for the novelty-only subset."""
    sections: list[PaperSection] = []


class _EntryItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    paper: _Paper


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    item: _EntryItem


def tns_class(tns: int) -> int:
    """Map TNS 1-4 to SC4ANM's three classes."""
    return {1: 0, 2: 0, 3: 1, 4: 2}[tns]


def preprocess_text(text: str) -> str:
    """The original preprocessing: lower-case, drop newlines and punctuation."""
    text = text.lower().replace("\u2019", "").replace("\n", "")
    return "".join(c for c in text if c not in PUNCTUATION)


def build_items(papers_file: Path) -> list[Item]:
    """Papers with all input sections, labelled by their median-review TNS."""
    entries = TypeAdapter(list[_Entry]).validate_json(read_file_bytes(papers_file))
    items: list[Item] = []
    for entry in entries:
        paper = entry.item.paper
        sections = classify_sections(paper.sections)
        texts = {
            "introduction": sections.introduction,
            "results": sections.results,
            "discussion": sections.discussion,
        }
        if not all(texts.values()):
            continue
        raw = "".join(f" {name.upper()} {texts[name]}" for name in SECTIONS)
        text = truncate_text(preprocess_text(raw), MAX_TOKENS)
        items.append(
            Item(
                title=paper.title,
                tns=paper.rating,
                label=tns_class(paper.rating),
                text=text,
            )
        )
    return items


def weighted_f1(gold: list[int], pred: list[int]) -> float:
    """F1 per class, averaged with the class frequencies in `gold` as weights."""
    total = 0.0
    for label, count in Counter(gold).items():
        tp = sum(g == p == label for g, p in zip(gold, pred, strict=True))
        n_pred = sum(p == label for p in pred)
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / count
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        total += f1 * count
    return total / len(gold)


def parse_label(response: str | None) -> int | None:
    """First 0, 1 or 2 in the response."""
    if response is None:
        return None
    match = LABEL_PATTERN.search(response)
    return int(match.group(0)) if match else None


async def _run_all(
    model: str, items: list[Item], runs: int, out: Path, concurrency: int
) -> None:
    done: set[tuple[str, int]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            p = Prediction.model_validate_json(line)
            done.add((p.title, p.run))
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def one(item: Item, run: int) -> None:
        client = OpenAIClient.from_env(model=model, seed=run, temperature=1.0)
        async with sem:
            result = await client.plain(
                SYSTEM_PROMPT, PROMPT.replace("$insert", item.text), max_tokens=50
            )
        pred = Prediction(
            title=item.title,
            run=run,
            label=item.label,
            pred=parse_label(result.result),
            response=result.result,
            cost=result.cost,
        )
        async with lock:
            with out.open("a") as f:
                f.write(pred.model_dump_json() + "\n")

    await asyncio.gather(
        *(
            one(item, run)
            for run in range(runs)
            for item in items
            if (item.title, run) not in done
        )
    )


@app.command(no_args_is_help=True)
def run(
    papers_file: Annotated[Path, typer.Option("--papers", help="ICLR 2022-23 papers.")],
    output_dir: Annotated[Path, typer.Option(help="Where to save predictions.")],
    model: Annotated[str, typer.Option(help="LLM.")] = "gpt-4o-mini",
    runs: Annotated[int, typer.Option(help="Runs for the majority vote.")] = 5,
    concurrency: Annotated[int, typer.Option(help="Parallel requests.")] = 8,
) -> None:
    """Prompt the LLM with the original SC4ANM prompt, `runs` times per paper."""
    setup_logging()
    dotenv.load_dotenv()
    items = build_items(papers_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} papers; classes {dict(Counter(i.label for i in items))}")
    asyncio.run(
        _run_all(model, items, runs, output_dir / "predictions.jsonl", concurrency)
    )


@app.command(no_args_is_help=True)
def score(
    output_dir: Annotated[Path, typer.Option(help="Output of `run`.")],
) -> None:
    """Majority-vote metrics, as reported by SC4ANM."""
    preds = [
        Prediction.model_validate_json(line)
        for line in (output_dir / "predictions.jsonl").read_text().splitlines()
    ]
    by_paper: dict[str, list[Prediction]] = {}
    for p in preds:
        by_paper.setdefault(p.title, []).append(p)

    gold: list[int] = []
    voted: list[int] = []
    for ps in by_paper.values():
        votes = Counter(p.pred for p in ps if p.pred is not None)
        if not votes:
            continue
        gold.append(ps[0].label)
        voted.append(votes.most_common(1)[0][0])

    unparsed = sum(p.pred is None for p in preds)
    print(f"{len(gold)} papers, {len(preds)} predictions ({unparsed} unparsed)")
    print(f"cost ${sum(p.cost for p in preds):.4f}")
    print("| Accuracy | Weighted F1 | Pearson | Spearman | Kendall |")
    print("|---|---|---|---|---|")
    print(
        f"| {sum(g == v for g, v in zip(gold, voted, strict=True)) / len(gold):.4f}"
        f" | {weighted_f1(gold, voted):.4f}"
        f" | {stats.pearsonr(gold, voted)[0]:.4f}"
        f" | {stats.spearmanr(gold, voted)[0]:.4f}"
        f" | {stats.kendalltau(gold, voted)[0]:.4f} |"
    )
    print(f"Predicted classes: {dict(Counter(voted))}")
    print("\nPaper (IRD): GPT-4o acc 0.2917, wF1 0.2296, Pearson 0.0207;")
    print("GPT-3.5 acc 0.2583, wF1 0.1813, Pearson -0.1129")


@app.callback()
def main() -> None:
    """Reproduce SC4ANM's LLM experiment."""
