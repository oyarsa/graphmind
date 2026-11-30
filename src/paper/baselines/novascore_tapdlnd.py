"""Reproduce NovAScore (Ai et al., COLING 2025) on TAP-DLND 1.0.

The original code is not released, so this follows the paper (arXiv 2409.09249):

- Sample: 500 target documents across clusters (events), 250 novel and 250 non-novel.
  Label 1 = novel, 0 = non-novel.
- ACUs: one LLM call per document extracts all atomic content units, a summary, and
  the salient ACUs (those mentioned in the summary). We use the paper's ACU prompt
  (our `simple` extraction prompt, which already holds its news example), with the
  document text instead of a title and abstract.
- ACUBank: one per cluster, holding the ACUs of that cluster's source documents (the
  documents TAP-DLND's novelty labels are judged against). ACUs are embedded with
  `all-mpnet-base-v2`, and each target ACU retrieves the top 5 bank ACUs with cosine
  similarity of at least 0.6.
- Evaluators:
  - CosSim: an ACU is non-novel if any bank ACU clears the threshold.
  - NLI: the retrieved ACUs are concatenated into a premise and the target ACU is the
    hypothesis; "entailment" means non-novel, anything else novel. ACUs with no
    retrieved ACU are novel. Pairs of a document are judged in one call, as in the
    paper's numbered-pairs template. The paper's three worked examples are not
    reproduced; ours are written for the same format.
- Score: sum of novelty x salience weight over ACUs, divided by the number of ACUs,
  with the TAP-DLND weights alpha=0, beta=0.5, gamma=1 (every ACU has weight 1).
- Metrics: Point-Biserial (Pearson with the binary label), Spearman and Kendall.

Paper targets (TAP-DLND, GPT-4o): Point-Biserial CosSim 0.545, NLI 0.626, QA 0.508.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import typer
from pydantic import BaseModel, ConfigDict
from scipy import stats
from tqdm import tqdm

from paper.embedding import Encoder
from paper.gpt.clients.openai import OpenAIClient
from paper.gpt.extract_acu import GPTACU
from paper.util import dotenv, setup_logging

TOP_K = 5
SIM_THRESHOLD = 0.6
ENCODER = "sentence-transformers/all-mpnet-base-v2"
LABEL_PATTERN = re.compile(r'DLA="([^"]*)"')

ACU_PROMPT = """\
The following data contains a news document. Your task is to extract all atomic \
content units from the document.

1. First, extract the list of all atomic content units (ACUs) from a given document. An \
ACU is an elementary information unit in the document that does not require further \
division. When identifying any named entity, temporal entity, location entity, or \
attribute, avoid using indirect references. Instead, specify the actual entity, \
attribute, or noun directly. For example, replace 'this company' with the actual name \
of the company, 'this location' with the actual location name, 'it' with the actual \
subject being referred, etc.

2. Then, summarize the given document.

3. Finally, using the summary, identify the most salient ACUs from the full list of \
ACUs. The salient ACUs should be those explicitly mentioned in the summary.

#####
-Demonstration-
Example document:

Enzon Inc. said tests of a new anti-cancer drug to treat a form of leukemia showed \
positive results, Abraham Abuchowski, president of the pharmeutical company, told the \
annual meeting. Enzon also said it filed its first new drug application with the FDA \
for an orphan drug that treats severe combined immunodeficiency disease, or SCID. The \
company has about 10.8 million common shares outstanding. Eastman Kodak Co. ownas an 18% \
interest in Enzon.

Example ACUs:
- Enzon Inc. reported positive results from tests of a new anti-cancer drug for leukemia.
- Abraham Abuchowski is the president of Enzon Inc.
- Enzon Inc. filed a new drug with the FDA to treat immunodeficiency disease.
- Enzon Inc. has about 10.8 million common shares outstanding.

-Data-
Document:
{document}

#####
Output:
"""

NLI_PROMPT = """\
For each given premise-hypothesis pair, perform Natural Language Inference (NLI) to \
determine whether the hypothesis should be classified as 'entailment', \
'contradiction', or 'neutral' given the premise.

Examples:
Premise: The company reported a 10% rise in quarterly profit. The chief executive \
announced new hiring plans.
Hypothesis: The company's quarterly profit increased.
Result: entailment

Premise: The storm made landfall on Monday near the coast of Florida.
Hypothesis: The storm made landfall on Wednesday.
Result: contradiction

Premise: The minister met the delegation in the capital.
Hypothesis: The minister signed a trade agreement.
Result: neutral

Pairs:
{pairs}

Return one result per pair, with the pair's id."""

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
    help="Reproduce NovAScore on TAP-DLND 1.0.",
)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True)


class Doc(_Model):
    """A TAP-DLND document."""

    id: str
    event: str
    role: Literal["source", "target"]
    text: str
    label: int | None = None
    """1 = novel, 0 = non-novel (targets only)."""


class NLIItem(_Model):
    """One NLI judgement."""

    id: int
    nli: Literal["entailment", "contradiction", "neutral"]


class NLIResults(_Model):
    """Structured output for a document's NLI pairs."""

    nli_results: list[NLIItem]


class NLIRecord(_Model):
    """Saved NLI judgements of one target document, keyed by ACU index."""

    id: str
    results: dict[int, Literal["entailment", "contradiction", "neutral"]]


class ScoreRow(_Model):
    """NovAScore of one target document under each evaluator."""

    id: str
    label: int
    cossim: float
    nli: float


class DocACUs(_Model):
    """Extracted ACUs of a document."""

    id: str
    summary: str
    all_acus: list[str]
    salient_acus: list[str]


def _label(xml: str) -> int | None:
    match = LABEL_PATTERN.search(xml)
    if not match:
        return None
    value = match.group(1).strip().lower()
    if value == "novel":
        return 1
    if value == "non-novel":
        return 0
    return None  # garbled labels in the release (e.g. "NovNon-Novelel")


def load_corpus(root: Path) -> list[Doc]:
    """Load every source and target document with its label."""
    docs: list[Doc] = []
    for event_dir in sorted(p for p in root.glob("*/*") if (p / "source").is_dir()):
        event = event_dir.name
        for txt in sorted((event_dir / "source").glob("*.txt")):
            text = txt.read_text(errors="replace").strip()
            docs.append(Doc(id=txt.stem, event=event, role="source", text=text))
        for txt in sorted((event_dir / "target").glob("*.txt")):
            xml_path = txt.with_suffix(".xml")
            label = (
                _label(xml_path.read_text(errors="replace"))
                if xml_path.exists()
                else None
            )
            text = txt.read_text(errors="replace").strip()
            docs.append(
                Doc(id=txt.stem, event=event, role="target", text=text, label=label)
            )
    return docs


def sample_targets(docs: Sequence[Doc], per_label: int, seed: int) -> list[Doc]:
    """Random balanced sample of targets across clusters."""
    rng = random.Random(seed)
    out: list[Doc] = []
    for label in (1, 0):
        pool = [d for d in docs if d.role == "target" and d.label == label and d.text]
        out.extend(rng.sample(pool, per_label))
    return sorted(out, key=lambda d: d.id)


def _read_jsonl[T: BaseModel](path: Path, type_: type[T]) -> list[T]:
    if not path.exists():
        return []
    with path.open() as f:
        return [type_.model_validate_json(line) for line in f if line.strip()]


async def _extract_all(
    client: OpenAIClient, docs: Sequence[Doc], out: Path, concurrency: int
) -> float:
    done = {d.id for d in _read_jsonl(out, DocACUs)}
    todo = [d for d in docs if d.id not in done]
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    cost = 0.0

    async def one(doc: Doc) -> None:
        nonlocal cost
        async with sem:
            result = await client.run(GPTACU, "", ACU_PROMPT.format(document=doc.text))
        cost += result.cost
        if result.result is None:
            return
        acus = DocACUs(
            id=doc.id,
            summary=result.result.summary,
            all_acus=result.result.all_acus,
            salient_acus=result.result.salient_acus,
        )
        async with lock:
            with out.open("a") as f:
                f.write(acus.model_dump_json() + "\n")

    tasks = [asyncio.create_task(one(d)) for d in todo]
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="ACUs"):
        await task
    return cost


@app.command(no_args_is_help=True)
def extract(
    data_dir: Annotated[Path, typer.Option(help="TAP-DLND root (category folders).")],
    output_dir: Annotated[Path, typer.Option(help="Where to save outputs.")],
    per_label: Annotated[int, typer.Option(help="Targets per label.")] = 250,
    seed: Annotated[int, typer.Option(help="Sampling and API seed.")] = 0,
    model: Annotated[str, typer.Option(help="LLM.")] = "gpt-4o-mini",
    concurrency: Annotated[int, typer.Option(help="Parallel requests.")] = 16,
) -> None:
    """Sample targets and extract ACUs for them and their clusters' source documents."""
    setup_logging()
    dotenv.load_dotenv()
    docs = load_corpus(data_dir)
    targets = sample_targets(docs, per_label, seed)
    events = {t.event for t in targets}
    sources = [d for d in docs if d.role == "source" and d.event in events and d.text]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sample.json").write_text(
        json.dumps([d.model_dump() for d in [*targets, *sources]])
    )
    print(
        f"{len(targets)} targets ({Counter(t.label for t in targets)}) from"
        f" {len(events)} clusters; {len(sources)} source documents"
    )
    client = OpenAIClient.from_env(model=model, seed=seed)
    cost = asyncio.run(
        _extract_all(
            client, [*targets, *sources], output_dir / "acus.jsonl", concurrency
        )
    )
    print(f"Extraction cost: ${cost:.4f}")


def _pairs_text(pairs: Sequence[tuple[int, str, str]]) -> str:
    return "\n\n".join(
        f"[{i}]\nPremise: {premise}\nHypothesis: {hypothesis}"
        for i, premise, hypothesis in pairs
    )


async def _nli_all(
    client: OpenAIClient,
    jobs: dict[str, list[tuple[int, str, str]]],
    out: Path,
    concurrency: int,
) -> float:
    done = {r.id for r in _read_jsonl(out, NLIRecord)}
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    cost = 0.0

    async def one(doc_id: str, pairs: list[tuple[int, str, str]]) -> None:
        nonlocal cost
        async with sem:
            result = await client.run(
                NLIResults, "", NLI_PROMPT.format(pairs=_pairs_text(pairs))
            )
        cost += result.cost
        if result.result is None:
            return
        record = NLIRecord(
            id=doc_id, results={r.id: r.nli for r in result.result.nli_results}
        )
        async with lock:
            with out.open("a") as f:
                f.write(record.model_dump_json() + "\n")

    tasks = [
        asyncio.create_task(one(doc_id, pairs))
        for doc_id, pairs in jobs.items()
        if doc_id not in done and pairs
    ]
    for task in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="NLI"):
        await task
    return cost


def novascore(
    novel: Sequence[bool],
    salient: Sequence[bool],
    alpha: float = 0.0,
    beta: float = 0.5,
    gamma: float = 1.0,
) -> float:
    """NovAScore: sum of novelty x weight over ACUs, divided by the number of ACUs."""
    if not novel:
        return 0.0
    salience_ratio = sum(salient) / len(salient)
    w_ns = min(1.0, alpha * (salience_ratio - beta) ** 3 + gamma)
    total = sum(n * (1.0 if s else w_ns) for n, s in zip(novel, salient, strict=True))
    return total / len(novel)


@app.command(no_args_is_help=True)
def evaluate(
    output_dir: Annotated[Path, typer.Option(help="Output of `extract`.")],
    seed: Annotated[int, typer.Option(help="API seed.")] = 0,
    model: Annotated[str, typer.Option(help="LLM for NLI.")] = "gpt-4o-mini",
    concurrency: Annotated[int, typer.Option(help="Parallel requests.")] = 16,
    threshold: Annotated[float, typer.Option(help="Retrieval threshold.")] = (
        SIM_THRESHOLD
    ),
) -> None:
    """Score the sampled targets with the CosSim and NLI evaluators."""
    setup_logging()
    dotenv.load_dotenv()
    docs = [
        Doc.model_validate(d)
        for d in json.loads((output_dir / "sample.json").read_text())
    ]
    acus = {a.id: a for a in _read_jsonl(output_dir / "acus.jsonl", DocACUs)}
    targets = [
        d for d in docs if d.role == "target" and d.id in acus and acus[d.id].all_acus
    ]
    sources = [d for d in docs if d.role == "source" and d.id in acus]

    encoder = Encoder(ENCODER)

    def embed(texts: Sequence[str]) -> np.ndarray:
        vecs = np.asarray(encoder.batch_encode(texts, batch_size=64), dtype=np.float32)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

    banks: dict[str, tuple[list[str], np.ndarray]] = {}
    for event in sorted({d.event for d in sources}):
        sents = [s for d in sources if d.event == event for s in acus[d.id].all_acus]
        banks[event] = (
            sents,
            embed(sents) if sents else np.zeros((0, 768), np.float32),
        )

    retrieved: dict[str, list[list[str]]] = {}
    for t in tqdm(targets, desc="retrieval"):
        sents, vecs = banks.get(t.event, ([], np.zeros((0, 768), np.float32)))
        q = embed(acus[t.id].all_acus)
        per_acu: list[list[str]] = []
        for row in q @ vecs.T if len(sents) else np.zeros((len(q), 0)):
            top = np.argsort(-row)[:TOP_K]
            per_acu.append([sents[i] for i in top if row[i] >= threshold])
        retrieved[t.id] = per_acu

    jobs = {
        t.id: [
            (i, " ".join(prem), hyp)
            for i, (hyp, prem) in enumerate(
                zip(acus[t.id].all_acus, retrieved[t.id], strict=True)
            )
            if prem
        ]
        for t in targets
    }
    nli_file = output_dir / "nli.jsonl"
    client = OpenAIClient.from_env(model=model, seed=seed)
    cost = asyncio.run(_nli_all(client, jobs, nli_file, concurrency))
    nli = {rec.id: rec.results for rec in _read_jsonl(nli_file, NLIRecord)}

    rows: list[ScoreRow] = []
    for t in targets:
        a = acus[t.id]
        salient = [s in set(a.salient_acus) for s in a.all_acus]
        cos_novel = [not prem for prem in retrieved[t.id]]
        judged = nli.get(t.id, {})
        nli_novel = [
            (not prem) or judged.get(i, "neutral") != "entailment"
            for i, prem in enumerate(retrieved[t.id])
        ]
        rows.append(
            ScoreRow(
                id=t.id,
                label=t.label or 0,
                cossim=novascore(cos_novel, salient),
                nli=novascore(nli_novel, salient),
            )
        )
    (output_dir / "scores.json").write_text(
        json.dumps([r.model_dump() for r in rows], indent=2) + "\n"
    )

    labels = [r.label for r in rows]
    print(f"{len(rows)} targets scored; NLI cost ${cost:.4f}")
    print("| Evaluator | Point-Biserial | Spearman | Kendall |")
    print("|---|---|---|---|")
    for key, scores in (
        ("cossim", [r.cossim for r in rows]),
        ("nli", [r.nli for r in rows]),
    ):
        pb = stats.pearsonr(labels, scores)[0]  # equals point-biserial for 0/1 labels
        sp = stats.spearmanr(labels, scores)[0]
        kt = stats.kendalltau(labels, scores)[0]
        print(f"| {key} | {pb:.3f} | {sp:.3f} | {kt:.3f} |")
    print("\nPaper (GPT-4o): CosSim 0.545 / 0.555 / 0.460; NLI 0.626 / 0.622 / 0.510")


@app.callback()
def main() -> None:
    """Reproduce NovAScore on TAP-DLND 1.0."""
