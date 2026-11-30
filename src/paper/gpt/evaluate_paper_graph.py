"""Evaluate a paper's novelty based on main paper graph with PETER-queried papers.

The input is the output of `gpt.summarise_related_peter`. These are the PETER-queried
papers with the related papers summarised. This then converts the paper content to a
graph, converts the graph to text and uses it as input alongside the PETER results.

How the graph is converted is controlled by `--linearisation`:
- 'topo': topologically sorts the entities and creates paragraphs in that order for each
  one
- 'fluent': use a fluent template-based method to convert entities to natural text.

The output is the input annotated papers with a predicted novelty rating.
"""

from __future__ import annotations

import asyncio
import logging
import random
import string
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated

import typer

from paper import peerread as pr
from paper.baselines.sc4anm import classify_sections, format_ird_sections
from paper.evaluation_metrics import (
    calculate_paper_metrics,
    display_regular_negative_macro_metrics,
)
from paper.gpt.ensemble import aggregate_ensemble_evaluations
from paper.gpt.evaluate_paper import (
    EVALUATE_DEMONSTRATIONS,
    GPTFull,
    GPTStructured,
    GPTStructuredRaw,
    PaperResult,
    fix_evaluated_rating,
    get_demonstrations,
)
from paper.gpt.experiment import (
    build_eval_command,
    print_experiment_summary,
    run_experiment,
)
from paper.gpt.extract_graph import GraphResult, extract_graph_core
from paper.gpt.graph_cache import (
    compute_cache_key,
    load_cached_graphs,
    save_graphs_to_cache,
)
from paper.gpt.graph_types import get_graph_type
from paper.gpt.model import (
    RATIONALE_ERROR,
    Graph,
    LinearisationMethod,
    PaperRelatedSummarised,
    PaperWithRelatedSummary,
    PeerReadAnnotated,
    PromptResult,
)
from paper.gpt.prompts import PromptTemplate, print_prompts
from paper.gpt.prompts.eval_demonstrations import EVALUATE_DEMONSTRATION_PROMPTS
from paper.gpt.prompts.evaluate_graph import GRAPH_EVAL_USER_PROMPTS
from paper.gpt.prompts.extract_graph import GRAPH_EXTRACT_USER_PROMPTS
from paper.gpt.prompts.primary_areas import PRIMARY_AREAS
from paper.gpt.run_gpt import (
    GPTResult,
    LLMClient,
    append_intermediate_result_async,
    gpt_sequence,
    gpt_unit,
    init_remaining_items,
)
from paper.gpt.tokenizer import truncate_text
from paper.types import PaperSource
from paper.util import (
    Timer,
    batch_map_with_progress,
    cli,
    dotenv,
    get_params,
    hashstr,
    render_params,
    sample,
    seqcat,
    setup_logging,
)
from paper.util.serde import Compress, load_data, save_data

logger = logging.getLogger(__name__)

app = typer.Typer(
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    no_args_is_help=True,
)


@app.command(help=__doc__, no_args_is_help=True)
def run(
    paper_file: Annotated[
        Path,
        typer.Option(
            "--papers",
            help="JSON file containing the annotated PeerRead papers with summarised"
            " graph results.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            help="The path to the output directory where the files will be saved.",
        ),
    ],
    model: Annotated[
        str,
        typer.Option(
            "--model", "-m", help="The model to use for both extraction and evaluation."
        ),
    ] = "gpt-4o-mini",
    limit_papers: Annotated[
        int,
        typer.Option("--limit", "-n", help="The number of papers to process."),
    ] = 10,
    eval_prompt: Annotated[
        str,
        typer.Option(
            help="The user prompt to use for paper evaluation.",
            click_type=cli.Choice(GRAPH_EVAL_USER_PROMPTS),
        ),
    ] = "full-graph-structured",
    graph_prompt: Annotated[
        str,
        typer.Option(
            help="The user prompt to use for graph extraction.",
            click_type=cli.Choice(GRAPH_EXTRACT_USER_PROMPTS),
        ),
    ] = "excerpts",
    continue_papers: Annotated[
        Path | None, typer.Option(help="Path to file with data from a previous run.")
    ] = None,
    continue_: Annotated[
        bool,
        typer.Option(
            "--continue",
            help="Use existing intermediate results.",
        ),
    ] = False,
    seed: Annotated[
        int, typer.Option(help="Random seed used for data shuffling and OpenAI API.")
    ] = 0,
    temperature: Annotated[
        float,
        typer.Option(
            help="Temperature for the GPT model. 0 is deterministic, 1 is more random.",
            min=0.0,
            max=2.0,
        ),
    ] = 0.0,
    demos: Annotated[
        str | None,
        typer.Option(
            help="Name of file containing demonstrations to use in few-shot prompt.",
            click_type=cli.Choice(EVALUATE_DEMONSTRATIONS),
        ),
    ] = None,
    demo_prompt: Annotated[
        str,
        typer.Option(
            help="User prompt to use for building the few-shot demonstrations.",
            click_type=cli.Choice(EVALUATE_DEMONSTRATION_PROMPTS),
        ),
    ] = "abstract",
    linearisation: Annotated[
        LinearisationMethod,
        typer.Option(
            help="How to convert the extracted graph into text for evaluation."
        ),
    ] = LinearisationMethod.TOPO,
    n_evaluations: Annotated[
        int,
        typer.Option(
            help="Number of evaluation rounds per paper for ensemble voting.",
            min=1,
        ),
    ] = 1,
    eval_temperature: Annotated[
        float,
        typer.Option(
            help="Temperature for evaluation rounds. Higher values increase randomness. "
            "Ignored when n_evaluations=1 (forced to 0 for determinism).",
            min=0.0,
            max=2.0,
        ),
    ] = 0.0,
    batch_size: Annotated[
        int, typer.Option(help="Number of requests per batch.")
    ] = 100,
    sources: Annotated[
        list[PaperSource],
        typer.Option(help="What sources to use for related papers."),
    ] = [PaperSource.CITATIONS, PaperSource.SEMANTIC],  # noqa: B006
    cache_dir: Annotated[
        Path,
        typer.Option(
            help="Directory for graph extraction cache. Use --no-cache to disable."
        ),
    ] = Path("output/.cache/graphs"),
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Force graph regeneration, ignoring any existing cache.",
        ),
    ] = False,
    raw_abstracts: Annotated[
        bool,
        typer.Option(
            "--raw-abstracts",
            help="Use raw abstracts instead of GPT summaries for related papers.",
        ),
    ] = False,
    max_main_text_tokens: Annotated[
        int | None,
        typer.Option(
            help="Truncate the paper's main text to this many tokens. "
            "Useful for giving full-text variants the same token budget as GraphMind.",
        ),
    ] = None,
) -> None:
    """Evaluate paper novelty with a paper graph and summarised PETER related papers."""
    asyncio.run(
        evaluate_papers(
            model,
            paper_file,
            limit_papers,
            eval_prompt,
            graph_prompt,
            output_dir,
            continue_papers,
            continue_,
            seed,
            temperature,
            demos,
            demo_prompt,
            linearisation,
            n_evaluations,
            eval_temperature,
            batch_size,
            set(sources),
            cache_dir,
            no_cache,
            use_abstracts=raw_abstracts,
            max_main_text_tokens=max_main_text_tokens,
        )
    )


@app.command(no_args_is_help=True)
def experiment(
    paper_file: Annotated[
        Path,
        typer.Option(
            "--papers",
            help="JSON file containing the annotated PeerRead papers with summarised"
            " graph results.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            help="The path to the output directory where experiment results are saved.",
        ),
    ],
    runs: Annotated[
        int,
        typer.Option(help="Number of experiment runs."),
    ] = 3,
    model: Annotated[
        str,
        typer.Option(
            "--model", "-m", help="The model to use for both extraction and evaluation."
        ),
    ] = "gpt-4o-mini",
    limit_papers: Annotated[
        int,
        typer.Option("--limit", "-n", help="The number of papers to process."),
    ] = 10,
    eval_prompt: Annotated[
        str,
        typer.Option(
            help="The user prompt to use for paper evaluation.",
            click_type=cli.Choice(GRAPH_EVAL_USER_PROMPTS),
        ),
    ] = "full-graph-structured",
    graph_prompt: Annotated[
        str,
        typer.Option(
            help="The user prompt to use for graph extraction.",
            click_type=cli.Choice(GRAPH_EXTRACT_USER_PROMPTS),
        ),
    ] = "excerpts",
    seed: Annotated[
        int, typer.Option(help="Random seed used for data shuffling and OpenAI API.")
    ] = 0,
    temperature: Annotated[
        float,
        typer.Option(
            help="Temperature for the GPT model. 0 is deterministic, 1 is more random.",
            min=0.0,
            max=2.0,
        ),
    ] = 0.0,
    demos: Annotated[
        str | None,
        typer.Option(
            help="Name of file containing demonstrations to use in few-shot prompt.",
            click_type=cli.Choice(EVALUATE_DEMONSTRATIONS),
        ),
    ] = None,
    demo_prompt: Annotated[
        str,
        typer.Option(
            help="User prompt to use for building the few-shot demonstrations.",
            click_type=cli.Choice(EVALUATE_DEMONSTRATION_PROMPTS),
        ),
    ] = "abstract",
    linearisation: Annotated[
        LinearisationMethod,
        typer.Option(
            help="How to convert the extracted graph into text for evaluation."
        ),
    ] = LinearisationMethod.TOPO,
    n_evaluations: Annotated[
        int,
        typer.Option(
            help="Number of evaluation rounds per paper for ensemble voting.",
            min=1,
        ),
    ] = 1,
    eval_temperature: Annotated[
        float,
        typer.Option(
            help="Temperature for evaluation rounds. Higher values increase randomness. "
            "Ignored when n_evaluations=1 (forced to 0 for determinism).",
            min=0.0,
            max=2.0,
        ),
    ] = 0.0,
    batch_size: Annotated[
        int, typer.Option(help="Number of requests per batch.")
    ] = 100,
    sources: Annotated[
        list[PaperSource],
        typer.Option(help="What sources to use for related papers."),
    ] = [PaperSource.CITATIONS, PaperSource.SEMANTIC],  # noqa: B006
    cache_dir: Annotated[
        Path,
        typer.Option(
            help="Directory for graph extraction cache. Use --no-cache to disable."
        ),
    ] = Path("output/.cache/graphs"),
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Force graph regeneration, ignoring any existing cache.",
        ),
    ] = False,
    raw_abstracts: Annotated[
        bool,
        typer.Option(
            "--raw-abstracts",
            help="Use raw abstracts instead of GPT summaries for related papers.",
        ),
    ] = False,
    max_main_text_tokens: Annotated[
        int | None,
        typer.Option(
            help="Truncate the paper's main text to this many tokens. "
            "Useful for giving full-text variants the same token budget as GraphMind.",
        ),
    ] = None,
) -> None:
    """Run graph evaluation experiment multiple times and aggregate metrics."""
    cmd = build_eval_command(
        "graph",
        papers=paper_file,
        model=model,
        limit=limit_papers,
        seed=seed,
        n_evaluations=n_evaluations,
        eval_temperature=eval_temperature,
        batch_size=batch_size,
        demos=demos,
        demo_prompt=demo_prompt,
        eval_prompt=eval_prompt,
        graph_prompt=graph_prompt,
        linearisation=linearisation.value,
        sources=[s.value for s in sources],
        temperature=temperature,
        cache_dir=cache_dir,
        no_cache=no_cache,
        raw_abstracts=raw_abstracts,
        max_main_text_tokens=max_main_text_tokens,
    )

    results = run_experiment(cmd, output_dir, runs)
    print_experiment_summary(results)


@app.callback()
def main() -> None:
    """Set up logging."""
    setup_logging()


def _update_graph_cache(
    cache_path: Path,
    cached_graphs: dict[str, Graph],
    new_graphs: dict[str, Graph],
    graph_prompt_key: str,
    model: str,
    paper_file: Path,
    seed: int,
    temperature: float,
) -> None:
    """Update the graph cache with newly extracted graphs.

    Args:
        cache_path: Path to the cache file.
        cached_graphs: Existing cached graphs.
        graph_prompt_key: Key of the graph extraction prompt used.
        model: Model used for graph extraction.
        new_graphs: Newly extracted graphs to add to the cache.
        paper_file: Path to the input paper file.
        seed: Random seed used.
        temperature: Temperature used for graph extraction.
    """
    if new_graphs:
        all_graphs = cached_graphs | new_graphs
        cache_params = {
            "model": model,
            "temperature": str(temperature),
            "graph_prompt_key": graph_prompt_key,
            "seed": str(seed),
            "input_file": str(paper_file),
        }
        save_graphs_to_cache(cache_path, all_graphs, cache_params)


async def evaluate_papers(
    model: str,
    paper_file: Path,
    limit_papers: int | None,
    eval_prompt_key: str,
    graph_prompt_key: str,
    output_dir: Path,
    continue_papers_file: Path | None,
    continue_: bool,
    seed: int,
    temperature: float,
    demonstrations_key: str | None,
    demo_prompt_key: str,
    linearisation_method: LinearisationMethod,
    n_evaluations: int,
    eval_temperature: float,
    batch_size: int,
    sources: set[PaperSource],
    cache_dir: Path,
    no_cache: bool,
    *,
    use_abstracts: bool = False,
    max_main_text_tokens: int | None = None,
) -> None:
    """Evaluate paper novelty with a paper graph and summarised PETER related papers.

    The papers should come from `gpt.summarise_related_peter`.

    Args:
        model: GPT model code. Must support Structured Outputs.
        paper_file: Path to the JSON file containing the annotated papers with their
            graph data and summarised related papers.
        limit_papers: Number of papers to process. If None, process all.
        eval_prompt_key: Key to the user prompt to use for paper evaluation. See
            `GRAPH_EVAL_USER_PROMPTS` for available options or the `prompts` command
            for more information.
        graph_prompt_key: Key to the user prompt to use for graph extraction. See
            `GRAPH_EXTRACT_USER_PROMPTS` for available options or the `prompts` command
            for more information.
        output_dir: Directory to save the output files: intermediate and final results,
            and classification metrics.
        continue_papers_file: If provided, check for entries in the input data. If they
            are there, we use those results and skip processing them.
        continue_: If True, use `continue_papers` to skip already processed items.
        seed: Random seed used for shuffling and for the GPT call.
        temperature: Temperature for the GPT model.
        demonstrations_key: Key to the demonstrations file for use with few-shot prompting.
        demo_prompt_key: Key to the demonstration prompt to use during evaluation to
            build the few-shot prompt. See `EVALUTE_DEMONSTRATION_PROMPTS` for the
            available options or `list_prompts` for more.
        linearisation_method: How to convert the extract graph into text for evaluation.
        n_evaluations: Number of evaluation rounds per paper for ensemble voting.
        eval_temperature: Temperature for evaluation rounds. Higher values increase
            randomness in the LLM responses.
        batch_size: Number of items per batch.
        sources: What kinds of related paper sources to use.
        cache_dir: Directory for graph extraction cache.
        no_cache: If True, ignore cache and regenerate graphs.
        use_abstracts: If True, use raw abstracts instead of GPT summaries for
            related papers.
        max_main_text_tokens: If set, truncate the paper's main text to this many
            tokens before inserting it into the prompt.

    Returns:
        None. The output is saved to `output_dir`.
    """
    params = get_params()
    logger.info(render_params(params))

    rng = random.Random(seed)

    dotenv.load_dotenv()

    client = LLMClient.new_env(model=model, seed=seed, temperature=temperature)

    if "gemini" in model:
        # Maximum batch size for Gemini is 25 because there's a hard limit on the number
        # of concurrent requests. That limit is 50, but we're playing it safe here.
        batch_size = min(batch_size, 25)

    papers = sample(
        PromptResult.unwrap(
            load_data(paper_file, PromptResult[PaperWithRelatedSummary])
        ),
        limit_papers,
        rng,
    )

    eval_prompt, graph_prompt = get_prompts(eval_prompt_key, graph_prompt_key)

    demonstrations = get_demonstrations(demonstrations_key, demo_prompt_key)
    save_prompt_templates(output_dir, eval_prompt, demonstrations_key, demo_prompt_key)

    # Graph extraction cache
    cached_graphs: dict[str, Graph] = {}
    cache_key = compute_cache_key(
        model=model,
        temperature=temperature,
        graph_prompt_key=graph_prompt_key,
        seed=seed,
        input_file=paper_file,
    )
    cache_path = cache_dir / cache_key

    if not no_cache and (loaded_graphs := load_cached_graphs(cache_path)):
        cached_graphs = dict(loaded_graphs)

    output_intermediate_file, papers_remaining = init_remaining_items(
        GraphResult, output_dir, continue_papers_file, papers, continue_
    )

    with Timer() as timer:
        results, new_graphs = await _evaluate_papers(
            client,
            eval_prompt,
            graph_prompt,
            papers_remaining.remaining,
            output_intermediate_file,
            demonstrations,
            linearisation_method,
            n_evaluations,
            eval_temperature,
            batch_size,
            sources,
            cached_graphs,
            use_abstracts=use_abstracts,
            max_main_text_tokens=max_main_text_tokens,
        )

    # Save newly extracted graphs to cache
    _update_graph_cache(
        cache_path,
        cached_graphs,
        new_graphs,
        graph_prompt_key,
        model,
        paper_file,
        seed,
        temperature,
    )

    logger.info(f"Time elapsed: {timer.human}")
    logger.info(f"Total cost: ${results.cost:.10f}")

    results_all = seqcat(papers_remaining.done, results.result)
    results_items = [r.paper for r in PromptResult.unwrap(results_all)]

    logger.info("Metrics\n%s", display_regular_negative_macro_metrics(results_items))
    logger.info("Calls made: %d", client.calls_made)
    logger.info("Tokens used: %d", client.tokens_used)

    save_data(output_dir / "result.json.zst", results_all)
    save_data(output_dir / "params.json", params)
    save_data(
        output_dir / "metrics.json",
        calculate_paper_metrics(results_items, cost=results.cost),
        compress=Compress.NONE,
    )

    if len(results_all) != len(papers):
        logger.warning(
            "Some papers are missing from the output. Input: %d. Output: %d.",
            len(papers),
            len(results_all),
        )


async def _evaluate_papers(
    client: LLMClient,
    eval_prompt: PromptTemplate,
    graph_prompt: PromptTemplate,
    papers: Sequence[PaperWithRelatedSummary],
    output_intermediate_file: Path,
    demonstrations: str,
    linearisation_method: LinearisationMethod,
    n_evaluations: int,
    eval_temperature: float,
    batch_size: int,
    sources: set[PaperSource],
    cached_graphs: dict[str, Graph],
    *,
    use_abstracts: bool = False,
    max_main_text_tokens: int | None = None,
) -> tuple[GPTResult[Sequence[PromptResult[GraphResult]]], dict[str, Graph]]:
    """Evaluate paper novelty using a paper graph and PETER-related papers.

    Args:
        client: LLM client to use GPT.
        eval_prompt: Prompt template for novelty evaluation.
        graph_prompt: Prompt template for graph extraction.
        papers: Annotated PeerRead papers with their summarised graph data.
        output_intermediate_file: File to write new results after paper is evaluated.
        demonstrations: Text of demonstrations for few-shot prompting.
        linearisation_method: How to transform the extract graph into text for
            evaluation.
        n_evaluations: Number of evaluation rounds per paper for ensemble voting.
        eval_temperature: Temperature for evaluation rounds.
        batch_size: Number of items per batch.
        sources: What kinds of related paper sources to use.
        cached_graphs: Dictionary of paper ID to cached Graph objects.
        use_abstracts: If True, use raw abstracts instead of GPT summaries for
            related papers.
        max_main_text_tokens: If set, truncate the paper's main text to this many
            tokens before inserting it into the prompt.

    Returns:
        Tuple of (evaluation results, newly extracted graphs).
    """
    new_graphs: dict[str, Graph] = {}

    async def evaluate(
        paper: PaperWithRelatedSummary,
    ) -> GPTResult[PromptResult[GraphResult]]:
        result, graph = await evaluate_paper(
            client,
            paper,
            eval_prompt,
            graph_prompt,
            demonstrations,
            linearisation_method,
            n_evaluations,
            eval_temperature,
            sources,
            cached_graphs,
            use_abstracts=use_abstracts,
            max_main_text_tokens=max_main_text_tokens,
        )
        # Track newly extracted graphs (not from cache)
        if graph and not graph.is_empty() and graph.id not in cached_graphs:
            new_graphs[graph.id] = graph
        await append_intermediate_result_async(output_intermediate_file, result.result)
        return result

    results = gpt_sequence(
        await batch_map_with_progress(evaluate, papers, batch_size, name="papers")
    )
    return results, new_graphs


async def _run_evaluation_rounds(
    client: LLMClient,
    eval_type: type[GPTStructuredRaw | GPTFull],
    system_prompt: str,
    user_prompt: str,
    n_evaluations: int,
    eval_temperature: float,
) -> GPTResult[list[GPTStructuredRaw | GPTFull]]:
    """Run N evaluation rounds and return valid evaluations.

    Args:
        client: LLM client for API calls.
        eval_type: Type of evaluation to run.
        system_prompt: System prompt for evaluation.
        user_prompt: User prompt for evaluation.
        n_evaluations: Number of evaluation rounds.
        eval_temperature: Temperature for evaluation rounds.

    Returns:
        GPTResult containing list of valid evaluations only.
    """
    eval_tasks = [
        client.run(
            eval_type,
            system_prompt,
            user_prompt,
            temperature=eval_temperature,
        )
        for _ in range(n_evaluations)
    ]

    all_evals = gpt_sequence(await asyncio.gather(*eval_tasks))
    return all_evals.map(
        lambda evals: [eval_ for eval_ in evals if eval_ and eval_.is_valid()]
    )


def _handle_no_valid_evaluations(
    paper: PaperWithRelatedSummary,
    cost: float,
) -> GPTResult[PaperResult]:
    """Handle the case where no valid evaluations were obtained.

    Args:
        paper: The paper being evaluated.
        cost: The cost from the failed evaluation attempts.

    Returns:
        GPTResult with error PaperResult.
    """
    logger.warning(f"Paper '{paper.title}': no valid evaluation results")
    return GPTResult(
        result=PaperResult.from_s2peer(
            paper=paper.paper.paper,
            y_pred=0,
            rationale_pred=RATIONALE_ERROR,
            structured_evaluation=None,
        ),
        cost=cost,
    )


def _handle_ensemble_evaluations(
    paper: PaperWithRelatedSummary,
    valid_evals: GPTResult[Sequence[GPTStructuredRaw | GPTFull]],
) -> GPTResult[PaperResult]:
    """Handle evaluations with ensemble voting.

    Only values of types in `GPTPreConfidence` are used. The other types don't support
    a `confidence` field, so they are discarded. In practice, only GPTStructuredRaw and
    GPTFull will be passed to this.

    Args:
        paper: The paper being evaluated.
        valid_evals: Valid evaluation results.

    Returns:
        GPTResult with ensemble PaperResult.
    """
    # All evaluations are already GPTPreConfidence (GPTFull | GPTStructuredRaw)
    structured_evaluations = valid_evals.map(list)
    if not structured_evaluations.result:
        raise ValueError("No valid evaluations for ensemble aggregation.")

    # Aggregate evaluations using median and TF-IDF
    aggregated_eval = structured_evaluations.map(aggregate_ensemble_evaluations)
    fixed_label = fix_evaluated_rating(aggregated_eval.result).label

    return aggregated_eval.map(
        lambda s: PaperResult.from_s2peer(
            paper=paper.paper.paper,
            y_pred=fixed_label,
            rationale_pred=s.rationale,
            structured_evaluation=s if isinstance(s, GPTStructured) else None,
            confidence=s.confidence,
        )
    )


async def extract_graph(
    client: LLMClient,
    eval_prompt: PromptTemplate,
    graph_prompt: PromptTemplate,
    paper: PaperWithRelatedSummary,
    cached_graphs: dict[str, Graph],
) -> GPTResult[Graph]:
    """Extract graph from paper if needed by the evaluation prompt.

    Args:
        client: LLM client for API calls.
        eval_prompt: Evaluation prompt template to check if graph is needed.
        graph_prompt: Graph prompt template for extraction.
        paper: Paper with related papers and summaries.
        cached_graphs: Dictionary of paper ID to cached Graph objects.

    Returns:
        GPTResult containing the extracted graph or empty graph.
    """
    if "graph" in eval_prompt.name:
        # Check cache first using paper's title+abstract hash
        paper_id = hashstr(paper.title + paper.abstract)
        if paper_id in cached_graphs:
            logger.debug("Using cached graph for '%s'", paper.title[:50])
            return gpt_unit(cached_graphs[paper_id])

        graph_prompt_text = format_graph_template(graph_prompt, paper.paper)
        return await extract_graph_core(
            client,
            get_graph_type(graph_prompt.type_name),
            graph_prompt.system,
            graph_prompt_text,
            paper.title,
            paper.abstract,
        )
    else:
        return gpt_unit(Graph.empty())


async def evaluate_paper(
    client: LLMClient,
    paper: PaperWithRelatedSummary,
    eval_prompt: PromptTemplate,
    graph_prompt: PromptTemplate,
    demonstrations: str,
    linearisation_method: LinearisationMethod,
    n_evaluations: int,
    eval_temperature: float,
    sources: set[PaperSource],
    cached_graphs: dict[str, Graph],
    *,
    use_abstracts: bool = False,
    max_main_text_tokens: int | None = None,
) -> tuple[GPTResult[PromptResult[GraphResult]], Graph]:
    """Evaluate a single paper's novelty using graph extraction and related papers.

    Args:
        client: LLM client for API calls.
        paper: Paper with related papers and summaries.
        eval_prompt: Prompt template for evaluation.
        graph_prompt: Prompt template for graph extraction.
        demonstrations: Text of demonstrations for few-shot prompting.
        linearisation_method: How to convert graph to text.
        n_evaluations: Number of evaluation rounds per paper for ensemble voting.
        eval_temperature: Temperature for evaluation rounds.
        sources: Which related paper sources to include.
        cached_graphs: Dictionary of paper ID to cached Graph objects.
        use_abstracts: If True, use raw abstracts instead of GPT summaries for
            related papers.
        max_main_text_tokens: If set, truncate the paper's main text to this many
            tokens before inserting it into the prompt.

    Returns:
        Tuple of (GraphResult with evaluation wrapped in PromptResult and GPTResult, Graph).
    """
    # Extract graph if needed
    graph = await extract_graph(client, eval_prompt, graph_prompt, paper, cached_graphs)

    # Prepare evaluation prompt
    eval_prompt_text = build_eval_prompt_text(
        eval_prompt,
        paper,
        graph.result,
        demonstrations,
        linearisation_method,
        sources,
        use_abstracts=use_abstracts,
        max_main_text_tokens=max_main_text_tokens,
    )

    if eval_prompt.type_name == "GPTStructured":
        eval_type: type[GPTStructuredRaw | GPTFull] = GPTStructuredRaw
    else:
        eval_type = GPTFull

    # We want deterministic results if we're not doing multi-sampling
    if n_evaluations == 1:
        if eval_temperature != 0:
            logger.debug(
                "Overriding eval_temperature from %s to 0 for deterministic single"
                " evaluation",
                eval_temperature,
            )
        eval_temperature = 0

    valid_evals = await _run_evaluation_rounds(
        client,
        eval_type,
        eval_prompt.system,
        eval_prompt_text,
        n_evaluations,
        eval_temperature,
    )

    if not valid_evals.result:
        paper_result = _handle_no_valid_evaluations(paper, valid_evals.cost)
    else:
        # Handle evaluations with ensemble
        paper_result = _handle_ensemble_evaluations(paper, valid_evals)

    result = graph.lift(
        paper_result,
        lambda g, r: PromptResult(
            item=GraphResult.from_annotated(
                annotated=paper,
                result=r,
                graph=g,
            ),
            prompt=eval_prompt.with_user(eval_prompt_text),
        ),
    )
    return result, graph.result


def format_graph_template(
    prompt: PromptTemplate, paper: PeerReadAnnotated, *, bibliography: str = ""
) -> str:
    """Format graph extraction template using annotated paper.

    Args:
        prompt: Graph extraction prompt template.
        paper: Annotated paper data.
        bibliography: Optional bibliography text to append to the main text.
    """
    main_text = paper.paper.main_text
    if bibliography:
        main_text = f"{main_text}\n\nBibliography:\n{bibliography}"
    return prompt.template.format(
        title=paper.title,
        abstract=paper.abstract,
        main_text=main_text,
        primary_areas=", ".join(PRIMARY_AREAS),
    )


def get_prompts(
    eval_prompt_key: str,
    graph_prompt_key: str,
    *,
    require_eval_type: str | None = None,
) -> tuple[PromptTemplate, PromptTemplate]:
    """Retrieve and validate evaluation and graph extraction prompts.

    Both must have system prompts. Optionally checks the eval prompt type_name.

    Args:
        eval_prompt_key: Key for evaluation prompt template.
        graph_prompt_key: Key for graph extraction prompt template.
        require_eval_type: If set, require eval prompt type_name to match.

    Returns:
        Tuple of (eval_prompt, graph_prompt).

    Raises:
        ValueError: If prompts are missing system prompts or type check fails.
    """
    eval_prompt = GRAPH_EVAL_USER_PROMPTS[eval_prompt_key]
    if not eval_prompt.system:
        raise ValueError(
            f"Eval prompt {eval_prompt.name!r} does not have a system prompt."
        )
    if require_eval_type and eval_prompt.type_name != require_eval_type:
        raise ValueError(
            f"Eval prompt {eval_prompt.name!r} has type {eval_prompt.type_name!r},"
            f" expected {require_eval_type!r}."
        )

    graph_prompt = GRAPH_EXTRACT_USER_PROMPTS[graph_prompt_key]
    if not graph_prompt.system:
        raise ValueError(
            f"Graph prompt {graph_prompt.name!r} does not have a system prompt."
        )

    return eval_prompt, graph_prompt


def build_eval_prompt_text(
    prompt: PromptTemplate,
    paper: PaperWithRelatedSummary,
    graph: Graph,
    demonstrations: str,
    method: LinearisationMethod = LinearisationMethod.TOPO,
    sources: set[PaperSource] | None = None,
    *,
    use_abstracts: bool = False,
    max_main_text_tokens: int | None = None,
) -> str:
    """Build the final user prompt text for a paper evaluation.

    Most prompts use ``format_eval_template``, which populates a shared set of
    template variables (title, abstract, graph, related papers, etc.).  Some
    baselines need a different formatter because they use different template
    variables:

    * **sc4anm** — uses ``format_sc4anm_template``, which classifies the
      paper's sections into IMRaD categories and populates ``{ird_sections}``
      with the Introduction + Results + Discussion text (truncated to 2 000
      tokens each).  It does not use graph, related-paper, or abstract
      variables.

    * **rag-novelty** — uses ``format_rag_novelty_template``, which selects
      the top-5 related papers by similarity score (flattened across sources),
      formats them as a numbered list, and computes the average publication
      year for the date-averaging heuristic.

    Args:
        prompt: Evaluation prompt template.
        paper: Paper with related papers and summaries.
        graph: Extracted paper graph.
        demonstrations: Text of demonstrations for few-shot prompting.
        method: How to convert graph to text.
        sources: Which related paper sources to include.
        use_abstracts: If True, use raw abstracts instead of GPT summaries for
            related papers.
        max_main_text_tokens: If set, truncate the paper's main text to this many
            tokens before inserting it into the prompt.
    """
    if prompt.name.startswith("sc4anm"):
        return format_sc4anm_template(prompt, paper, demonstrations)

    if prompt.name.startswith("rag-novelty"):
        return format_rag_novelty_template(prompt, paper, demonstrations)

    return format_eval_template(
        prompt,
        paper,
        graph,
        demonstrations,
        method,
        sources,
        use_abstracts=use_abstracts,
        max_main_text_tokens=max_main_text_tokens,
    )


def format_eval_template(
    prompt: PromptTemplate,
    paper: PaperWithRelatedSummary,
    graph: Graph,
    demonstrations: str,
    method: LinearisationMethod = LinearisationMethod.TOPO,
    sources: set[PaperSource] | None = None,
    *,
    use_abstracts: bool = False,
    max_main_text_tokens: int | None = None,
) -> str:
    """Format evaluation template using the paper graph and PETER-queried related papers.

    Args:
        prompt: Evaluation prompt template.
        paper: Paper with related papers and summaries.
        graph: Extracted paper graph.
        demonstrations: Text of demonstrations for few-shot prompting.
        method: How to convert graph to text.
        sources: Which related paper sources to include.
        use_abstracts: If True, use raw abstracts instead of GPT summaries for
            related papers.
        max_main_text_tokens: If set, truncate the paper's main text to this many
            tokens before inserting it into the prompt.
    """
    if sources is None:
        sources = set(PaperSource)

    main_text = paper.paper.paper.main_text()
    if max_main_text_tokens is not None:
        main_text = truncate_text(main_text, max_main_text_tokens)

    related = [p for p in paper.related if p.source in sources]
    return prompt.template.format(
        title=paper.title,
        abstract=paper.abstract,
        demonstrations=demonstrations,
        positive=format_related(
            (p for p in related if p.polarity is pr.ContextPolarity.POSITIVE),
            use_abstracts=use_abstracts,
        ),
        negative=format_related(
            (p for p in related if p.polarity is pr.ContextPolarity.NEGATIVE),
            use_abstracts=use_abstracts,
        ),
        graph=graph.to_text(method),
        approval=paper.paper.paper.approval,
        main_text=main_text,
    )


def format_sc4anm_template(
    prompt: PromptTemplate,
    paper: PaperWithRelatedSummary,
    demonstrations: str,
) -> str:
    """Format SC4ANM evaluation template using IMRaD section extraction.

    Classifies paper sections into IMRaD categories by heading matching,
    then formats the Introduction + Results + Discussion combination with
    per-section token truncation (500 tokens each).

    Args:
        prompt: SC4ANM evaluation prompt template (expects ``{ird_sections}``).
        paper: Paper with parsed sections.
        demonstrations: Text of demonstrations for few-shot prompting.
    """
    return prompt.template.format(
        title=paper.title,
        abstract=paper.abstract,
        demonstrations=demonstrations,
        ird_sections=format_ird_sections(classify_sections(paper.paper.paper.sections)),
    )


def format_rag_novelty_template(
    prompt: PromptTemplate,
    paper: PaperWithRelatedSummary,
    demonstrations: str,
) -> str:
    """Format RAG-Novelty evaluation template with top-K retrieved papers.

    Selects the top-5 related papers by similarity score (flattened across
    citation and semantic sources), formats them as a numbered list, and
    computes the average publication year for the date-averaging heuristic.

    Args:
        prompt: RAG-Novelty prompt template (expects ``{retrieved_papers}``
            and ``{year_context}``).
        paper: Paper with PETER-collected related papers.
        demonstrations: Text of demonstrations for few-shot prompting.
    """
    from paper.baselines.rag_novelty import format_rag_novelty_context
    from paper.baselines.rag_novelty_original import original_context

    papers_text, year_context = format_rag_novelty_context(paper.related)
    avg_similarity, avg_date = original_context(paper.paper.paper.year, paper.related)
    return prompt.template.format(
        title=paper.title,
        abstract=paper.abstract,
        demonstrations=demonstrations,
        retrieved_papers=papers_text,
        year_context=year_context,
        avg_similarity=avg_similarity,
        avg_date=avg_date,
    )


def format_related(
    related: Iterable[PaperRelatedSummarised],
    *,
    use_abstracts: bool = False,
) -> str:
    """Build prompt from related papers IDs, titles, sources, and summaries.

    Args:
        related: Related papers to format.
        use_abstracts: If True, use the paper's raw abstract instead of the
            GPT-generated summary.
    """
    label = "Abstract" if use_abstracts else "Summary"
    return "\n\n".join(
        f"ID: {paper.paper_id}\nTitle: {paper.title}\nSource: {paper.source.value}\n{label}: {paper.abstract if use_abstracts else paper.summary}\n"
        for paper in related
    )


def render_prompt_template(prompt: PromptTemplate, demonstrations: str = "") -> str:
    """Render prompt template with placeholder values for paper-specific fields.

    This creates a complete prompt text with all template fragments substituted
    but paper-specific data replaced with placeholders. Useful for comparing
    prompts across experiments.
    """
    # Get all template variable names
    template_vars = [
        fname for _, fname, _, _ in string.Formatter().parse(prompt.template) if fname
    ]

    # Create placeholder values for each variable
    # Demonstrations get special treatment; everything else becomes [VARIABLE_NAME]
    placeholders = {
        var: demonstrations if var == "demonstrations" else f"[{var.upper()}]"
        for var in template_vars
    }

    return prompt.template.format(**placeholders)


def save_prompt_templates(
    output_dir: Path,
    prompt: PromptTemplate,
    demonstrations_key: str | None,
    demo_prompt_key: str,
) -> None:
    """Save rendered prompt templates to output directory.

    Saves two versions:
    - prompt_template.txt: Template without demonstrations
    - prompt_template_with_demos.txt: Template with demonstrations included
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get demonstrations
    demonstrations = get_demonstrations(demonstrations_key, demo_prompt_key)

    # Render without demonstrations
    template_without_demos = render_prompt_template(
        prompt, demonstrations="[DEMONSTRATIONS]"
    )
    (output_dir / "prompt_template.txt").write_text(
        f"System Prompt:\n{prompt.system}\n\n"
        f"User Prompt Template:\n{template_without_demos}\n"
    )

    # Render with demonstrations
    template_with_demos = render_prompt_template(prompt, demonstrations=demonstrations)
    (output_dir / "prompt_template_with_demos.txt").write_text(
        f"System Prompt:\n{prompt.system}\n\n"
        f"User Prompt Template:\n{template_with_demos}\n"
    )

    logger.debug(f"Saved prompt templates to {output_dir / 'prompt_template*.txt'}")


@app.command(help="List available prompts.")
def prompts(
    detail: Annotated[bool, typer.Option(help="Show full prompt text.")] = False,
) -> None:
    """Print the available prompt names, and optionally, the full prompt text."""
    for title, prompts in [
        ("GRAPH EXTRACTION", GRAPH_EXTRACT_USER_PROMPTS),
        ("GRAPH PAPER EVALUATION", GRAPH_EVAL_USER_PROMPTS),
    ]:
        print_prompts(title, prompts, detail=detail)


if __name__ == "__main__":
    app()
