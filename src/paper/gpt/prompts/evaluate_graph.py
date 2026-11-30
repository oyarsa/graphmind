"""Prompts for evaluating paper novelty using graph summaries."""

from paper.gpt.prompts import PromptTemplate
from paper.gpt.prompts._shared import (
    EVAL_SCALE,
    EVAL_SCALE_BALANCED,
    EVAL_SCALE_STRUCTURED,
    GRAPH_INTRO,
    NOVELTY_5,
    RATIONALE_NO_RELATED,
    RATIONALE_NO_RELATED_BALANCED,
    RATIONALE_STRUCTURED,
    RELATED_INTRO,
    RELATED_WITH_IDS,
)

FULL_GRAPH = PromptTemplate(
    name="full-graph",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, give it a novelty rating.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

{EVAL_SCALE}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
Output:
""",
)

ONLY_GRAPH = PromptTemplate(
    name="only-graph",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, give it a novelty rating.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

{EVAL_SCALE}

#####
{{demonstrations}}

-Data-
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
Output:
""",
)

TITLE_GRAPH = PromptTemplate(
    name="title-graph",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, give it a novelty rating.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

{EVAL_SCALE}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
Output:
""",
)

RELATED = PromptTemplate(
    name="related",
    type_name="GPTStructured",
    system="""\
Evaluate a paper's novelty based on its abstract and related work.
""",
    template=f"""
You are evaluating a scientific paper's novelty based only on its abstract and related papers.

The related papers are split into:
- "Supporting" papers: work that builds on similar ideas or methods
- "Contrasting" papers: work that takes different approaches to similar problems

Read the abstract carefully to understand what the paper claims to contribute. Then check \
if any related papers describe the same contribution. Key points:

1. Focus on WHAT THE ABSTRACT CLAIMS as the contribution. Trust the authors' description \
of what they did.

2. Related papers provide context. Their existence shows this is an active research area, \
which is normal and expected. They only reduce novelty if they describe essentially the \
same contribution.

3. Topic similarity ≠ lack of novelty. Many papers study similar topics but make different \
contributions (e.g., different methods, applications, insights, or problem formulations).

4. Look for the specific claim: "We propose X", "We show Y", "We introduce Z". Does a \
related paper already propose/show/introduce that same X/Y/Z?

{RATIONALE_STRUCTURED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

SEMANTIC_ONLY = PromptTemplate(
    name="semantic-only",
    type_name="GPTStructured",
    system="""\
Given the following target paper, a summary and semantically similar papers, provide \
a structured novelty evaluation on a 1-5 scale.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and semantically similar papers found \
through search.

{GRAPH_INTRO}

The related papers were found through semantic similarity search. Note that semantic \
search may return papers that are only tangentially related or share surface-level \
similarities without being directly comparable work. Be cautious about using semantic \
matches as strong evidence against novelty - focus on whether the papers actually \
address the same core problem with the same approach.

{RELATED_WITH_IDS}

Evaluate the paper's novelty, but be aware that semantic similarity does not imply \
lack of novelty. A paper can be highly novel even if semantically similar papers exist, \
as long as its core contributions are meaningfully different.

{RATIONALE_STRUCTURED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

SANS = PromptTemplate(
    name="sans",
    type_name="GPTStructured",
    system="""\
Given a paper's title and abstract, provide a structured novelty evaluation. This \
evaluation uses only the paper's own content without any related papers or graph summary.
""",
    template=f"""
The following data contains information about a scientific paper. It includes only the \
paper's title and abstract.

Based solely on the title and abstract, evaluate the paper's novelty. Consider:
- What problem or question is being addressed?
- What methods or approaches are proposed?
- How significant do the contributions appear to be?

You do not have access to related papers, so base your assessment purely on how the \
paper presents its contributions and how novel the described approach sounds.

{RATIONALE_NO_RELATED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

#####
""",
)

# Balanced version of sans without conservative bias - for models that predict too conservatively
SANS_BALANCED = PromptTemplate(
    name="sans-balanced",
    type_name="GPTStructured",
    system="""\
Given a paper's title and abstract, provide a structured novelty evaluation. This \
evaluation uses only the paper's own content without any related papers or graph summary.
""",
    template=f"""
The following data contains information about a scientific paper. It includes only the \
paper's title and abstract.

Based solely on the title and abstract, evaluate the paper's novelty. Consider:
- What problem or question is being addressed?
- What methods or approaches are proposed?
- How significant do the contributions appear to be?

You do not have access to related papers, so base your assessment purely on how the \
paper presents its contributions and how novel the described approach sounds.

{RATIONALE_NO_RELATED_BALANCED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

#####
""",
)

NOREL_GRAPH = PromptTemplate(
    name="norel-graph",
    type_name="GPTStructured",
    system="""\
Given the following target paper and its graph summary, provide a structured novelty \
evaluation based solely on the paper's own content.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, abstract, and a summary of its key points extracted as a graph.

{GRAPH_INTRO}

Note: This evaluation does NOT include related papers - only the main paper's content \
and graph summary are available.

Based solely on the paper's content and graph summary, evaluate how novel the described \
approach and contributions appear to be.

{RATIONALE_NO_RELATED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

Paper summary:
{{graph}}

#####
""",
)

FULL_GRAPH_POSITIVE = PromptTemplate(
    name="full-graph-positive",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers supporting \
the main paper, give it a novelty rating.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

The related papers support the main paper, i.e. they corroborate the paper's ideas, methods, \
approach, etc. Use these related papers to understand the context around the main paper, \
so you know what other works exist in comparison with the main paper.

{EVAL_SCALE}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

#####
Output:
""",
)

FULL_GRAPH_NEGATIVE = PromptTemplate(
    name="full-graph-negative",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers \
contrasting the main paper, give it a novelty rating.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

The related papers contrast the main paper, i.e. they go against the main paper's \
ideas. Use these related papers to understand the context around the main paper, \
so you know what other works exist in comparison with the main paper.

{EVAL_SCALE}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
Output:
""",
)

ATTRIBUTION_GRAPH = PromptTemplate(
    name="attribution-graph",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, give it a novelty rating.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}
#####

Based on this, evaluate the paper's novelty on a 1-5 scale:
{NOVELTY_5}

Be very thorough. When in doubt, tend towards lower ratings.

For each related paper, assign a code to them. When discussing related papers in the \
rationale, be specific and use the paper's code. After the rationale, add a references \
section with the code and name for each paper. For brevity, don't use the paper names \
in the rationale, only the code. Make sure that all referenced papers appear in the \
references section.

First, generate the rationale for your novelty rating, then give the final rating (1-5).
""",
)

FULL_GRAPH_BASIC = PromptTemplate(
    name="full-graph-basic",
    type_name="GPTFull",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, give it a novelty rating \
on a 1-5 scale.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

{EVAL_SCALE}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
Output:
""",
)

FULL_GRAPH_STRUCTURED = PromptTemplate(
    name="full-graph-structured",
    type_name="GPTStructured",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, provide a structured \
novelty evaluation on a 1-5 scale.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

{RELATED_WITH_IDS}

{EVAL_SCALE_STRUCTURED}

If the paper approval decision is "True", the novelty rating should be 4 or 5 (novel).

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}
Approval decision: {{approval}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

FULL_GRAPH_BALANCED = PromptTemplate(
    name="full-graph-balanced",
    type_name="GPTStructured",
    system="""\
Given the following target paper, a summary and a selection of related papers separated \
by whether they're supporting or contrasting the main paper, provide a structured \
novelty evaluation.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, a summary of its key points and some related papers.

{GRAPH_INTRO}

{RELATED_INTRO}

{RELATED_WITH_IDS}

{EVAL_SCALE_BALANCED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

Paper summary:
{{graph}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

# Related-only version using Full's evaluation framework (no graph summary)
RELATED_STRUCTURED = PromptTemplate(
    name="related-structured",
    type_name="GPTStructured",
    system="""\
Given the following target paper and a selection of related papers separated by whether \
they're supporting or contrasting the main paper, provide a structured novelty evaluation.
""",
    template=f"""
The following data contains information about a scientific paper. It includes the \
main paper's title, abstract and some related papers. Note: No detailed paper summary \
is available for this evaluation.

{RELATED_INTRO}

{RELATED_WITH_IDS}

{EVAL_SCALE_BALANCED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

DEBUG_RANDOM = PromptTemplate(
    name="debug-random",
    type_name="GPTFull",
    system="""\
Give a novelty rating for the following paper on a 1-5 scale, and explain your decision.
""",
    template="""
The following data contains information about a scientific paper. It includes the \
paper's title and abstract.

Assign a random label between 1 and 5. Your rationale should be "debug".

#####
{demonstrations}

-Data-
Title: {title}
Abstract: {abstract}

#####
Output:
""",
)

SIMPLE_BASIC = PromptTemplate(
    name="simple-basic",
    type_name="GPTStructured",
    system="""\
Given a paper title and abstract along with related papers found through semantic search, \
provide a structured novelty evaluation for this paper.
""",
    template=f"""
The following data contains information about a paper that needs novelty assessment. It includes \
the paper's title and abstract, along with related papers discovered through semantic search.

The related papers are ordered by relevance and include both supporting papers (those with \
similar research directions or methods) and contrasting papers (those with different approaches \
to similar problems). Use these related papers to understand the research landscape and assess \
whether the target paper presents novel contributions.

{RELATED_WITH_IDS}

Based on this information, evaluate the paper's novelty on a 1-5 scale. Be thorough in your \
assessment and when in doubt, tend towards lower ratings.

Provide your evaluation in structured format with:
1. A brief summary of the paper's main contributions and approach based on the title and abstract
2. Specific evidence from related papers that supports the paper's novelty (up to 5 items)
   - For each piece of evidence, include the paper ID and title it comes from
   - Quote or paraphrase the specific finding that supports novelty
   - Indicate that this is a search-based related paper
3. Specific evidence from related papers that contradicts the paper's novelty (up to 5 items)
   - For each piece of evidence, include the paper ID and title it comes from
   - Quote or paraphrase the specific finding that contradicts novelty
   - Indicate that this is a search-based related paper
4. Key technical comparisons that influenced your decision
5. Your final assessment and conclusion about the paper's novelty
6. A novelty rating from 1 to 5:
{NOVELTY_5}

IMPORTANT: When creating evidence items, structure them as:
- text: The evidence text describing the finding
- paper_id: The ID of the paper (if available)
- paper_title: The title of the paper
- source: "search" to indicate this paper was found through semantic search

#####
{{demonstrations}}

-Data-
Title: {{title}}

Abstract: {{abstract}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

FULL_TEXT = PromptTemplate(
    name="full-text",
    type_name="GPTStructured",
    system="""\
Given the full text of a scientific paper and a selection of related papers, provide \
a structured novelty evaluation on a 1-5 scale.
""",
    template=f"""
The following data contains the full text of a scientific paper and some related papers.

{RELATED_INTRO}

{RELATED_WITH_IDS}

{EVAL_SCALE_BALANCED}

#####
{{demonstrations}}

-Data-
Title: {{title}}

Full paper text:
{{main_text}}

Supporting papers:
{{positive}}

Contrasting papers:
{{negative}}

#####
""",
)

FULL_TEXT_ONLY = PromptTemplate(
    name="full-text-only",
    type_name="GPTStructured",
    system="""\
Given the full text of a scientific paper, provide a structured novelty evaluation \
on a 1-5 scale. No related papers are available.
""",
    template=f"""
The following data contains the full text of a scientific paper.

Based solely on the paper's content, evaluate how novel the described approach and
contributions appear to be. You do not have access to related papers, so base your
assessment purely on how the paper presents its contributions.

{RATIONALE_NO_RELATED_BALANCED}

#####
{{demonstrations}}

-Data-
Title: {{title}}

Full paper text:
{{main_text}}

#####
""",
)

SC4ANM = PromptTemplate(
    name="sc4anm",
    type_name="GPTStructured",
    system="""\
You are a scientific paper reviewer. Based on the following sections \
of an academic paper, predict its novelty score.""",
    template=f"""\
The following data contains key sections (Introduction, Results, Discussion) \
of a scientific paper. These are the sections most relevant to assessing the \
paper's novelty.

Based solely on the paper's section content, evaluate its novelty. You do not \
have access to related papers, so base your assessment purely on how the paper \
presents its contributions.

{RATIONALE_NO_RELATED_BALANCED}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

{{ird_sections}}

#####
""",
)

RAG_NOVELTY = PromptTemplate(
    name="rag-novelty",
    type_name="GPTStructured",
    system="""\
You are a scientific paper reviewer assessing the novelty of a research paper. \
You have been provided with several related papers retrieved from the \
literature to help inform your assessment.""",
    template=f"""\
The following data contains a target paper and related papers retrieved by \
similarity to the target paper's abstract. Use the related papers to inform \
your novelty assessment.

{EVAL_SCALE_BALANCED}

After forming your initial assessment, reflect on whether you may be over- or \
under-estimating novelty given the evidence from the related papers.

{{year_context}}

#####
{{demonstrations}}

-Data-
Title: {{title}}
Abstract: {{abstract}}

Retrieved Related Papers:
{{retrieved_papers}}

#####
""",
)

RAG_NOVELTY_ORIGINAL = PromptTemplate(
    name="rag-novelty-original",
    type_name="GPTStructured",
    system="""\
You are an advanced language model tasked with determining the novelty of a \
research paper based on its title and abstract. Similar abstracts were retrieved \
from a database of earlier papers. You are given the average cosine similarity \
and the average publication date of the retrieved documents as additional \
context. Consider that papers whose retrieved documents have a later or more \
recent average date are generally more novel.""",
    template=f"""\
Evaluate the novelty of the paper below. Consider the following aspects:
Novelty of Methodology: Are the methods used new and innovative?
Surprisingness of Findings: Are the findings unexpected or counterintuitive?
Impact on Existing Knowledge: How does the research challenge or expand current \
scientific understanding?
Potential for Future Research: Does the paper open up new directions for research?

Base your assessment on the content of the title and abstract, as well as the \
contextual information from the average published dates of the retrieved documents.

{EVAL_SCALE_BALANCED}

#####
{{demonstrations}}

-Data-
Paper Average Cosine Similarity (higher is better): {{avg_similarity}}
Paper Average Contextual Date (more recent is better): {{avg_date}}
Paper Title: {{title}}
Paper Abstract: {{abstract}}

#####
""",
)

GRAPH_EVAL_USER_PROMPTS = {
    "full-graph": FULL_GRAPH,
    "only-graph": ONLY_GRAPH,
    "title-graph": TITLE_GRAPH,
    "related": RELATED,
    "related-structured": RELATED_STRUCTURED,
    "semantic-only": SEMANTIC_ONLY,
    "sans": SANS,
    "sans-balanced": SANS_BALANCED,
    "norel-graph": NOREL_GRAPH,
    "full-graph-positive": FULL_GRAPH_POSITIVE,
    "full-graph-negative": FULL_GRAPH_NEGATIVE,
    "attribution-graph": ATTRIBUTION_GRAPH,
    "full-graph-basic": FULL_GRAPH_BASIC,
    "full-graph-structured": FULL_GRAPH_STRUCTURED,
    "full-graph-balanced": FULL_GRAPH_BALANCED,
    "debug-random": DEBUG_RANDOM,
    "simple-basic": SIMPLE_BASIC,
    "full-text": FULL_TEXT,
    "full-text-only": FULL_TEXT_ONLY,
    "sc4anm": SC4ANM,
    "rag-novelty": RAG_NOVELTY,
    "rag-novelty-original": RAG_NOVELTY_ORIGINAL,
}
