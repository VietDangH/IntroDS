# Organizing scientific literature around a topic

**Executive summary · 12–13 December 2026 · Research only**

[Read the research proposal](research_proposal.md) · [Inspect the evidence](05_exploratory_data_analysis.md) · [Review the evaluation plan](10_evaluation_framework.md)

**Recommendation.** Study whether the same papers should be grouped differently when the research question changes. Let papers belong to several directions when each membership has support. Evaluate discovery and organization separately, then together. Restrict every displayed paper to the core collection.

Three findings motivate this choice.

1. **A public test is feasible, but its scope is narrow.** Of 10,922 paper–survey pairs placed in [Zhu et al.'s taxonomies](https://aclanthology.org/2025.emnlp-main.788/), 2,697 match a core ID directly (24.69%). These represent 1,605 distinct papers. There are 232 cases in 59 surveys where a paper belongs to two groups and each group has members the other lacks. These are observations of published assignments, not performance scores.
2. **The topic may matter even when the papers stay the same.** Among 3,414 core-paper pairs appearing in multiple surveys, 657 share a direction in one survey and occupy different directions in another. Hold the papers fixed to test whether the topic explains any of those differences. Some may reflect authors' choices or taxonomy depth.
3. **Graph evidence deserves a controlled test.** Just 44.84% of the 5,519,091 recorded references point to core papers. Outside targets can provide shared identities but have no recorded outgoing lists. A single auxiliary target contributes 14.67% of auxiliary shared-reference pair occurrences. Compare against strong text and popularity controls before investing in a graph model.

Organized search and two-stage evaluation already have precedents, including [Knowledge Navigator](https://aclanthology.org/2024.findings-emnlp.516/) and [TaxoBench](https://arxiv.org/abs/2601.12369v6). The research opportunity is to quantify when topic conditioning and an extra membership are justified in an incomplete collection. **Public data can measure agreement with published surveys. They cannot establish that readers learned more.**

If development is later approved, begin with a frozen evaluation split and small text-based controls. Consider a learned pair model only if enough independent survey contexts remain after removing overlap with held-out papers. No final architecture, paper count, training budget or paid service was selected.

## Report guide

| Report | Main question |
|---|---|
| [01 · Dataset understanding](01_dataset_understanding.md) | What can be observed and which paper roles are allowed? |
| [02 · Literature review](02_related_work.md) | Which problems and approaches already exist? |
| [03 · Six closest systems](03_closest_related_work_analysis.md) | How do comparable systems work and what did their evaluations establish? |
| [04 · Dataset and benchmark comparison](04_dataset_and_benchmark_review.md) | Which public annotations, licenses and protocols fit? |
| [05 · Targeted exploratory analysis](05_exploratory_data_analysis.md) | How much graph, text and survey evidence survives? |
| [06 · Preprocessing options](06_preprocessing_proposal.md) | What information should be kept separate and what can wait? |
| [07 · Problem formulation](07_problem_formulation.md) | How should discovery and overlapping organization be defined? |
| [08 · Candidate methods](08_candidate_methods.md) | Which designs are plausible, with or without learning? |
| [09 · Three research ideas](09_proposed_research_ideas.md) | What would falsify each proposal? |
| [10 · Evaluation](10_evaluation_framework.md) | How would missing papers and multiple valid organizations affect scores? |
| [11 · Baselines and controls](11_baselines_and_experimental_design.md) | What comparisons isolate the mechanism? |
| [12 · Future implementation](12_implementation_proposal.md) | What would each stage cost, and when would further complexity be justified? |

The [supplied inspection](../01_dataset_inspection.md) was used only as a factual source. The [diagnostic script](evidence/diagnostics.py) and [observed counts and hashes](evidence/observations.json) document the additional checks. The script requires the same input files on a read-only Colab Drive mount and public release access. It includes hash checks added when consolidating the executed cells. No original data or external benchmark files are redistributed. No system, baseline, production index or model was implemented or trained.
