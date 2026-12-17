# When should a topic change the way scientific papers are grouped?

**Research proposal · 12–13 December 2026**  
[Executive summary and report guide](README.md) · [Evidence and limitations](05_exploratory_data_analysis.md) · [Evaluation protocol](10_evaluation_framework.md)

## Recommendation

Study whether a short topic can guide **both the discovery of eligible papers and the organization of those papers into overlapping research directions**. A reader should be able to see the distinct approaches, find concrete core examples, and see when one work belongs under more than one heading. Keep the final interface open. An initial scientific comparison can use an unordered set of named groups, citations to core records and evidence for assignments. It need not generate a full survey or a learning sequence.

The most informative question is what changes when the reader asks about the same papers from another perspective. For instance, a paper might belong with other work on an evaluation problem in one survey and with a particular model family in another. A global map can retrieve a different neighborhood for each query while always keeping any given pair together. A query-conditioned organizer can change the relationship itself. The latter is justified only if the question contains information that predicts a useful change.

This is a proposal for investigation. It fixes neither the number of papers and groups nor their visual arrangement, training procedure, graph architecture or expenditure. The user has chosen public evidence without new human judgments. Accordingly, the measurable outcome is recovery of documented research organizations and their examples. Reader benefit is the motivation and remains an open validation question.

## Why this is a research question

A topic-to-map product is already possible. [Katz, Levy and Goldberg](https://aclanthology.org/2024.findings-emnlp.516/) retrieve documents, infer soft subtopics, use language models for descriptions and enable further searches. [Eliot](https://arxiv.org/abs/2605.27610) provides text-based groups and publication timelines. [HiGTL](https://arxiv.org/html/2410.03761v2) combines semantic and graph features for hierarchy construction. [TaxoAdapt](https://aclanthology.org/2025.acl-long.1442/) explores several organizing dimensions. [Berry-LR](https://aclanthology.org/2026.emnlp-main.2678/) shows why searches based only on a topic's initial wording can miss parts of a survey bibliography.

Two more studies make the evaluation tractable. [Zhu et al.](https://aclanthology.org/2025.emnlp-main.788/) provide survey taxonomies and a multi-aspect clustering method. A release-level check found that repeated paper IDs can be overwritten by the single-cluster evaluator. [Zhang et al.](https://arxiv.org/abs/2601.12369v6) already compare full discovery with organizing an exact supplied set. Their public representation has one recorded assignment per within-survey paper. That distinction is decisive when the goal includes overlap.

The [broader review](02_related_work.md) and [six system analyses](03_closest_related_work_analysis.md) show that global science maps, query-specific topic induction, graph-augmented search, instruction-conditioned clustering, overlap and representative selection all have precedents. [Waltman et al.](https://doi.org/10.1162/qss_a_00035) also studied non-focal papers as structural information. Simply combining these components is an engineering contribution. A stronger investigation would control which papers are available, observe how much agreement changes with the question and test what evidence justifies a second membership.

## What the data change

The [source report](../01_dataset_inspection.md) describes 130,855 core records in eight venue series over 2010–2026. Every core paper has a title. There are 128,999 nonblank abstracts and no direct labels for direction, relevance, prerequisite, citation purpose or learning outcome. The approved candidate set excludes every outside paper from every displayed role. A core ID can be used for discovery, assignment or representation. An outside ID may contribute structural evidence only.

I checked specific missing statistics through a read-only Drive mount and inspected two public releases in memory. The [audit](05_exploratory_data_analysis.md) changes the design in four ways.

### 1. A strict public test is possible, with substantial attrition

The 156 Zhu survey files include 11,609 inventory entries. Only 10,922 distinct paper–survey instances are actually placed in the taxonomies. Direct ID matching finds 2,697 core instances representing 1,605 distinct works. Each match has supporting external identifiers. A further 57 nonmatches have an alternative candidate under an external key. They remain unresolved in the strict test. The baseline availability is **24.69% of placed instances**.

A second release from Zhang has 1,104 provisional unique title links out of 3,815 entries. Title matching is less reliable. Keep it separate, check shared sources and never average the two percentages as though their identity rules were the same.

| What remains from Zhu's reference structures | Surveys | Paper–survey instances |
|---|---:|---:|
| At least one core paper directly matched | 153 | 2,697 |
| A matched paper assigned to multiple paths | 100 | 413 |
| Its paths contain different core peer sets with at least one peer each | 64 | 280 |
| Both groups contain a paper absent from the other group | 59 | 232 |
| Same two-sided test, restricted to venue years strictly before the survey's arXiv year | 24 | 51 |

These are progressively stronger forms of observable evidence. Repeating a paper under two labels can tell us little when both groups reduce to exactly the same papers after projection. Conversely, a true overlap may become impossible to verify as peers disappear. Report the full sample alongside restricted diagnostics. Never describe 232 cases as 232 independent research topics.

### 2. The same pair is sometimes grouped differently

Across the projected surveys, 3,414 distinct paper pairs occur in at least two sources. **657 pairs share a direct path under one source and occupy different paths under another.** The strongest illustrative contrast involves two surveys on [multimodal benchmarks](https://arxiv.org/abs/2408.08632) and [multimodal evaluation](https://arxiv.org/abs/2411.15296). Even closely related titles can correspond to different granularity.

This creates a natural contrast, not a promise that the difference is recoverable. Changes can arise from authors' priorities, taxonomy depth, the other papers available, different years and ambiguous titles. Identical inputs with conflicting reference views may be irreducibly ambiguous. A valid negative result would place a limit on the value of conditioning a grouping on a short query alone.

### 3. Graph coverage is both large and asymmetric

Of 5,519,091 observed references, 44.84% point to core papers, 48.68% to catalogued outside IDs and 6.48% to uncatalogued IDs. No outside node has an outgoing source row. Every uncatalogued target occurs once and cannot itself connect two core bibliographies. One popular outside ID accounts for 14.67% of all auxiliary pair contributions with multiplicity. A large graph can mostly repeat background evidence.

The largest weak component contains 93.52% of core papers, but 8,144 papers are isolated internally and 14,454 have empty reference lists. Treat empty lists as unknown coverage. In a descriptive sample of 5,000 observed internal references, 43.42% shared no normalized title word of length at least four, compared with 83.50% of matched non-edges. This shows that links and literal wording differ. Whether graph evidence improves scientific organization remains untested.

### 4. The public sample is selective

The collection contains three dedicated vision conference series and no dedicated ACL or EMNLP series. ECCV accounts for 1,784 of the 1,856 blank abstracts. No directly matched Zhu instance lacks an abstract, and only 51 have an empty outgoing array. The 2026 collection is partial. Many matched papers have the same or a later venue year than the survey's first arXiv year. Generalization to title-only records, other publication cultures and emerging work cannot be inferred from these annotations.

## Research design

### Task and alternatives

Given a topic q and core eligibility mask, produce a set of core papers, named directions, potentially many-to-many assignments, and optional representative members with traceable evidence. A relevant paper may remain unassigned when evidence is insufficient. No auxiliary work can become an example. Selection may use title terms, abstracts or recorded references. An explanation can report which text or observed relationship mattered. A recorded link does not establish agreement, intellectual dependence or that a later paper solved an earlier limitation.

The [formulation comparison](07_problem_formulation.md) rules out a ranked list as the only scientific output because it cannot demonstrate organization. It retains ranking as a vital control. A hierarchy is attractive for a broad field, but much of its depth can vanish with missing papers. Dates and links are supportable overlays. Claims about foundational status, historical emergence or pedagogical order require evidence beyond the current tables.

Several approaches remain viable. A document-first design can group a query pool. A global map can rank directions before examining papers. A query-driven topic model can infer document and direction support together. An iterative design can propose research questions and search for evidence. A learned conditional score can reshape groups without changing the pool. [08](08_candidate_methods.md) compares inputs, risks and supervision. The eventual choice should depend on where the error occurs.

### Three experiments, in order of scientific leverage

1. **Hold papers fixed and vary the topic.** Compare unconditional paper similarity, a frozen instruction control and query-weighted span evidence. Use equal paper identities and a common local pool before allowing each source its native pool. Compare the 657 changing pairs with those that stay together or apart. A difference that vanishes when pool size or group density is fixed does not justify a more complex conditional model.
2. **Test when an additional assignment is credible.** Compare hard assignments and ordinary soft memberships with a proposed rule that checks both groups for supporting peers after leaving the target paper out. Compare at equal assignment counts. Distinguish legitimate nested groups, parallel directions, duplicates and unsupported singletons. Loss of small directions is a serious failure even when average agreement rises.
3. **Measure incremental structural evidence.** Only after a text control, add direct links, shared core targets, then outside identities. Test hub controls and a degree-preserving randomized comparison. Separate effects on which papers enter the pool from effects on organizing a fixed pool. A negative result can avoid expensive graph infrastructure.

The [method proposals](09_proposed_research_ideas.md) give mathematical rules, costs and competing explanations. A small supervised contrastive extension is conditional on independent training support. The 43,787 within-survey paper pairs are derived from at most 156 contexts. A single connected group of 138 surveys shares paper identities through chains of overlap. A supervised model can memorize papers, or infer how finely an author divides a field. Neither demonstrates sensitivity to the user's actual question.

## What success would look like

Use public source titles and a separately specified short-topic condition. Withhold source papers, their versions, tables of contents, path labels and member lists from discovery. Match nested development and test blocks by topic family. Purge training pairs sharing held-out identities in a stricter analysis. Reserve illustrated cases for development. For a contrast, both contributing contexts must be held out. Count what remains before fitting anything.

| Question | Primary readout | Guard against a misleading improvement |
|---|---|---|
| Were the papers found? | Share of matched references retrieved, beside share of all placed references retrieved | Show unmatched works and unknown extras. A survey bibliography is incomplete. |
| Did the reader get examples across directions? | Share of surviving directions hit, share of original directions hit and average within-direction recovery | Include a distinct-example check so one bridge paper cannot silently stand for the whole topic. |
| Are the papers grouped as in a published view? | One-to-one group alignment using member-set F1, normalized on both reference and predicted sides | Run on supplied papers, a shared noisy pool and end-to-end output. Keep missed references in the latter denominator. |
| Does overlap improve? | Recovery of multi-group papers and separate peer groups, together with co-membership precision and recall | Match assignment burden and count duplicate or unsupported groups. |
| Does the topic drive change? | Direction of the score change for each repeated pair and false changes on stable pairs | Swap topics and compare with a query-dependent group-density control. |

Do not reduce these criteria to one number. Publish per-survey results, uncertainty by topic family, failure traces and sensitivity to the linkage and time policies. Public assignments can test consistency with documented organizations. They do not judge every additional paper, measure comprehension or license scientific dependency claims. No model judge should stand in for missing human evidence. See [benchmarks](04_dataset_and_benchmark_review.md) and [evaluation details](10_evaluation_framework.md).

### Necessary comparisons and possible contributions

Start with BM25, frozen scientific search, a simple nonnegative text mixture, an Eliot-style adaptation, an ordinary soft organizer and an instruction-conditioned alternative. The released Knowledge Navigator mixture search is inapplicable unchanged to 148 of the 156 directly matched sets because they contain fewer than 50 papers. Keep a feasible small-set adaptation clearly named. Compare map-first organization and reference expansion under the same candidate and display conditions. Use multiple searches or a language model only against controls given equal opportunity. [11](11_baselines_and_experimental_design.md) specifies the sequence, supervision, cost controls and failure criteria.

A rigorous **empirical result** would identify when conditioning or auxiliary identities change recovery under coverage limits. A reproducible **evaluation contribution** could document projection loss and repeated-pair contrasts with an auditable protocol, subject to release terms. A **methodological contribution** would require the additional membership rule or contrastive loss to beat matched simpler explanations on held-out topics. None is currently established as new. An interface combining existing methods would be a useful engineering result in its own right.

## Resources and decisions for review

Sparse CPU work is a sensible starting point. Full weighted reference incidence and its transpose take about 88 MiB in compact arrays. One 768-wide float32 paper matrix needs about 383 MiB. A full core-by-core float32 similarity matrix would require 63.79 GiB. The asymmetry favors local comparisons. A frozen scientific encoder requires 130,855 one-time paper passes and a short encoding per query. A small conditional fit is CPU-feasible in arithmetic terms. Whether it is statistically justified is more uncertain. [12](12_implementation_proposal.md) separates preprocessing, representation construction, training, online inference and evaluation budgets.

The recommended first decision is to accept or revise **agreement with documented research directions under a core-only boundary** as the measurable research target. If accepted, use a static snapshot for the main comparison and earlier-year filtering as a disclosed sensitivity. The other consequential decision is whether low-support queries should request a narrower focus, return a small evidence-backed set, or show more tentative directions. The public benchmark cannot settle that product preference. No choice here authorizes training, expenditure, use of outside texts or a final architecture.

**Next milestone if implementation is later approved.** Freeze the identity ledger, split and evaluator checks. Then run a small, paired test of fixed-pool organization and discovery controls. Continue to learning or auxiliary graph work only if that evidence justifies them.
