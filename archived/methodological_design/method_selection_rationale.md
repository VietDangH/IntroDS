# Why choose a direction that can be tested by another search?

[Primary specification](proposed_method.md) · [Prior-art review](method_novelty_analysis.md)

## 1. What a successful method must do

For a reader entering a topic, a list answers “which papers might I inspect?” A map must additionally show what distinguishes several directions, why the examples sit together, which papers span groups and where the evidence runs out. If a method can only compare two papers from a supplied bibliography, it has left discovery unsolved. If it can only generate plausible headings, it has left assignment unsolved.

The design decision was therefore driven by three tests.

1. Can a provisional group affect which **new** core papers are examined, while preserving an independent route for exploring the broad topic?
2. Can the result be checked at paper level with the available titles, abstracts and public source structures?
3. Can a plausible simpler method refute the proposed contribution without changing candidate eligibility, model access or search budget?

The [initial formulation](../independent_research/07_problem_formulation.md) and [alternative methods](../independent_research/08_candidate_methods.md) gave useful building blocks. This stage selects an actual decision process.

## 2. Comparing complete alternatives

| Design from input to output | Scientific merit and fit | Supervision and evaluation | Resource implications and reason for the decision |
|---|---|---|---|
| **Retrieve once, organize once.** Hybrid search, local clusters or mixture factors, names and exemplars. | A transparent answer with easy attribution. [Eliot](https://arxiv.org/abs/2605.27610) is a close precedent. | No new labels required. Test both common and free pools. | Cheapest strong control. A missed paper cannot be recovered after grouping. **First fallback** if further searches add no value. |
| **Global map followed by local refinement.** Precompute broad semantic groups, match several to the query, search and split within them. | Efficient for repeated browsing, particularly when exact vocabulary is weak. [SCYCHIC](https://proceedings.colm.cc/paper_files/paper/2026/file/9d87a0c38431d0ec8d8b8ece95198c04-Paper-Conference.pdf) illustrates global views. | Corpus structure is available, but no reliable global local taxonomy. Test loss before local refinement. | Higher rebuild cost, uncertain workload. An early routing error can exclude an interdisciplinary group. Retain as a challenger. |
| **Joint optimization of groups and displayed examples.** Generate group descriptions and assignment candidates, optimize coverage, compactness and reading burden together. | A coherent alternative when the difficult question is which examples to show. Related to [GoalEx](https://aclanthology.org/2023.emnlp-main.657/). | Requires trustworthy proposed descriptions or a candidate incidence matrix. Public groups support overlap checks. No utility weights are available. | Candidate generation still limits coverage. Discrete selection can optimize redundant or generic labels. No evidence yet justifies a global objective trading scientific quality against reader effort. |
| **Graph exploration from topical seeds.** Expand directed neighborhoods or shared references, extract local communities, verify with text and label the groups. | Can reach papers whose terminology differs considerably. Graph structure actually changes the candidate frontier. | Sparse incidence is available, but no observations of outgoing auxiliary bibliographies, citation intent or field labels. Test incremental branch coverage against text under the same budget. | Degree imbalance, correlated missingness and hub control complicate interpretation. Use a serious expansion comparator. A primary graph requirement would handicap unsupported records. |
| **Learn end-to-end or learn a conditional affinity.** Learn a score under the topic, expand likely positives and decode groups or a tree. | Capable of using evidence beyond exact terms. Genuinely worth a GPU if independent supervision supports it. | At most 156 survey contexts in the strict source before holdouts. A large shared-paper component and version ambiguity make random-pair validation misleading. | Dominant risk is label mismatch and leakage. A frozen learned encoder gives the semantic component now. A new fitted model is deferred. |
| **Selected. Repeatedly test a direction against continuing the original topic.** Propose an evidence-backed group, let it search, compare distinct support, update the map and retain both pages. | Directly connects an organizational distinction with the allocation of discovery effort. A group can survive without demanding another search. | Uses no hidden survey labels at inference. The specific policy can be compared with equal turns, raw yield and original search. | Repeated scans and false rejection on short pages are the price. The feedback mechanism is local, inspectable and removable without changing the output definition. |

The selected approach wins on **testability of the connection between organization and discovery**, not demonstrated effectiveness. If the main benefit comes from a larger pool, ordinary deeper retrieval is preferable. If simple rotation of direction queries performs just as well, retain the map and remove the renewal rule.

## 3. What happened to the previous three ideas?

### A. Topic-dependent pair agreement — retain the question, remove the trained loss

The [audit](../independent_research/05_exploratory_data_analysis.md) identified 657 of 3,414 repeated pairs that were co-assigned in some surveys and separated in others. This is evidence of variation, not evidence that a short topic predicts the variation. Different granularity, available literature and editorial choices remain confounded. Freezing an encoder and comparing fixed versus changed queries is scientifically useful. Fitting a preference loss to all derived pairs before understanding this ambiguity risks treating a survey decision as a universal semantic law.

The selected method conditions eligibility, phrase enrichment, residual vocabulary and direction search on q. A document can acquire a different placement when those inputs change. There is no compulsory pair prediction objective. A fixed-pool query swap in the evaluation plan checks whether the induced grouping actually responds to the question. Query words that occur nowhere in a fixed pool can leave the grouping nearly unchanged. A discovery benefit alone cannot establish conditional grouping ability.

### B. Evidence for a second membership — retain and generalize

The two-sided evidence test was the most useful principle in [the earlier ideas](../independent_research/09_proposed_research_ideas.md). The earlier local check compared a candidate with the strongest member on either side of two groups. A maximum over many peers can grow simply because more papers are present. Leaving the candidate out of a centroid also does not erase its role in creating the group.

Instead, each group commits to two anchors before any prospective search. Both must support a new member. For two groups to coexist, each must have a founding paper outside the other. This applies to the whole map, so a single bridge can receive two well-documented assignments while remaining ineligible to count as an exclusive gain. The same support predicate defines membership and the reward for further search. There is no separately trained overlap detector.

The price is real. One broad anchor may block a legitimate group. The data show 413 mapped multi-path instances, 280 retaining different nonsingleton sets, and 232 retaining two-sided member differences. The proposed requirement for distinctive **anchors** is stricter still. Those 232 cases do not certify that the algorithm can find the necessary witnesses.

### C. Reliability of shared references — reserve for a controlled structural challenge

Fractional shared-reference weighting has a direct [published precedent](https://arxiv.org/pdf/1607.02452#page=12). A degree-preserving randomization could answer a separate scientific question about exposure, but it is unnecessary to specify the search decision. The corpus has 14,454 empty arrays and 8,144 internally isolated records. A structural admission rule would change who can participate.

The primary graph use is exact, observable links among displayed papers. The graph challenge changes the **route by which unseen papers become available**. It traverses core neighbors and shared target incidences with identity-only auxiliary nodes. A new paper reached that way must pass the same textual test. Only matched experiments can show whether that additional route deserves a later change to the main method.

## 4. Why the parts belong together

A phrase makes a hypothesis legible. Two different title carriers prevent a single abstract from defining a direction. Masking the phrase and topic demands supporting language beyond a repeated name. Frozen anchors make it possible to compare two pages under the same criterion. The semantic centroid can retrieve a paper with different literal wording. The concurrent original page keeps the map open to unrelated emerging branches. Recomputing the eligible phrase set allows new evidence to create directions. Displaying both anchors preserves the promised evidence under a reading budget.

The components also provide useful points of failure. A method with phrase-only support can be too literal. A search with no comparator can spend most of its effort rediscovering the dominant approach. A policy that rewards every overlapping paper can repeatedly fund the same discovery. A map that chooses a single representative without showing its supporting peer can hide an unsupported label. Each concern corresponds to an explicit control in [the experimental plan](method_evaluation_plan.md).

## 5. Deliberate boundaries

**Main capabilities** are topical discovery, an adaptive flat organization, overlapping placements, interpretable examples, links between displayed core records and visible uncertainty. **Conditional future options** are deeper navigation, a graph search route and learned calibration, each subject to a separate evidential case. **Excluded claims** are historical priority, inferred intellectual dependencies, scientific agreement, reader learning and an optimal reading sequence.

A shallow map is a research choice. It is more defensible than optimizing tree depth when projection has already removed many branches. Query budget, user-facing limits, and the tolerable ratio of tentative to unsupported results remain policy preferences. None was silently converted into a fixed number of groups or a purchase commitment.
