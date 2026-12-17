# 10 · Evaluation without new human judgments

**Claim to test.** At comparable reading and computation budgets, a method recovers more of the organization recorded by survey authors among eligible papers. The reference is partial, time-dependent and perspective-specific. This study cannot directly measure learning, exhaustive field coverage, scientific priority or whether users prefer the display.

Use [TaxoBench-CS](https://aclanthology.org/2025.emnlp-main.788/) as the main overlapping source, [TaxoBench](https://arxiv.org/abs/2601.12369v6) as a second discovery and single-assignment source, and [04](04_dataset_and_benchmark_review.md) for component tests and licensing. The published two-mode approach already separates discovery from organization. The additional question here is what remains measurable after restricting eligibility and preserving repeated assignments.

## 1. Freeze a reference before choosing a method

1. Keep the release hashes, survey IDs, distinct inventory IDs, path-assigned IDs, raw path strings, repeated IDs and unplaced records. Validate unique direct paper IDs and flag secondary keys. Maintain one ledger per survey. In the strict study only exact core IDs enter. The separate title-based study has uncertain identity. Never merge unverified candidates into the strict score.
2. Use the original survey topic or title as a reproducible input. Report a second short-topic condition using a published query when available, otherwise a declared mechanical removal of generic survey boilerplate, preserving technical terms. No survey body, path labels, cited-paper lists, prompts containing gold or title-derived gold counts enter discovery. A survey title may itself disclose an organizing dimension. A keyword is less informative. Keep these conditions distinct.
3. Exclude the survey work and identifiable aliases from inference and from any citation features that would reveal its bibliography. Check related surveys and duplicates. The primary analysis is a static snapshot. A separate earlier-year sensitivity restricts core sources and outputs, recomputes edges and statistics from eligible rows, and drops known future core targets. Never use catalogue inclusion itself as a past popularity signal. Use only then-observed auxiliary incidences. Do not claim pretraining or data collection was historically clean.
4. Fix source families, folds and metrics before inspecting any model output. Document whether closely related titles, versions, public training sets, or evaluation examples overlap. Exclude illustrated examples from confirmatory model selection. See [11](11_baselines_and_experimental_design.md).
5. Preserve both raw paths and a derived view after projection. Collapse identical nonempty member sets only in the structural diagnostic. Record the original number of paths, empty paths and collisions. Count assignments directly under each path. Evaluate broader ancestors at a declared depth separately. Never count an inherited ancestor as a second parallel assignment.

### Notation and denominators

For survey s let $G$ be its set of distinct directly placed reference papers, $U=G\cap C_q$ the eligible matched subset, $H_g\subseteq G$ a direct reference group and $F_g=H_g\cap U$. Here U is local to this report and unrelated to uncatalogued graph nodes. Let $S$ be distinct displayed core papers under budget b, $P_j$ a predicted group, $A_j=P_j\cap U$ and $T=S\cap U$. The offered list and all unassigned items count toward the same budget. Items in several groups count once for unique-paper cost and several times for assignment cost.

A **survey** is the aggregation unit. Report macro averages across defined surveys and coverage counts as primary, with micro totals as sensitivity. Never pool repeated paper instances as independent observations. Undefined denominators are NA with counts, including surveys with no matches. Failing to return a result on a nonempty eligible target earns zero recall. Errors, unsupported inputs and abstention must be distinguished.

## 2. Separate the experiments

| Test | Given to the method | Held back | What it isolates |
|---|---|---|---|
| Coverage audit | No predictions | All labels | Maximum observable reference fraction, branch survival, identity and date uncertainty |
| Selection | Topic and full eligible corpus | Reference sets and paths | Inclusion and breadth, independent of labels or layout |
| Supplied-set organization | Topic and the same shuffled U for each method | Names, memberships, tree, original ordering and count of directions | Ability to organize when all observable positives are supplied. This advantage is explicit. |
| Common noisy pool | Same frozen candidate set for every organizer, with extra unjudged papers | Gold identities and labels | Changes in organization under realistic distractors. Report conditional scores on the common matched subset and its coverage. |
| End to end | Topic and eligible corpus | All reference information | Failures compounded by missed papers. Compute against U, including missed members. |
| Context contrast | Same pair or common intersecting paper set, two source topics | Both memberships | Query effect independent of candidate identity. Also run native pools to measure context supplied by the collection. |

## 3. Primary outcomes

### A. Paper recovery and available coverage

$$
c=\frac{|U|}{|G|},\quad R_C(b)=\frac{|T|}{|U|},\qquad R_{\rm all}(b)=\frac{|T|}{|G|}=cR_C(b).
$$

The identity holds per survey with nonzero denominators and consistent units. It does not generally hold after independently averaging c and $R_C$. With zero matches and nonempty G report $R_{\rm all}=0$. The budget-specific upper bound on full-reference recovery is $\min(b,|U|)/|G|$. Also report latent candidate recall before display. Compute with hash sets in $O(|G|+|S|)$. This is conventional reference recall as in [Berry-LR](https://aclanthology.org/2026.emnlp-main.2678.pdf). Survey omissions and a publication's popularity affect it. It is neither exhaustive recall nor a judgment on unlisted papers.

For the audited aggregate, exact ID coverage is 2,697/10,922. Recovering all 2,697 would still recover only 24.69% of the original placed instances by this rule. This is an identity- and source-specific bound, not a measured result or a universal ceiling on topic discovery.

### B. Direction recovery under a fixed reading burden

Let $\mathcal F$ contain **all nonempty projected reference paths**, indexed even if the sets coincide. Report the analogous measure on distinct member sets and nonsingleton strata.

$$
B_C(b)=\frac{1}{|\mathcal F|}\sum_{g\in\mathcal F}\mathbf1[S\cap F_g\ne\varnothing],
\qquad
L_C(b)=\frac{1}{|\mathcal F|}\sum_{g\in\mathcal F}\frac{|S\cap F_g|}{|F_g|}.
$$

Report the number of originally empty-after-projection paths and $B_{\rm all}$ using the original path denominator. B credits one example, L measures average within-direction recovery. Both need public membership lists, with time linear in their total incidences plus output size. These adapt subtopic coverage from [diversity evaluation](https://cormack.uwaterloo.ca/novelty.pdf). A single bridge can cover many groups. Therefore include the maximum number of distinct groups that can be assigned different retrieved papers by bipartite matching, divided by the number of groups. This is a diagnostic for separate examples. Neither score checks whether the system itself grouped the papers correctly.

### C. Group alignment on observable papers

For the central structural comparison, use distinct projected reference sets of size at least two and report a parallel analysis retaining every nonempty raw path. Score supplied-set and end-to-end runs separately. Define

$$
w_{gj}=\frac{2|F_g\cap A_j|}{|F_g|+|A_j|},\quad
W=\max_{\text{one-to-one matching }\pi}\sum_{(g,j)\in\pi}w_{gj}.
$$

Use zero-valued dummy matches and retain duplicate predictions. Report **mean matched reference quality** $W/m$ for m eligible reference groups, and **mean matched output quality** $W/p$ for p predicted groups containing any judged member. Keep predicted singletons among these p. Groups with no judged members have unknown quality. Report their number and fraction separately, plus the conservative alternative $W/p_{\rm all}$ charging all displayed groups. A missing prediction gives zero reference quality and undefined output quality. A group containing one judged paper and many unjudged ones can look too good. Report judged-member density and a conservative sensitivity replacing $|A_j|$ by $|P_j|$ in the denominator.

For end-to-end evaluation, missing reference members remain in $F_g$. Never restrict both sides to retrieved papers for that estimate. In the distinct-set view, collapsing duplicated reference sets removes distinctions the projection cannot identify. Use all original paths to reveal how much this changes results. One-to-one matching discourages duplicate headings and excessive splitting but penalizes defensible changes in granularity. It allows a paper to belong to several matched groups. The alignment principle resembles [Luo's CEAF](https://aclanthology.org/H05-1004.pdf), developed for coreference. This adaptation needs calibration on survey covers and is not claimed to be a validated utility measure. From inverted memberships, weight construction costs $O(\sum_i d_i^{ref}d_i^{pred}+mp)$ with degrees denoting membership counts. Dense assignment is cubic in the larger group count.

**Reporting rule.** Show A, B and C together at comparable burdens, without a weighted composite. A main claim about organization needs better reference alignment with output quality and coverage reported alongside. A list-only system can compete on A and B. Its C score is inapplicable. A claim about learning or understanding requires different evidence.

## 4. Diagnostics for mechanisms and possible gaming

| Diagnostic | Definition and interpretation | Evidence, validation and failure case | Approximate work |
|---|---|---|---|
| Co-membership precision and recall | On U form sets E and D of unordered pairs sharing any reference or predicted group. Use intersection size divided by predicted and reference counts respectively. For F1 use twice the intersection divided by the sum of counts. | Published assignments only. Captures overlap and is invariant to names. Large groups dominate, singletons vanish and distinct covers can induce the same pairs. Use with alignment. | Quadratic in each group's size before pair deduplication. |
| Multiple-group recovery | Let M be papers in at least two distinct reference sets of size ≥2, and N the homologous predicted set on U. Report intersection size divided by each size. Also require both matched predicted groups to contain the paper for a stricter hit. | Detects whether the right papers receive additional memberships. Predicting all papers in all groups inflates recall. Report assignment counts and false extras against this view. Raw, distinct and non-nested definitions have separate denominators. | Linear in incidences after grouping and matching. |
| Small directions | Plot matched quality and B by original and projected sizes. Show all singletons separately. Break down by year and data support. | Size is measured. Small does not imply emerging. For recent groups show year ranges and partial-year exposure. | Same counts as primary analysis. |
| Redundancy and granularity | Count groups, assignments per paper, identical groups, unassigned papers, and for each group the largest intersection-over-union with another predicted group. | No external labels. Distinct overlap can be legitimate. A one-group result makes the neighbor statistic undefined. Compare with source size distributions. | Pairwise group intersections or inverted memberships. |
| Evidence traceability | Count exact source ID/offset checks passed divided by claims checked. Report missing citations, out-of-core papers and unsupported relation types separately. | Automatically verifies provenance and syntax only. Correct copied spans can still mislead. Any ineligible ID is a hard failure. | Linear in evidence lengths and edges checked. |
| Rank sensitivity | If a ranking exists, show reference hits by depth, measured by A and B. For externally graded tasks use nDCG as defined below. | Requires a stable reading order. Do not serialize an unordered map arbitrarily. | Linear scan after sorting. |

For the **context test**, freeze the same pair and supporting pool, with only q changed. For each repeated pair p and surveys s,t where $y_{sp}=1,y_{tp}=0$, score $I[f_{sp}>f_{tp}]+0.5I[f_{sp}=f_{tp}]$. Average first within p and then over pairs. A query-invariant deterministic score ties at 0.5. A hard co-membership decision is also usable. Include unchanged-label pairs, reporting the fraction that flip incorrectly. Report a comparison using scores centered by the mean pair score of each identical candidate pool under each query, to detect simple shifts in grouping density. For fewer than two comparable pairs this centering provides no information. Treat the contrast as a proposed diagnostic of orientation, not a validated scalar for map quality. Its cost is linear in the number of contrast instances once scores exist. Randomized outputs need repeated matched seeds.

**Example of why two tests are needed.** Suppose the reference groups are {a,b} and {b,c}. A list containing b alone achieves full branch-hit coverage. A single predicted group {a,b,c} has two correct co-member pairs out of three and misses the second group under one-to-one matching. The reference alignment is 0.8/2 = 0.4. The correct two groups achieve 1. These are constructed examples, not study results.

## 5. Boundaries of automation

* **Relevance.** Inclusion is binary known-positive evidence. Report $|T|/|S|$ as the fraction of selected papers documented by this source. Do not call the complement false positives. A paper omitted from a survey may be relevant. [Incomplete-judgment metrics](https://doi.org/10.1145/1008992.1009000) that require judged nonrelevant documents cannot recover them here.
* **Ranked, graded components only.** Where public grades exist, $DCG_b=\sum_{r=1}^b(2^{g_r}-1)/\log_2(r+1)$ and $nDCG_b=DCG_b/IDCG_b$ using the same eligible graded pool and ideal sorting. Undefined if the ideal is zero. [Gain-based evaluation](https://trepo.tuni.fi/bitstream/handle/10024/65718/cumulated_gain_based_indicators_2002.pdf?sequence=1) emphasizes early useful hits. Publish the gain convention, pool completeness and judgment coverage. Cost is sorting plus a linear scan. Use the native gain convention for published replications. Survey citations do not supply graded relevance. Novelty-discounted rankings would need justified intent probabilities or redundancy penalties. Prefer observed coverage curves here.
* **Hierarchy.** Only for nested predictions use depth-specific group alignment, ancestor consistency, cycles, disconnected nodes and parent-edge agreement after independent node alignment. Parent precision/recall compare matched directed edges with predicted/reference edges. State how unmatched nodes count. Compare to a source truncated to the same depth, then to the complete surviving tree. Report native TaxoBench scores separately. ARI assumes a partition. A last-write-wins single label is unsuitable for overlap. [Element-centric measures](https://www.nature.com/articles/s41598-019-44892-y) are optional sensitivity measures if their scale and restart choices are specified.
* **Controls on metric validity.** Compare all-in-one, all-singleton, repeated groups, arbitrary shuffles preserving sizes, and assignment shuffles preserving paper multiplicity when possible. Check deliberate omission of a rare branch. Report floors at matched group counts. Stability under resampling is useful but a consistently unhelpful answer can be stable. Do not treat silhouette, modularity or term coherence as human preference. [Hoyle et al.](https://proceedings.neurips.cc/paper_files/paper/2021/hash/0f83556a305d789b1d71815e8ea4f4b0-Abstract.html) provide a relevant warning.
* **Qualitative analysis without new ratings.** Freeze examples by rules such as highest projection loss, retained overlap, disagreements across sources, title-only and empty bibliography strata. Publish a side-by-side trace of the given public paths, system assignments, exact supporting phrases and data availability. Mark unmatched extras unknown. Do not create post hoc human correctness labels or convert examples into test supervision.
* **LLM evaluation.** No model judge supplies ground truth. If an optional semantic heading score is explored, validate against existing independent human ratings for the same decision, with held-out calibration, label permutations, order swaps, adversarial generic headings and verbosity controls. Report agreement and uncertainty by group size, fixed model revision and prompts. [Zheng et al.](https://proceedings.neurips.cc/paper_files/paper/2023/file/91f18a1287b398d378ef22505bf41832-Paper-Datasets_and_Benchmarks.pdf) identify judge biases. If suitable public ratings are absent, label this a descriptive sensitivity or omit it.
* **Excluded claims.** Direct citations and years permit exact record checks. Verify year inversions among comparable dates and report unresolved ties. Historical influence, foundation status, scientific extension, representative quality beyond coverage and reading-order benefit remain unverified. Citation-context corpora test other domains, and tutorial order is a weak substitute for pedagogy.

No new human judgments are requested or budgeted. If the scope ever changes, the missing reader study would ask whether readers can correctly distinguish approaches and locate a supporting example, then measure time, errors and unsupported claims under equal reading budgets. A rubric could separate inaccurate, partly supported and fully supported evidence for each item. Independent ratings, agreement and adjudication would then be necessary. This study makes no such claim.

## 6. Uncertainty and interpretation

Show every denominator from the 156 surveys down to the actual held-out subset. Report paired differences within surveys, dispersion, source-family block bootstrap intervals and sensitivity to removing highly reused papers. Preserve all observations of a contrast pair together. For contrasts crossing survey blocks, report sensitivity to resampling survey families and to holding out whole pairs. With few independent blocks give descriptive distributions and leave-one-family-out ranges instead of a confident significance claim. Do not treat 43,787 pairs as independent data. [IR significance studies](https://doi.org/10.1145/1571941.1572050) motivate explicit attention to sample size. Separate primary tests from exploratory strata and correct any family of confirmatory comparisons, for example with Holm's procedure. No power or effect claim is available before a future pilot.
