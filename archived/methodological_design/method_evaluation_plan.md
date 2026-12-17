# Can the map improve discovery, and does the renewal rule help?

**Prospective experimental design.** None of the experiments below has been run. The [proposed method](proposed_method.md) uses an internal measure of peer support. Its success must be tested against evidence independent of that measure. A positive internal gain is never scored as proof of relevance.

## 1. Main comparison and claims

The central comparison is **paired renewal versus equal turns**, with identical original pages, anchor construction, dense route, inspected-position budget, display rule and model access. In equal turns every eligible direction stays open. Both policies schedule the least-served group first and use the same tie-breaks. The trajectories may diverge only after the first closure. When they do, membership and later proposals can legitimately differ.

The primary endpoint is **matched reference-group quality on end-to-end output at a common reading budget**. Show its counterpart for predicted groups, original and eligible paper recovery, and breadth alongside it. An apparent gain confined to extra groups, more assignments or fewer judged papers does not justify adoption. Declare the budget of the primary comparison, secondary depths and acceptable tradeoffs before opening test outcomes. No numerical effect margin is assumed here.

| Hypothesis | Experimental unit, public evidence and comparison | Main diagnostic and refutation |
|---|---|---|
| H1. Direction searches find overlooked work. | Same topic and initial pool, ordinary continuation versus equal-turn searches versus the proposed policy. Use directly matched Zhu paths and separately Zhang title candidates. | Newly recovered known references, first hits on previously untouched groups, and depth within groups already hit. If ordinary deeper search matches these outcomes at equal cost, the extra route is unsupported. |
| H2. A positive difference predicts the value of the **next** search. | Matched predecision states, including would-be winners and losers. Evaluate future support against a public group matched before observing the pages. | Difference in next-page external yield conditional on positive versus nonpositive internal gain. If there is no separation, or raw counts predict as well, the proposed test has little justification. |
| H3. Closing low-value searches improves the final organization. | Run whole policies with the same B and b. Compare equal turns, raw yield, fractional credit and paired exclusive gain on the same survey families. | End-to-end group alignment with paper coverage and burden reported. Falsified if the mechanism never changes actions, or simpler schedules match the results within useful precision. An inconclusive interval is not proof of equality. |
| H4. Distinct anchors make additional assignments more credible. | Supplied and shared noisy pools. Use all raw placements and the nested subsets retaining distinct peer sets. Compare hard, ordinary soft and private-anchor controls at comparable assignment rates. | Additional-membership precision and recall, two-sided recovered overlap and small-group loss. If precision only rises through abstention, or rare groups disappear, reject the strong rule. |
| H5. The question changes the organization on a fixed set. | For repeated core pairs, hold the surrounding set constant. Change only the title query, then compare a fixed query or swapped queries. | Pair orientation and erroneous flips on stable pairs. If only pool composition matters, limit the claim to conditional discovery. |
| H6. Citation neighborhoods offer a better discovery route for some topics. | Replace only specialized pages by direct-neighbor or fractional shared-target pages using the same feedback seeds. No graph input to the verifier. | Unique known references, distinct group hits, W, cost and stratified loss. If degree-preserving shuffles, popularity or text-only controls explain the benefit, retain the primary text route. |

H1 and H3 concern the full task. H2 tests the proposed mechanism. H4 and H5 test supporting choices. H6 challenges a design decision without making auxiliary nodes the research objective.

## 2. Public sources, admissible claims and splits

**Main source.** Use the [Zhu et al. survey trees](https://github.com/zhukun1020/TaxoBench-CS) under their [research-only terms](https://aclanthology.org/2025.emnlp-main.788.pdf#page=10). Preserve every direct paper path before computing any partition-only measure. The [existing audit](../independent_research/05_exploratory_data_analysis.md) found 156 surveys, 11,609 inventory rows, 10,922 placed survey–paper instances and 2,697 exact-ID core matches. Three surveys had none. 1,507 of 2,653 paths retained a member and 800 retained at least two. The available organizations are selective and date- and venue-biased.

**Secondary evidence.** Freeze the 72-survey [TaxoBench release](https://github.com/KongLongGeFDU/TaxoBench) as a sensitivity test of paper selection and single-assignment structure. There are 1,104 provisional one-to-one normalized title hits out of 3,815. Its public representation cannot validate multi-membership. The releases may share 481 core IDs. Check for shared survey families, aliases and training overlap before claiming external transfer. For a second overlap diagnostic, [SurveyGen](https://aclanthology.org/2025.emnlp-main.136.pdf) section citations are possible only after verifying ID namespaces and coverage. Repeated use in sections is different from curator-assigned scientific membership.

**No benchmark material at inference.** Use original public topic wording and a separate short condition that removes only a predeclared generic survey prefix or suffix. Never pass the taxonomy, gold headings, source bibliography length, full text, introductions, external abstracts or survey prompts to the method. Remove the source survey and its verified versions before computing statistics and adjacency. Never use an external benchmark to supply missing core text. Unlisted returns can be relevant. No new annotators or LLM judgments are required.

**Separation.** Group topic variants, survey versions and near-duplicate questions into families using released metadata and a frozen normalization rule. Record the actual group manifest before running systems. Treat any source used to design examples or thresholds as development. Use nested family-level validation or a fixed development/test family split if support is too sparse for multiple folds. Report all denominators after every exclusion. No test topic selects thresholds, caps, branch counts or query reformulations.

The registry has 490 shared core IDs and a 138-survey connected component under transitive paper sharing. A random split of 43,787 derived pairs would be misleading. Even without fitting a model, conditional settings may overfit repeated IDs. Report a strict sensitivity purging development examples that share held-out papers. If any model is later trained, fit the representation or calibration only within the training fold and remove all training pairs touching held-out IDs. Both sources of any contrast must be held out together. If too few contexts remain, withhold a generalization claim.

**Time.** Primary reconstruction uses a static snapshot. Separately restrict core records to years strictly before the survey identifier year, recompute document frequencies, references and target degrees from the permitted rows and report same-year exclusions. This sensitivity has only 1,282 linked instances and 51 cases with two-sided peers across 24 surveys. Dates and pretraining history preclude a clean simulation of past knowledge.

### Freeze the operating point without designing around one benchmark

First set the effort regimes independently of the reference sizes. Require room for repeated decisions in the mechanism study. For example, probing k starting groups once and allowing one more full paired turn takes at least $s+2m(k+1)$ slots when pages are full. The actual initial group count is observed only during inference. Report how often new groups or exhaustion prevent the extra turn. Hold s, m, H, h, K, B and b constant across the comparisons they govern.

On development families only, use the same prespecified candidate settings for the topical and lexical gates across all scheduling policies. Candidate values for the frequency ceiling can be drawn from quantiles of corpus term frequencies. Use pooled query–document cosine quantiles for the topical floor, and quantiles of observed candidate-pair similarities and group overlaps for the peer and redundancy cutoffs. Declare the quantile grid and allowed number of trials before looking at outcomes. Include a permissive no-screen condition to measure the ceiling imposed by the screen.

Choose these shared settings with the **ordinary search and fixed-pool organizer**, without observing whether paired renewal wins. Keep configurations that are not dominated jointly on eligible reference recovery, matched reference groups, matched predicted groups and assignment burden. Among those, prefer the highest development reference alignment subject to predeclared minimum coverage and output quality. Break ties by fewer assignments, then lower work. If constraints have no feasible point, report the trade-off curve and mark the choice exploratory. Lock settings before changing the schedule. For a separately optimized baseline comparison, each method gets the same validation effort. Never choose a setting on the final 59-survey overlap stratum or on an individual test bibliography.

## 3. Measurement contract

For a survey let G be its distinct placed works and U the strict core matches after approved eligibility and time restrictions. **Do not redefine U using the semantic screen, discovery results or predicted groups.** Let $F_g$ be each reference path projected to U, $S$ the displayed unique IDs, P the inspected set, T the method's topic screen, and $A_j$ a displayed group intersected with U.

### Paper discovery

Report $|U|/|G|$, $|U\cap T|/|U|$, $|U\cap P|/|U|$, $|U\cap S|/|U|$ and $|U\cap S|/|G|$. These separate collection loss, screen loss, search loss and display loss. Show the count and share of unjudged results. Do not treat them as false positives. If U is empty, report zero full-source recovery and undefined conditional outcomes. A nonempty target with no results has zero recovery.

For an incremental search from $P_t$, count newly found reference IDs and **first hits** on previously untouched observable paths. Record additional distinct members of paths already hit separately. To avoid misleading credit for one bridge, also report maximum bipartite matching between covered paths and distinct selected papers divided by the number of eligible paths. Recompute the breadth denominator over all original paths to show projection loss.

### Direction discovery and assignment

Use distinct projected sets of size at least two for the main structural question. Also report retention of singletons, suppressed branches and an analysis with every nonempty raw path. Compute

$$
w_{gj}=\frac{2|F_g\cap A_j|}{|F_g|+|A_j|},\qquad
W=\max_{\text{one-to-one matches}}\sum_{g,j\ \mathrm{matched}}w_{gj}.
$$

Use dummy zero matches. Report $W/n_{\rm ref}$ and $W/n_{\rm pred}$, with counts of observable reference groups and predicted groups containing a judged member. Retain duplicate predictions. A missing result on a supported case scores zero reference recovery. Give counts of predictions without judged members, with a conservative sensitivity charging all groups and all their members. For end-to-end comparisons keep **all** matched reference members in $F_g$, including papers never found. Report the same comparison on the internal map before the display limit. The [CEAF alignment precedent](https://aclanthology.org/H05-1004/) motivates one-to-one matching. This adaptation measures published grouping agreement, not the scientific truth of names.

For assignment, form all pairs in U sharing any direct reference path and all sharing a predicted group. Report intersection size over predicted size and over reference size, with F1 when defined. Report unassigned fraction, number of headings and assignments per distinct displayed paper. Measure label provenance by verifying literal token offsets and anchors. Add an optional descriptive token-overlap comparison with aligned headings, excluding query words. A lexical mismatch does not show a label is wrong. Public assignments cannot validate the meaning of a generated scientific claim.

### Overlap, examples and links

* Distinguish 413 core instances with multiple recorded paths, 280 with different nonsingleton sets, and 232 with non-nested member sets in 59 surveys. The counts are before splitting. A **predicted** overlap is an item in at least two distinct visible groups. Compute precision and recall of these IDs relative to the analogous reference sets on U. A stricter hit requires the item in two matched predicted groups whose reference sets both contain it and each have an exclusive peer. Never credit a duplicate label as a second group.
* Compare visible and full-pool duplicate rates and losses for size-two, larger and nested groups. Report the percentage of reference overlaps lost to phrase absence, failed peer checks, anchor incompatibility, Jaccard suppression and display truncation, using staged trace logs. Describe multiple possible causes when stages interact.
* Hold groups fixed and compare the proposed exemplar, earliest root-ranked member, a dense medoid and highest observed internal indegree. Report aligned-group membership of judged exemplars, distinct examples per covered group and concentration on a few papers. A member omitted from the reference is unknown. This assesses coverage, not reader preference or scientific importance.
* Check displayed directed pairs by exact lookup in the permitted core rows, and compare each displayed shared-member link with its visible intersection. Any non-core paper, nonexistent citation or unsupported assignment is a validity failure. Correct links cannot establish influence or extension.

## 4. A prospective check of the renewal signal

**Immediate opportunity cost.** For each logged predecision state, take the first $2a$ unseen original records (or all remaining records if fewer) as the ordinary-only counterfactual $Q_{2a}$. Compare unique reference hits in $D_g\cup Q$ against $Q_{2a}$, and count their difference in first hits on reference paths. Use public labels in an evaluation copy only. A positive $\Delta_g$ against the first page can coincide with fewer known references over both pages, particularly when the specialized page duplicates ordinary results. This diagnostic measures the immediate effect on a fixed state. It cannot replace running the complete policies.

**Why measure another page?** Comparing the papers used to compute $\Delta_g$ against that same score is circular. Looking only at renewed searches selects winners. Reserve an evaluation-only test that sees both sides.

1. Sample predecision states from a frozen equal-turn schedule using a prespecified rule independent of outcomes. Record P, the group registry, allowed IDs, both candidate orders, feedback vectors, serving counts, residual work and the selected g. Include only states where another nonempty comparison could be made after this one. Report eligibility and sample counts.
2. Using *only already inspected* external matches, align the current predicted group to one reference path by the assignment rule above on $P_t\cap U$. Report how many are unalignable or tied. For the primary conditional analysis require the two anchors to share the aligned path and a unique positive best match. Report a sensitivity over all positive alignments. Freeze this alignment, and never expose it to retrieval.
3. Perform the current paired decision in a copy. Record $\Delta_g$ and add both pages to the seen set. In a separate measurement copy, **force a further pair of pages for g whether it won or lost**, excluding both previous pages. Retain the original anchor tests and competitors, recompute the centroid from their updated exclusive support, and permit no new candidate labels before this diagnostic. The same remaining T and depth apply to both new lists.
4. For the prespecified reference set $F_{g^*}$ compute future known yield
$$
Y_g^+=\frac{|D_g^+\cap F_{g^*}|-|Q^+\cap F_{g^*}|}{a^+}.
$$
Also compute the version excluding members of other matched reference paths and the number of entirely new source paths reached. Never use predicted token support as ground truth. Estimate how $Y_g^+$ varies with positive, zero and negative $\Delta_g$, controlling or stratifying for remaining mapped support, round, paper count and estimated group size. Report the mass of unjudged returns and the number of comparisons with no observable future positives.
5. Charge this extra search to **evaluation only**. Discard the copied state. It cannot supply candidates to the evaluated policy. Compare the prediction obtained from $\Delta_g$ with the raw specialized count and relative rank or novelty of returned papers. A finding that positive gain selects branches with more future evidence could still reflect size. Only the separate full policy comparison tests an improvement in the map.

If all proposed directions receive just one opportunity, no renewal decision can affect routing. Report the proportion of topics with repeated opportunities and the first turn at which actions diverge. Include short-budget results, but never use them as evidence that the scheduling mechanism worked.

## 5. Comparators and ablations

| Future comparison | What remains fixed | What it can and cannot explain |
|---|---|---|
| BM25, SPECTER2 query/proximity, reciprocal fusion, diversified MMR on fusion | Core mask, query, display depths. Report native retrieval and additionally the shared T screen. | Strong lexical/learned discovery floor. No grouping claim for a list. |
| Deeper original search followed by the same map builder | Same initial s, B, b, representations and thresholds. Rebuild at the same boundaries on original pages, plus a one-build final-pool control. | Value of direction search versus order-sensitive phrase registration. |
| Uniform equal turns, raw exclusive count above zero, gain with all hits, fractional overlap credit $v_g(i)/\max(1,\sum_h v_h(i))$, two failed pages before stopping | Same proposals, both pages charged, tie and serving order, search depth. Only the renewal function changes. | Separates adaptive allocation, ordinary-page subtraction, bridge treatment and patience. |
| Original-page subtraction with a frozen one-time set of directions, fixed centroids, then ordinary query plus phrase expansion | Same work, term availability, model, output construction. | Whether newly discovered branches or centroid updates matter beyond simple aspect feedback. [Singh & Croft](https://maroo.cs.umass.edu/getpdf.php?id=1245) motivate the term control. |
| Query-independent grouping on the exact same pool, topic words shuffled or masked, and prefix-conditioned text | Same supplied order, terms, number of papers and, in a separate analysis, assignment burden | Compare structural responsiveness. For the 657 discordant pairs, compare orientation of binary co-assignment in the two contexts with ties counting half, plus incorrect flips on unchanged pairs. Never substitute a changed candidate set. |
| Hard maximum score, soft centroid threshold, name-only membership, peer evidence without masking, single-anchor support and Jaccard-only suppression | Use the identical proposed label and anchor bank from a fixed input, then rerun the full policy separately | Tests support and suppression without confusing them with finding different papers. Match assignment counts or give curves. |
| Eliot-style density clustering, Knowledge Navigator soft clusters, Zhu-style aspect hierarchy, plus a nonnegative text mixture | Same core text and supplied, shared noisy or free pool. No gold category counts or external searches. | Named published comparators are adaptations. [Knowledge Navigator's released search range](https://github.com/katzurik/Knowledge_Navigator/blob/main/Navigator/cluster_subtopics.py) fails below 50 papers, affecting 148 supplied sets. Report coverage and small-set variant separately. |
| [Berry-LR](https://aclanthology.org/2026.emnlp-main.2678.pdf) or [IterSurvey](https://arxiv.org/html/2510.21900v1#S3.SS1) inspired query expansion with a local model | Declare actual adaptations. Match topic access, search calls, candidates and total input/output tokens. Keep source full text and source labels unavailable. | A separately costed reference for generation-assisted feedback. Improvement cannot be attributed to the scheduler if the model or information access changes. |

**Three organization settings.** On supplied U only, bypass screening, retrieval and turns. Use all available U, shuffled input with deterministic ranks calculated on that set and common permitted corpus statistics. Build once from scratch. For a common noisy set, freeze one independently produced root pool with unjudged additions and apply every organizer to it, reporting how much U it contains. For the end-to-end test allow full routing and never restrict reference members to retrieved items. The supplied-set result has privileged availability. Neither of the first two can test the renewal benefit.

### Structural challenger with an actual graph frontier

For the same seed set $S_g$ of original anchors and exclusive members, let $N_i$ contain observed outgoing targets and $d_r$ the number of permitted core sources citing r. Generate candidates among unseen IDs in T via either direction of a recorded core edge, then via common references. Compare direct-only, common-target-only and combined routes. For a combined route define

$$
c(i)=\sum_{j\in S_g}\mathbf1[(i,j)\in D\ \text{or}\ (j,i)\in D],
\qquad
f_X(i)=\sum_{j\in S_g}\sum_{r\in N_i\cap N_j\cap X,\ d_r>1}\frac1{d_r-1}.
$$

Here $(i,j)\in D$ abbreviates an observed entry equal to one. Order combined candidates lexicographically by decreasing c, decreasing $f_X$, then original rank. Use the stipulated component alone in single-channel runs. Fill missing slots from the original order among remaining unseen IDs, log fallback counts, and apply the same membership and renewal tests. Compare a [HiReview-style](https://arxiv.org/html/2410.03761v1) one-hop title-score sum separately. For a fair fallback challenge also use an identically specified semantic fallback for each graph variant.

Vary X from core targets to core plus catalogued targets to all observed targets. The last change must leave the unnormalized shared numerator invariant on this snapshot because all uncatalogued IDs occur once. Use [fractional coupling](https://arxiv.org/pdf/1607.02452#page=12), raw counts, dominant-hub removal and degree-preserving swaps mixing sources only within year/venue when feasible. Record failed swaps and do not interpret a null that hardly changes. Use no outside text, future sources or fictitious auxiliary outgoing edges. Distinguish a co-reference from a reverse citation. Compare performance by seed coverage, sparse bibliography and year. Simulated missingness is a stress test, not evaluation on actual missing abstracts.

## 6. Cost, uncertainty and decisions

For every run log charged slots, unique inspected records, simultaneous page collisions, number of scans, model passes, edges read, text tokens, registration failures, stopped directions, suppressed groups, number of headings, assignments, unique papers and observed runtime. Report results at equivalent slot and display limits. Also compare at common unique-paper counts and time or operation envelopes. Extra scans are not free. There is no local training in the primary arm. Any optional fitted comparator requires a separate labeled-data track and the same public split.

Aggregate within survey first, then summarize paired differences by topic family. Use family-block uncertainty intervals and leave-one-family-out sensitivity. For repeated pairs weight each distinct pair once across all its contrast contexts, then examine sensitivity to families and shared papers. With few independent families or little routing divergence report distributions and uncertainty, not a categorical verdict. Report all zero-support denominators and failures. Lock one primary comparison and control multiple secondary inferential claims when appropriate.

Provide evidence traces chosen by prespecified conditions, including a stopped branch with later known value, an ambiguous title, a bridge retained despite zero gain and the largest observed projection loss. Publish documented facts without inventing human labels. These tests cannot demonstrate complete literature coverage, historically foundational status, scientific dependency or better learning by readers.
