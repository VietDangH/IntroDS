# Current method under the recommendation objective

**Assessment.** The current method offers two separable mechanisms for recommendation. It changes which papers enter the inspected pool through direction-specific retrieval. It then reserves places for pairs of papers that make those directions visible. The first can uncover a missed subtopic. The second can cost two reading slots even when one paper would represent the subtopic adequately. The key question is whether these choices improve coverage of independently documented directions while retaining relevant work at the same reading budget.

This review concerns the preserved [literature_map implementation](../../literature_map/search.py), [original proposal](../../methodological_design/proposed_method.md), [worked algorithm](../../methodological_design/method_algorithm_and_example.md) and artifacts that preceded the comparative study. The numbers from the original diagnostic below describe software behavior. The comparative experiments require separate evidence.

## What the code does

### Eligibility and retrieval

[Preparation](../../literature_map/index.py) joins the two core tables by exact paper ID. It rejects missing or duplicate reference rows, unknown sources, repeated targets and self-loops. The display graph keeps directed edges with two permitted core endpoints. The empty-list flag reflects the source row before target filtering. Outside text and auxiliary graph walks play no role in this search. A title suffices when an abstract is missing.

The [encoder](../../literature_map/encoder.py) pins separate SPECTER2 proximity and ad hoc query adapters on one base model. It encodes the raw title, separator and abstract for a paper, and the topic alone for a query. It uses the first token and a 512-position maximum, records truncated documents and rejects overlong queries. The index and search normalize paper and query vectors respectively. Invalid document vectors lose their semantic rank. All weights are frozen. Citation-informed pretraining is a potential confound even though retrieval uses no edges from this corpus.

Let $C$ denote the permitted statistics view with $N$ papers, $C_q$ the subset passing reader filters and $u_i,u_q$ unit vectors. The [initial search](../../literature_map/search.py#L94) admits a paper in $C_q$ if its valid cosine $x_i=u_i^\top u_q$ meets $\tau$ or the complete normalized topic appears contiguously within its title or abstract. Matching uses NFKC, case folding and runs of letters or numbers. A literal match cannot cross fields. This screen defines $T$ for the entire query. No later direction search can recover anything outside $T$.

For each distinct query term, the lexical contribution is

$$
\log\!\left(1+\frac{N-df+0.5}{df+0.5}\right)
\frac{2.2 f_i}{f_i+1.2(0.25+0.75\,\ell_i/\bar\ell)}.
$$

Here $f_i$ and $\ell_i$ are term frequency and length on the concatenated token lists. Within $T$, sum $1/(60+r)$ for the one-based ranks of the valid dense score and positive lexical score, skipping missing ranks. Sort by descending sum and then stable core ID. Call this order $\pi$. Start with its first $\min(s,B,|T|)$ papers in the inspected set $P$.

The [command-line filters](../../literature_map/__main__.py) limit outputs while retaining the existing statistics. For survey exclusion, preparation can remove exact IDs before computing statistics and edges. A caller must identify source surveys and known versions. A year or venue filter alone cannot prevent leakage from their statistics or simulate a historical snapshot.

### Direction formation

[Proposals and verification](../../literature_map/search.py#L131) use title bigrams and trigrams repeated in at least two inspected papers. At least one token must be outside the query, and both endpoints must satisfy the corpus frequency ceiling $\gamma$. For phrase $p$, let $n_p$ be the inspected title count and $d_p$ the permitted corpus title count. Only positive enrichment survives.

$$
J(p)=\log(1+n_p)\log\frac{(n_p+1)(N+2)}{(|P|+2)(d_p+1)}.
$$

Among the first $h$ carriers in $\pi$, take the pair with largest residual similarity. For paper $i$, $V_i^p$ is the set of distinct title and abstract terms meeting the frequency ceiling, after removing the topic and phrase tokens. The similarity is

$$
w_p(i,j)=\frac{|V_i^p\cap V_j^p|}{\sqrt{|V_i^p||V_j^p|}}
$$

when at least two types are shared, and zero otherwise. A viable pair exceeds or meets the support floor $\sigma$. Its two IDs and phrase then stay fixed upon registration. Each other paper needs at least $\sigma$ against **both** anchors. The anchors support each other. A new member need not contain the phrase.

A greedy pass considers registered directions in creation order, followed by the best eligible new phrases up to the shortlist and registry limits. For two groups to coexist, each must have an anchor outside the other group's membership, and their membership Jaccard score must be strictly below $\delta$. Suppression can change as $P$ grows. Previously closed searches stay closed. This supports overlapping assignments but can hide nested directions and favor early proposals. When the entire statistics corpus is used as the initial pool, $n_p=d_p$ and $|P|=N$, so every $J(p)$ is zero. A fixed-pool comparison must preserve background corpus counts.

### Search allocation

The [paired test](../../literature_map/search.py#L224) prioritizes an open direction $g$ with a valid anchor, using fewest previous turns, smallest membership and earliest creation in order. Form $\mu_g$ as the arithmetic mean of valid vectors for the union of anchors and members exclusive to $g$. Leave the mean unnormalized. Score unseen valid-vector papers by $(x_i+u_i^\top\mu_g)/2$. Missing vectors follow in original topic order.

With $c$ positions left, take $a=\min(m,\lfloor c/2\rfloor,|T\setminus P|)$ papers from each of that ranking and $\pi$ over the **same** unseen IDs. Keep the current predicates fixed for both pages. Set $z_g(i)=1$ exactly when the item passes $g$ and no other retained predicate, including closed rivals. For the directed page $D$ and ordinary page $Q$,

$$
\Delta_g=\frac{\sum_{i\in D}z_g(i)-\sum_{i\in Q}z_g(i)}{a}.
$$

A strictly positive difference keeps the search open. A tie or loss permanently closes that search while its papers remain available. Charge $2a$ positions and add the union once. Cross-page duplicates cancel in the difference and consume positions on both sides. If there is no viable branch or only one slot remains, take an ordinary page. Rebuild after each update. Stop at budget exhaustion or when all of $T$ has been inspected.

This signal measures immediate exclusive lexical support. A paper bridging two areas can carry high recommendation value yet earn zero votes. A positive difference also gives no guarantee of beating **two** ordinary pages at the same cost. To isolate renewal, compare otherwise identical policies that keep every direction open versus closing on nonpositive gain, and count how often their actions actually differ.

### The set given to a reader

Use the distinct keys of the returned papers dictionary with the requested display limit $k$. The [selector](../../literature_map/search.py#L308) prioritizes groups with a non-anchor member, followed by better worst anchor rank and earlier creation. It admits each group's two anchors if they fit, counting shared IDs once. It cycles through admitted groups in order of decreasing support within each group, then fills remaining slots with the highest-ranked inspected papers in $\pi$. If no groups survive it returns the best ordinary matches available in $P$. All inspected papers are returned when the display cap is absent.

The representative maximizes mean masked peer similarity within a **displayed** group, with topic rank breaking ties. The implementation computes this after selection. One representative per group would discard unassigned matches and yield a different, variable-size system. Likewise a small display may skip an anchor pair, so taking a prefix of one larger output can change the evaluated method. Use the selector at each $k$. Treat dictionary insertion order as a record of allocation. It has no relevance calibration.

[Output validation](../../literature_map/validate.py) checks source fields, anchor inclusion, label and token offsets, selected edges, memberships, page accounting and the gain arithmetic on logged votes. These checks cannot establish whether a label corresponds to a meaningful research direction or whether a paper is useful.

## Evidence from the preserved implementation

The [15 regression tests](../../tests/test_method.py) cover edge cases including repeated-page charging, exact-only retrieval, display limits, exclusions and resumption. The [invented example](../../examples/settings.json) uses hand-specified vectors and different thresholds. Its gains of 0, +1 and +1 exercise the control flow. The saved real-data reading map (`artifacts/reading_map.json`) was checked against the corresponding index manifest (`artifacts/smoke/verified/manifest.json`), including both file digests, and passed the original validator.

The [sampler](../../literature_map/sample.py) overrepresents graph research by construction. It takes 44 records across three graph-related title patterns plus 36 other records. The original 0.30 floor admitted all 80 records. The subsequent 0.80 choice used this diagnostic. The topic *graph neural networks* therefore has prior exposure.

| Saved run on this topic | Passed screen | Distinct inspected | Charged | Paired turns | Papers shown |
|---|---:|---:|---:|---:|---:|
| Earlier floor 0.30, initial 14, page 4, budget 40 (`artifacts/smoke/limited.json`) | 80 | 38 | 40 | 1 | 12 |
| Floor 0.80, initial 14, page 4, budget 40 (`artifacts/reading_map.json`) | 36 | 36 | 39 | 1 | 12 |
| Floor 0.80, initial 40, page 10, budget 200 (`artifacts/smoke/verified_map.json`) | 36 | 36 | 36 | 0 | 12 |

**Observed failure risk.** In the shorter 0.80 run, three IDs overlapped across paired pages and the gain was zero. The 12 displayed papers were identical as a set to the run with no paired turn. *Combinatorial Optimization* used the two papers at original ranks 25 and 27 as anchors, displacing ranks 11 and 12. The remaining output comprised ranks 1–10. The third member, *Understanding Attention and Generalization in Graph Neural Networks*, passed at 0.1053 against a 0.10 floor. Its matches included “larger”, “than” and “training” against both anchors and “url” against one. This illustrates two plausible errors for further testing, spending scarce slots on redundant papers and using general terminology to support a specific scientific label. There is no independent judgment here that any of those papers is irrelevant.

## Defaults and resources

| Preserved configuration | Value |
|---|---|
| Charged budget $B$, initial depth $s$, page depth $m$ | 200, 40, 10 |
| Display cap | Unset |
| Phrases examined per build, carriers per phrase, registry cap | 48, 8, 32 |
| Cosine floor $\tau$, frequency ceiling $\gamma$, support floor $\sigma$, Jaccard cutoff $\delta$ | 0.80, 0.25, 0.10, 0.80 |

These are [provisional defaults](../../literature_map/search.py#L14). They have no independent quality guarantee. Cosine distributions depend on the encoder and query representation. A change of encoder or a relaxed floor for a common candidate experiment should be identified explicitly.

- **Once per corpus view.** Text processing and graph filtering scale with text volume and observed edges. The implementation materializes posting lists and title phrase counters in Python before serializing to SQLite. It stores core reference IDs as JSON strings. Compact integer graph estimates from the [planning document](../../methodological_design/method_feasibility_and_limitations.md) do not describe its actual memory peak. Encoding requires one paper pass, zero optimizer steps and a float32 vector file of $4Nd$ bytes plus header. For $N=130{,}855$ and $d=768$ that is 383.36 MiB. Checkpoints cover encoding after lexical preparation.
- **Per request.** The original NumPy code uses one query encoding and $1+J$ full matrix-vector scans for $J$ directed probes, including when only a small subset is eligible. Each scan at the stated scale involves 100,496,640 multiply–accumulates. Eight full paired turns under the defaults would give nine scans. Full sorts, tokenization for literal matches, posting reads, phrase search and membership checks add CPU work. A GPU for neural encoding does not automatically accelerate those NumPy scans.
- **Local checks.** With $R$ builds, shortlist $H$, carrier limit $h$, registry limit $K$ and at most $L$ distinct terms per paper, anchor comparisons cost up to $O(RHh^2L)$. Cached registered memberships and checks of discarded proposals add up to $O((K+RH)BL)$. Exemplar selection costs $O(L\sum_g|G_g|^2)$ over displayed groups. There is no full-corpus all-pairs matrix. Reusing a loaded model and opened index separates cold-start hashing and initialization from search. Report any skipped HTML, validation or exemplar work when timing a set-only adapter.

## Implications for comparison

A shared fixed pool tests the allocation of reading slots. End-to-end search additionally tests the screen and the choice of inspected papers. Match the topic wording, eligible corpus, background statistics, encoder and output cap within each controlled comparison. Track both charged positions and unique inspected IDs. Measure external paper recovery, the fraction of independently documented directions reached, and distinct papers available to represent them. Report underfilled sets and unjudged items. Low embedding similarity alone can reward unrelated papers.

A useful integration experiment can hold the inspected IDs fixed while replacing hard two-anchor reservations with a set selector. It can then hold that selector fixed and change retrieval. This separates gains attributable to discovery from gains attributable to selection. The [original evaluation plan](../../methodological_design/method_evaluation_plan.md) also proposed citation-driven discovery, public assignment alignment and forced future pages. Those are research proposals beyond the original executable search. The new set objective removes any obligation to infer names, yet still requires evidence that the returned papers cover distinct important work.

The smoke artifacts above are local workspace references. The portable archive omits their abstracts and indexes. The implementation includes the sample generator.
