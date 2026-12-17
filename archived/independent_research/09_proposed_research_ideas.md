# 09 · Three hypotheses worth falsifying

None of these ideas is an established novelty or a measured improvement. They represent different possible contributions. The comparison should start with public supervision and a fixed pool of eligible papers. A better optimizer cannot recover directions absent from that pool.

| Candidate | Distinctive question | Training | Best available test | Priority |
|---|---|---|---|---|
| A. Topic-dependent pair agreement | Can the same pair reasonably move apart or together under a new topic? | Frozen control, then small supervised model if support survives | 657 discordant core pairs plus all repeated and ordinary pairs | First as an empirical test. Learning conditional. |
| B. Evidence for a second membership | Does an extra assignment explain a genuinely distinct peer group? | None required | 280 observations in 64 surveys with distinct nonsingleton groups | First practical organization method to investigate |
| C. Reliability of shared-reference evidence | Can we tell when auxiliary IDs help without rewarding hub exposure? | None required, optional calibration later | Paired gain by bibliography coverage and target class | After text controls. Valuable even as a negative study. |

Notation below uses n local papers, d representation dimensions, L spans per paper at most, k proposed directions, e retained local pair relations, M observed incidences, and P supervised pair instances. Budgets and thresholds are variables for a future development design.

## A. Learn or measure a *change* in relatedness

**Motivation and prior art.** [ASPIRE](https://aclanthology.org/2022.naacl-main.331/) uses fine-grained matches. [Controllable clustering](https://aclanthology.org/2025.emnlp-industry.48/) already changes groupings under instructions. [Zhu et al.](https://aclanthology.org/2025.emnlp-main.788/) already use paper aspects. The opportunity is a natural paired comparison in which exactly the same two core IDs have opposing recorded assignments across published contexts. This may expose how much an apparent gain comes from selecting a different set of papers. The survey title does not necessarily identify the intended lens.

**Construction.** Offline, use a frozen representation for each core title and available abstract sentence, retaining offsets. For a query embedding $u_q$ and unit span vectors $h_{i\ell}$, consider a transparent, untrained conditioning control

$$
a_{i\ell}(q)=\frac{\exp(\langle u_q,h_{i\ell}\rangle/\tau)}
{\sum_r\exp(\langle u_q,h_{ir}\rangle/\tau)},\qquad
v_i(q)=\sum_\ell a_{i\ell}(q)h_{i\ell}.
$$

Compare cosine of these pooled vectors to a uniform span average, an instruction-prefix encoder and a representation of the whole paper. Use a defined fallback for zero vectors. A title-only paper has no span choice. All variants see the same raw text. Neither prompt nor weighting may use reference headings.

For a learned variant define a small symmetric feature vector $\phi_q(i,j)$ from conditional cosine, uniform cosine, the largest query-supported span match, evidence availability and optionally the minimum of two query–paper similarities. Let $f_q(i,j)=w^\top\phi_q(i,j)$. Define $y_{sij}=1$ if i and j share at least one direct path of survey s, and zero if both are placed but do not share one. The negative denotes that organization alone. For training contexts $s,t$ with $y_{sij}=1$ and $y_{tij}=0$, consider

$$
\mathcal L=
\operatorname{mean}_{s}\operatorname{mean}_{i<j\in G_s^C}
\mathrm{BCE}(y_{sij},\sigma(f_{q_s}(i,j)))+
\lambda\operatorname{mean}_{(i,j,s,t)}\log(1+\exp(f_{q_t}(i,j)-f_{q_s}(i,j)))+
\gamma\lVert w\rVert_2^2.
$$

The second average should weight each distinct discordant pair equally, then its contrasts equally. Ignore surveys without eligible pairs and disclose counts. The [pairwise logistic idea](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/INR-061-Mitra-neuralir-intro.pdf) is established. The contrast cancels query-invariant pair terms, while the first term identifies absolute co-membership. Compare with the same parameters and examples without the contrast and with a reweighted BCE emphasizing repeated pairs. A learned score may be used to construct the same local affinity matrix for all downstream controls. It does not retrieve papers unless a separate discovery rule is provided.

**Data, cost and failure modes.** At most 43,787 within-survey pairs, 4,045 sharing a path, with only 1,224 opposing context instances before splitting. No unlisted paper is a training negative. Hold out related survey families, and separately purge their paper IDs from training. If too few independent contrasts remain, skip fitting and run only the frozen diagnostic. Offline span encoding scales with total spans. Online pooling costs $O(nLd)$ and full local similarity $O(n^2d)$, or $O(ed)$ for specified pairs. A linear fit with p features costs roughly $O((P+\#\text{contrasts})p)$ per pass after feature construction. No large model is required.

**Falsification.** Compare real topics, swapped topics, constant or masked topics and common paper pools. A pure query-specific intercept can imitate granularity changes, so include a baseline with one predicted density per query and compare centered pair scores as well. Test all repeated pairs for harmful unnecessary flips. Report structure recovery using a common organizer, then end-to-end discovery. If gains vanish after holding candidate sets and granularity fixed, the result is diagnostic evidence against the mechanism. A benchmark adaptation or a context-sensitive loss may merit further literature checks. Query-aware embeddings alone are established.

## B. Require different supporting papers for overlapping assignments

**Motivation and prior art.** An overlap can be real, or merely two names for the same projected members. [Knowledge Navigator](https://aclanthology.org/2024.findings-emnlp.516/) already permits soft assignments. [GoalEx](https://aclanthology.org/2023.emnlp-main.657/) jointly considers descriptions and coverage. [Link communities](https://www.nature.com/articles/nature09182) already allow multiple affiliations. The local problem is preserving distinct supporting peer sets under severe corpus truncation, without credit for repeating a label or a bridge paper.

**One possible rule.** Construct candidate groups from any text-based source, such as factor loadings or agglomerative cuts, and freeze them for the comparison. For paper i remove i from every group's support set before computing its membership. Let $N_g^{-i}$ be the resulting peers. Define a query-aware similarity $s_q(i,j)$ using the same frozen representation for all methods. For a proposed additional assignment to h alongside g, define

$$
D_{h|g}(i)=N_h^{-i}\setminus N_g^{-i},\quad
D_{g|h}(i)=N_g^{-i}\setminus N_h^{-i}.
$$

Require both differences to have evidence before claiming parallel membership. Score the weaker side by

$$
b_i(g,h)=\min\left\{
\max_{j\in D_{h|g}(i)}s_q(i,j),
\max_{j\in D_{g|h}(i)}s_q(i,j)\right\}.
$$

If a set is empty, evidence is insufficient, not a negative scientific label. A maximum over a large group is easy to inflate. Compare its rank against the maxima from same-sized random peer groups drawn within the eligible local pool, with query-relevance strata held fixed. Use a development-chosen support rule or expose a precision–coverage curve. Separate nested candidates from parallel ones. Preserve unsupported assignments as abstentions in the evaluation ledger.

**Workflow and alternative.** Offline prepare core text features only. Online obtain group proposals, freeze them, assign a primary group when supported, then consider additional memberships using peer differences and record supporting text. Never recycle newly assigned papers as support in the same pass. With multiple secondary groups test each against already accepted groups and record order sensitivity. For a joint selection alternative, choose core representatives $S$ to cover the accepted member sets $A_g$ using

$$
\max_{S\subseteq C_q,\ |S|\le b}\sum_{g}\max_{j\in S\cap A_g}c_{jg}
$$

where empty maxima are zero and nonnegative $c_{jg}$ is within-group typicality computed without self-similarity. This is an ordinary coverage objective. A bridge can cover multiple groups. Compare with one representative per direction and report unique-paper cost plus the number of assignments. Require separate evidence if the research question demands distinct examples. Never infer scientific priority from this objective.

**Cost and test.** Pair similarities cost $O(n^2d)$ with dense local storage $O(n^2)$. Naive all-group-pair support checks cost $O(n^2k^2)$ before resampling. Prune to proposed memberships, use set differences, and compare with a simple normalized soft threshold at equal assignment count. For fixed supports the representative heuristic can update marginal gains in $O(bnk)$, excluding typicality construction. No training is necessary. Development calibration needs public groups. Compare no secondary membership, posterior threshold, score-only, removal of i, distinct-peer checks, and size control. Test distinct nonsingletons, raw paths, tiny groups and nested cases separately.

**Risks and potential contribution.** The 280 observations require different nonsingleton sets. The stricter two-way difference is observable in 232 instances across 59 surveys, according to the [membership audit](05_exploratory_data_analysis.md). Report both the complete sample and this applicable subset. True nested or rare directions may lack separate witnesses. Correlated abstracts may produce spurious support, and adding assignments can dilute group precision. Reject the rule if a simple soft assignment attains the same coverage and precision or if only easy cases survive. The potential contribution is a measurable decision to abstain under projection. Overlap and maximum coverage are established ideas.

## C. Distinguish graph evidence from exposure to popular references

**Motivation and prior art.** [Waltman et al.](https://doi.org/10.1162/qss_a_00035) already investigate extended citation relations. [Tumminello et al.](https://pubmed.ncbi.nlm.nih.gov/21483858/) test shared neighbors against bipartite null models. Here a single auxiliary target generates 14.67% of auxiliary pair contributions. The question is whether a rare, jointly observed reference remains informative once bibliography length, year and venue are controlled.

**Construction.** For target class $X\in\{C,O,U\}$ let $d_r$ count observed core sources and $I_i^X$ be paper i's targets in X. A transparent statistic is

$$
T^X_{ij}=\sum_{r\in I_i^X\cap I_j^X}\frac{1}{\max(1,d_r-1)}.
$$

One target of degree d greater than one then contributes a total of $d/2$ across unordered source pairs instead of $d(d-1)/2$. U contributes exactly zero in the numerator. Treat a row with no observed usable bibliography as missing evidence. A simple inverse-frequency or cosine coupling control may suffice.

Estimate the expected statistic and variability under randomized incidence preserving row and column degrees within source year/venue strata when feasible. Swap edges only between sources in the same stratum and class, excluding duplicates, core self-loops and invalid temporal exposures under the chosen snapshot. This preserves each source's observed class length and each target's stratum counts. A stricter null can easily become immobile. Record accepted swaps, mixing diagnostics, seeds and sensitivity to coarser strata. Report unavailable if there is no variation.

Use $z^X_{ij}=(T^X_{ij}-\mu^X_{ij})/\sigma^X_{ij}$ only where the null has support. It is a standardized contrast, not a calibrated probability of relatedness. Test whether additional links above a development evidence threshold improve a fixed text organizer. Separately test expansion before selection, with a textual relevance check and identical inspection budgets. Missing or unstable evidence falls back to text. Explanations show only aggregate overlap and eligible core evidence.

**Costs and decisions.** Offline incidence, masks and degrees cost $O(M+|V|)$. For R randomized snapshots with W swap proposals per snapshot, swap work is $O(RW)$ plus checks and statistic recomputation. For e sampled pairs and mean shorter bibliography length l, hash membership gives about $O((R+1)el)$ additional work. Stream moments, do not store R entire graphs. Avoid query-time randomization until the diagnostic proves useful. No model training or auxiliary text is needed.

**Falsification.** Compare direct edges, unweighted coupling, inverse-degree coupling, matched nulls, shuffled incidences, hub removal and C versus C+O with U as a normalization check. Split new candidate discovery from reorganization. Evaluate loss of small directions, title-only cases where possible and cases with empty lists. Reject null correction if improvements merely reflect shorter lists, broader pools, known label leakage or added computation. If survey-linked data are too complete to test missingness, simulated masking is only a stress test. The contribution would initially be evidence about how a one-sided collection behaves. A new graph algorithm is a stronger and currently unproven claim.

## Choice after investigation

Prioritize A as a low-cost diagnostic and B as a candidate decision rule. Test C only as an independently controlled question. Do not combine all three until each shows value separately. A negative result on A can justify query-independent grouping with topic-dependent selection. A negative result on B favors preserving simple soft evidence and uncertainty. A negative result on C argues for omitting local graph work. A documented, reproducible public projection and its failure cases could be an empirical resource contribution if release terms allow. It does not create new expert annotations.
