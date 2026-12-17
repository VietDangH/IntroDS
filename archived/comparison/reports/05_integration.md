# A set selector for overlapping directions

## Design choice

The new task rewards a set of useful papers. Requiring two visible anchors for every displayed direction can consume ten of fifteen slots for just five directions. It also gives a shared paper no additional search credit under the current exclusive vote. OldMethod offers cardinality-constrained selection with positive graph evidence. Its historical coverage facets depend on hard clusters and publication years. Neither a new calendar year nor a forced partition necessarily adds a research direction.

Three integrations are plausible. Adding the recommendations from the two systems and truncating them gives the merge order control of the result. Reranking only the displayed anchors prevents any other inspected paper from entering. The implemented alternative uses **the entire inspected pool**. It assigns a limited bonus for covering overlapping, supported directions. Neither a graph observation nor a lexical direction is required for admission. Each component has a counterfactual in the experiment.

## Architecture

~~~text
query and eligible core documents
             |
      cosine + lexical evidence
             |
  screened reciprocal rank fusion
             |
  initial papers and paired pages  ------> inspected pool P
             |                              |          |
    retained peer predicates                |     observed graph
             |                              |          |
     fractional membership C         relevance r  importance I
             |                              |          |
             +--------> greedy set selection <---------+
                                |
                     at most k distinct IDs
~~~

Search is precisely the current policy, with no graph feedback. Lexical evidence and direction-specific retrieval can find papers missing from a plain top list. On the same IDs the OldMethod graph estimates retrospective prominence using the full permitted citation graph. Auxiliary nodes never receive output slots. The current system's citation display is unnecessary for the selector.

## Scoring

Within the candidate pool let $r_i$ be min–max scaled RRF and $I_i$ the normalized nonnegative importance used by E6. The original importance composite weights topic-weighted incoming citations, personalized PageRank and year-cohort percentile by 0.5, 0.3 and 0.2, renormalizing over observed components. A missing composite gets zero bonus. This is the **Light** variant when used alone. It avoids E2's substitution of relevance for missing graph values and limits direct graph leverage relative to E6.

For a retained direction $g$, let $e_{ig}$ be the smaller of the two masked peer similarities, or the other anchor's similarity for an anchor. Only passing members $M_g$ get credit. Write $d_i$ for the number of memberships of $i$. Define

$$
C_{ig}=\frac{\mathbf{1}[i\in M_g]\,e_{ig}}
{\max(1,d_i)\max_{j\in M_g} e_{jg}}.
$$

The denominator is positive because both anchors pass. Dividing by group peak support keeps a strong member within a small direction useful. Dividing by membership count constrains a generic bridge to one unit of total credit. This can underreward a genuine multi-direction contribution. Saturation reduces redundant coverage as the set grows. A singleton or unassigned paper can still enter through relevance or graph evidence.

For $S\subseteq P$, choose up to $k$ papers greedily under

$$
F(S)=\sum_{i\in S}(r_i+0.25 I_i)+0.20\sum_g\min(1,\sum_{i\in S} C_{ig}).
$$

Initialize $S$ empty and $u_g=0$. At each step choose the remaining paper maximizing $r_i+0.25 I_i+0.20\sum_g\min(C_{ig},1-u_g)$ with ascending exact ID ties. Add the paper and update $u_g=\min(1,u_g+C_{ig})$. Stop at $\min(k,|P|)$. There is no gold-dependent input. The extra marginal reward is at most 0.45. The scales are hypotheses selected before outcome measurement.

The modular part is nonnegative. As the set grows each residual $1-u_g$ can only shrink. Hence marginal gains are nonnegative and nonincreasing for a fixed pool and frozen features. The objective is monotone submodular. At each greedy step the remaining gap to a size-$k$ optimum is at most $k$ times the largest available marginal, by diminishing returns. After $k$ steps the achieved fraction is at least $1-(1-1/k)^k$ for a nonzero optimum with enough candidates. This statement applies only to this internal objective. It offers no guarantee for search, gold coverage or reader value.

With $n$ inspected papers and $a$ retained directions, membership assembly after peer scoring takes $O(na)$ storage and time. The straightforward implementation scans every row at each step, using $O(kna+kn)$ operations plus the initial ID sort. Graph and paired-search costs are additional. See the [original selectors](01_old_review.md), [search review](02_current_review.md), [implementation](../recommend.py) and [protocol](03_protocol.md).

## What would count as an empirical contribution?

A useful finding would be an increase in externally matched distinct directions at similar recovery and cost. The integration is a research hypothesis about converting overlapping peer evidence into limited marginal credit, without imposing a taxonomy on the output. Greedy coverage, hybrid retrieval, personalized PageRank and citation weighting are established ideas. No priority claim follows from combining them.

| Contrast | Decision it isolates |
|---|---|
| Combined vs NoCoverage | Value of lexical direction credit on the same paired pool |
| Combined vs NoGraph | Value of the importance bonus given direction credit |
| Combined vs FixedCombined | Effect of replacing a single build on the ordinary pool by paired search and repeated builds, including any graph reseeding |
| Combined vs PairedOld | Change in set selector given identical discovered papers |
| Current vs AlwaysOpen | Whether permanent closure affects output under the same scheduling budget |
| Current vs FixedCurrent | Combined effect of adaptive acquisition and repeated predicate construction |
| FixedCombined vs Light | Direction credit after one build on the same ordinary pool |
| FixedCombined vs OpenCombined | Sensitivity to the semantic screen under ordinary acquisition |

The graph bonus cannot distinguish foundational work from topical but incidental citations. The support signal can still reward superficial wording. Positive internal search gains, high model cosine and induced graph prominence must all be checked against the external outcomes.
