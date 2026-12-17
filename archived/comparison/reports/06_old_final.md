# OldMethod-Final · keep E6 on the shared retrieval interface

**Decision.** Use the original E6 selection rule with its historical graph and coverage settings. The final implementation reuses the original selector. The input layer is the common core-only index and retrieval rule specified in the [protocol](03_protocol.md). E6 won against the five other variants and both proposed changes. No evidence here establishes that a new selector improves E6.

## Why these alternatives

Relevance-only E1 checks whether any diversification is useful. E2 tests whether a graph signal improves ranking. MMR in E3 discourages repeated content, while facility location in E4 chooses exemplars of candidate demand. E5 tests cluster and publication-year coverage. E6 adds graph importance to E5. Two plausible modifications were fixed in advance.

* **Light** keeps the same graph composite, omits facets and reduces the bonus to 0.25. This limits the effect of hub papers. It also supplies the modular term in the combined proposal.
* **FacilityR** adds a direct relevance reward to facility location. The coverage contribution is $5\sum_j r_j\max_{i\in S}\max(0,u_j^\top u_i)/\sum_j r_j$, with zero contribution for empty demand. Thus its scale does not grow with pool size. The upper bound of 5 is a design choice. This change can prevent central off-topic exemplars, but near-uniform high cosine can make later coverage gains too small to matter.

Each alternative receives the same 200-position ordinary pool and 15 output slots. There is no per-query tuning. Development predicts sets first, scores them against direct core placements, then writes the winning selector into [lock.json](../results/lock.json). There were 89 development surveys, 88 with linked papers. The evaluable surveys form 47 families. The 40-survey family receives one vote, as does each singleton family. This weighting limits dominance by recurring topics but yields less precision for highly varied large families.

## Development evidence

Family means at 15. A distinct match pairs a different known paper to each surveyed direction reached. The last column removes each reference paper appearing in the other split while keeping all predictions unchanged. This sensitivity retains 46 development families. It was computed after the primary choice.

| Rule | Distinct matches | Known papers | Matches after removing shared IDs |
|---|---:|---:|---:|
| E1 | 0.354 | 0.376 | 0.293 |
| E2 | 0.377 | 0.378 | 0.316 |
| E3 | 0.354 | 0.376 | 0.293 |
| E4 | 0.310 | 0.331 | 0.248 |
| E5 | 0.376 | 0.397 | 0.315 |
| **E6** | **0.510** | **0.575** | **0.405** |
| Light | 0.420 | 0.441 | 0.360 |
| FacilityR | 0.354 | 0.376 | 0.293 |

Source files include the [development predictions](../results/dev.jsonl), [primary lock](../results/lock.json) and [sensitivity result](../results/sensitivity.json). The lock was saved at 08:18:31.139 UTC on 13 December 2026. The held-out phase began at 08:18:31.260 UTC. No held-out score was used to choose these terms or weights.

## Final algorithm

For a topic, the shared adapter uses frozen SPECTER2 ad hoc query and document vectors, lexical evidence and reciprocal rank fusion. The primary screen allows cosine at least 0.80 or a full literal topic match under normalization. From the first 200 eligible positions form pool $P$. Compute pooled relevance $r$ and the E6 importance $I$ as defined in the [source review](01_old_review.md). Title-only papers and papers with empty or incomplete bibliographies remain eligible. A missing graph signal receives zero bonus. Use five K-means branches or fewer when necessary, ten initializations and seed 42. Use single publication years as the second facet family. Let $B$ and $Y$ be counts of observed branches and years.

$$
F(S)=\sum_{i\in S}(r_i+I_i)+
\frac{|\bigcup_{i\in S}\mathrm{branch}(i)|}{B}+
\frac{|\bigcup_{i\in S}\mathrm{year}(i)|}{Y}.
$$

Omit an empty facet family. At each step, add the paper with highest relevance plus importance plus $1/B$ for a previously unseen cluster and $1/Y$ for a previously unseen observed year. Resolve ties by ascending ID. Stop at $\min(k,|P|)$. This uses the original nonnegative saturated coverage objective in [selection.py](../../OldMethod/research_roadmap/selection.py). The algorithm does not require publishing a taxonomy. Both facet families together can add at most two units to the entire set, while the modular terms can contribute up to two units per paper. The relative influence of coverage typically decreases as more papers are selected.

## Limits of finalization

This choice is conditional on one representation, a common screen and the stated survey population. It does not recover the historical notebook's encoder or pool size. The graph can prefer established papers, title-based topics can miss synonyms, and a year bonus can allocate a slot to an incidental outlier. A simpler explanation of E6's gains is that popularity correlates with survey inclusion. The additional [mechanism checks](07_results.md) assess that possibility. Retain E1–E5, Light and FacilityR as controls. Do not claim the full graph composite or any particular year bin is necessary solely because E6 won the development comparison.
