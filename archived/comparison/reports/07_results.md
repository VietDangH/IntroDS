# What the primary comparison found

**OldMethod-Final, the original E6 selector, returned the most distinct documented directions among the three systems under the shared screen.** The effect is small in absolute terms. In the primary condition, E6 recovered about one distinct match per topic at a budget of 15. Its advantage over plain unrestricted hybrid retrieval is unresolved. Removing the screen had a larger observed effect on E6 than switching between any two principal methods.

## Held-out panel and interpretation

The split contains 67 held-out surveys in 61 families. Of those, 65 surveys in 59 families have at least one eligible example. Their 4,544 source placements at the survey–paper level map to 976 exact core instances, 740 distinct core IDs and 602 surviving direct paths out of 1,160. Of the 976 instances, 174 have multiple recorded paths. The 257 distinct papers shared with development motivate the separate analysis below. See [counts](../results/support.json) and [measurement contract](04_measurement.md).

Each eligible family gets equal weight. **Matches** count distinct papers representing different survey paths. **Hits** count distinct known papers. Recall divides hits by eligible examples. Breadth counts paths touched even when several share a representative. Spread uses a distinct representative per matched path. Unlisted selections are unjudged. These columns do not measure reader-rated precision.

### Main results at a budget of 15

| System | Matches | Hits | Recall | Breadth | Spread | No-hit surveys out of 65 |
|---|---:|---:|---:|---:|---:|---:|
| **OldMethod-Final · E6** | **1.037** | **1.172** | **10.74%** | **15.62%** | **12.33%** | 36 |
| Current | 0.740 | 0.859 | 8.99% | 12.51% | 9.92% | 37 |
| Combined | 0.867 | 0.986 | 9.88% | 14.63% | 10.87% | 36 |

Every system had 31 underfilled sets among the 67 surveys, including eight empty results. All three selected a family mean of 9.91 distinct papers. Their mean within-set cosine dissimilarities were 0.0737, 0.0765 and 0.0727 respectively, among sets of at least two. Current produced the highest embedding diversity of the three while recovering the fewest documented directions. Embedding distance alone is a poor substitute for this outcome. Recovery against the original survey denominator was 1.92%, 1.52% and 1.68% respectively. This combines collection coverage and recommendation losses.

### Paired differences

The interval is the 2.5th to 97.5th percentile of 10,000 paired resamples of the 59 eligible families. Positive favors the first method. Wins, ties and losses refer to the primary match count. Intervals are descriptive with no correction for multiple contrasts.

| First minus second | Matches [95% interval] | Hits [95% interval] | Wins / ties / losses |
|---|---:|---:|---:|
| E6 − Current | +0.297 [0.085, 0.551] | +0.314 [0.093, 0.568] | 12 / 44 / 3 |
| E6 − Combined | +0.169 [0.034, 0.339] | +0.186 [0.051, 0.356] | 6 / 52 / 1 |
| Combined − Current | +0.127 [−0.034, 0.314] | +0.127 [−0.034, 0.305] | 9 / 45 / 5 |

The E6–Combined result rests on seven non-tied families. Treat the direction of the difference as provisional beyond this collection. E6 versus ungated hybrid gives +0.011 matches [−0.347, 0.350]. A claim that E6 under the primary screen beats a simple full-list hybrid baseline would overstate this evidence.

### Old variants and other controls

| Policy at 15 | Matches | Hits | What changes |
|---|---:|---:|---|
| E1 | 0.833 | 0.918 | Fused relevance on screened ordinary pool |
| E2 | 0.816 | 0.952 | Mix relevance and importance with fallback |
| E3 | 0.833 | 0.918 | MMR |
| E4 | 0.723 | 0.825 | Weighted facility location |
| E5 | 0.816 | 0.901 | Branch and year coverage |
| E6 | 1.037 | 1.172 | Add the importance bonus to E5 |
| Light | 0.901 | 1.037 | Smaller bonus without facets |
| FacilityR | 0.833 | 0.918 | Relevance and normalized facility location |
| BM25 | 0.845 | 0.895 | All-core lexical ranking without screen |
| Dense | 0.918 | 1.003 | All-core cosine ranking without screen |
| Hybrid | 1.025 | 1.110 | All-core fusion without screen |

BM25, dense and hybrid fill all 15 slots. Their absolute hit counts benefit from this difference. E6 exceeds E1 by 0.203 matches [0.051, 0.373] under identical eligibility and candidate counts.

## Where differences arise

The 0.80 cosine rule, including its exact-phrase exception, let only **190 of 976** held-out known instances through. Median screen size was 21 and 59 of 67 screens were smaller than 200. Ordinary search recovered 130 known instances from 3,696 distinct inspected positions summed over topics. Paired search recovered 129 from 3,594, after charging 3,959 positions. There were 365 simultaneous duplicates. The paired pool differed on nine topics. It introduced 206 additional candidates, gaining two known examples and losing three. These are raw totals, not family means.

The current search launched 135 probes on 24 topics. Thirty-five had positive gain, 12 negative and 88 zero. Keeping all searches open changed **zero final candidate sets** and **zero 15-paper sets**. This run gives no evidence for the benefit of closure. It does not show that two policies will coincide at other budgets. Thirty-nine topics yielded at least one retained group.

| Counterfactual on the same screened corpus | Matches | Hits |
|---|---:|---:|
| E6 on the paired pool | 1.054 | 1.206 |
| Paired relevance only | 0.833 | 0.918 |
| Current display after one ordinary-pool build | 0.655 | 0.740 |
| Current, all searches kept open | 0.740 | 0.859 |
| Combined on ordinary pool with one build | 0.833 | 0.952 |
| Combined without coverage | 0.918 | 1.054 |
| Combined without graph | 0.816 | 0.901 |
| Combined in full | 0.867 | 0.986 |

Changing E6 from ordinary to paired retrieval added only 0.017 matches, with one family win. Given exactly the same paired papers, E6 exceeded Combined by 0.186 [0.051, 0.356]. Combined's coverage term changed 23 lists and yielded zero family wins, 56 ties and three losses relative to its removal. Removing graph evidence instead cost 0.051 matches. Repeated builds and adaptive discovery together helped Current by 0.085 against a single build on ordinary results. The comparison does not attribute this change specifically to renewal.

## Does E6 need all its components?

These **additional diagnostics** followed the development lock and did not affect it. The ordinary pool, 15 slots and E6 coefficients stay fixed except for the named intervention. Full E6 was reproduced on all 67 lists. The no-importance condition reproduced E5. Intervals compare full E6 minus each variant in distinct matches, using the same paired bootstrap procedure.

| Variant | Matches | Hits | Changed lists | Difference [95% interval] |
|---|---:|---:|---:|---:|
| Remove graph importance | 0.816 | 0.901 | 34 | +0.220 [0.051, 0.407] |
| Remove cluster bonus | 1.020 | 1.172 | 15 | +0.017 [0, 0.051] |
| Remove year bonus | 1.020 | 1.155 | 12 | +0.017 [0, 0.051] |
| Remove both facet bonuses | 1.020 | 1.172 | 22 | +0.017 [0, 0.051] |
| Replace importance by min–max observed indegree | 0.918 | 1.071 | 32 | +0.119 [−0.017, 0.305] |
| Replace importance by year-cohort percentile alone | 1.037 | 1.172 | 33 | 0.000 [−0.119, 0.119] |
| Shuffle importance among candidates | 0.647 | 0.749 | 34 | +0.390 [0.153, 0.712] |

YearOnly keeps the coverage facets and uses positive observed incoming degree percentile in the publication year as the only importance component, rescaled within the pool. Removing the year **bonus** leaves this graph component intact. The shuffled control uses one fixed-seed permutation per pool, so it is a single perturbation. The strongest supported observation is the importance of assigning a meaningful bonus to the right papers. The marginal value of PageRank, specialized topic weights and the two coverage bonuses remains uncertain. YearOnly is a promising cost control for independent confirmation.

## Robustness

| Condition | E6 matches / hits | Current matches / hits | Combined matches / hits |
|---|---:|---:|---:|
| 5 slots | 0.528 / 0.613 | 0.362 / 0.412 | 0.401 / 0.469 |
| 15 slots | 1.037 / 1.172 | 0.740 / 0.859 | 0.867 / 0.986 |
| 30 slots | 1.435 / 1.672 | 0.791 / 0.960 | 1.198 / 1.401 |
| 15 slots, evidence unique to held-out split | 0.845 / 0.955 | 0.655 / 0.782 | 0.736 / 0.845 |

Purging cross-split reference IDs leaves 532 survey–paper instances in 61 linked surveys and 55 families. It does not change predictions. The primary ordering persists, but both intervals now include zero. E6 minus Current is +0.191 [−0.018, 0.455] and E6 minus Combined is +0.109 [−0.018, 0.273]. These smaller denominators change the meaning of recall. The split cannot control all overlap in scientific topics or model pretraining.

**Prespecified screen sensitivity.** At 15, ordinary E6 without the gate reached 1.582 matches and 1.777 hits with full lists. The difference against screened E6 was +0.545 [0.254, 0.862]. A one-build Combined selector without the gate reached 1.240 and 1.359 on that same ordinary pool. The ungated 200-paper pools contained 294 known instances. Removing the screen changes rank fusion as well as eligibility. The separate [follow-up](09_followup.md) checks full adaptive policies without the gate. The development lock remains E6 on the primary configuration.

**Evidence.** [Complete tables](../results/summary.csv) · [Paired intervals](../results/contrasts.csv) · [Recorded predictions](../results/test.jsonl) · [Pool diagnostics](../results/diagnostics.json) · [E6 mechanism results](../results/ablation_summary.csv) · [Individual cases](08_cases.md).
