# Final focused E6 study

## Decision and evidence

Adopt a 750-paper pool, retrieval divided by its maximum and a unit-weight log citation term. Use clusters for optional organization after selection. This choice provides room for low-ranked foundational papers and gives less influence to citations than applying the previous settings to a larger pool. It carries a measured tradeoff for moderately cited papers and for the overlap-reduced panel. [Exact specification](README.md)

The study reuses the original core snapshot, retrieval features and projected survey labels. The 89 Zhu development topics include 88 linked topics in 47 evaluable families. The 67 earlier Zhu test topics include 65 linked topics in 59 families. The 72 Zhang transfer topics include 71 linked topics in 55 families. The stricter view has 24 linked families after excluding related families and reused assessment IDs. All evaluation panels have already informed this project. Interpret comparisons as exploratory, including the stricter subset. The subset is part of the transfer panel. [Panel construction and public benchmark sources](../refine/reports/02_design.md)

At 15, M is the maximum number of distinct known papers that can be assigned to different direct survey paths, one per paper and path. H is known-paper count. Candidate recall measures known papers in the pool divided by eligible known papers. List recall uses the top 15. Breadth is the fraction of surviving paths touched, allowing one paper to touch several. Unlisted papers are unjudged. For these outcomes average linked topics within each family, then families equally. The goal is a reading list whose papers collectively represent documented directions. These measures use incomplete reference lists and do not measure reader satisfaction.

## Joint development

The 24 main conditions cross four depths, two citation coefficients and three scores. Let \(g\) be pool min–max scaling, \(u\) fused retrieval, \(R=u/\max u\), and \(I=g(\log(1+c))\). Local means \(g(u)+wI\), max means \(R+wI\), product means \(R(1+wI)\). Six further checks cap the number of selections from below retrieval rank 75 at three with weight two, using descending scores subject to the cap. A text-only control completes the grid. No training or new model was involved.

The table gives development utility \(U=M+0.25H\). Higher is better. Pool recall applies to the entire row.

| Depth | Pool recall | Local 1 | Local 2 | Max 1 | Max 2 | Product 1 | Product 2 | Local 2 capped | Max 2 capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 | 23.5% | 1.495 | 1.565 | 1.564 | 1.513 | 1.443 | 1.551 | — | — |
| 200 | 31.1% | 1.666 | 1.651 | 1.728 | 1.678 | 1.414 | 1.578 | 1.707 | 1.728 |
| 750 | 46.6% | 1.674 | 1.487 | **1.718** | 1.488 | 1.359 | 1.564 | 1.657 | 1.657 |
| 1,500 | 55.5% | 1.672 | 1.437 | 1.687 | 1.428 | 1.265 | 1.558 | 1.766 | 1.766 |

Increasing depth from 75 to 750 reduced local weight-two utility by 0.078 but raised local weight-one utility by 0.179. At 750, changing the normalization alone under weight two had almost no effect. Lowering the weight from two to one under maximum scaling raised utility by 0.230. Multiplication protected high retrieval ranks so strongly that product weight two admitted only 0.24 papers per list from below rank 75 at depth 750. It missed the known attention example. The cap worked best at 1,500 and adds a second depth boundary and a quota.

**Why this operating point.** The [plan](plan.md) treats the user-supplied attention example as a design criterion. An initial probe reproduced rank 699 before the grid. Among methods within 0.10 utility of the maximum we preferred those returning that paper at 15. Among these we retained options within 0.05 of the best feasible utility and chose the highest mean query cosine. These are judgment-based tolerances. Neither the example nor the cosine proxy provides independent validation. The criterion uses a paper ID in the development comparison only. The deployed algorithm has no paper-specific rules.

The maximum utility, about 1.766, came from capped depth 1,500. The chosen configuration trailed by about 0.048 and had mean cosine 0.500 against 0.486 and 0.484 for the two capped alternatives. The 200-paper max-weight-one model scored 1.728 but excluded the known case. The final choice is sensitive to these tolerances. The selected method obtained M 1.356 and H 1.447 against 1.226 and 1.358 for the previous refined E6. The earlier system's mean cosine was 0.510. The new score moderates the relevance loss from simply expanding the old pool (0.454), while some loss remains.

[Full grid](results/grid.csv) · [Topic metrics](results/development.csv) · [Development predictions](results/dev_ids.json) · [Decision record](results/lock.json)

## Branch and scoring ablations

The branch alternatives fit K-means to all 750 MiniLM vectors in sorted ID order, using ten starts and seed 42. For \(b\) observed clusters, greedily maximize the marginal gain of

\[
\sum_{i\in S} s_i + b^{-1}\sum_{j=1}^b \mathbf{1}[S\cap C_j\ne\emptyset].
\]

This transfers OldMethod's first-covered-cluster reward and five-cluster design to the current representation. Three clusters test a coarser alternative. The branch experiment isolates the reward with the new retrieval and importance score fixed. Earlier work separately evaluated annual facets. [Historical mechanism](../refine/reports/01_audit.md)

| Development selector | M | H | U |
|---|---:|---:|---:|
| Additive ranking | 1.356 | 1.447 | 1.718 |
| First coverage of three groups | 1.344 | 1.435 | 1.703 |
| First coverage of five groups | 1.343 | 1.434 | 1.701 |

Neither cleared the planned +0.05 threshold. Their observed mean transfer selection times were about 131 and 199 ms, compared with 0.17 ms for scoring and sorting cached candidates. Grouping only the returned set preserves every selected ID and rank by construction. Its browsing value was inspected qualitatively. Human usefulness is unmeasured. [Branch records](results/branches.csv)

## Exploratory comparisons

Cells are M / H at 15. The first two controls remove one signal from the same 750 candidates. The citation-only control retains topical candidate retrieval. The earlier E6 here refers to the immediately preceding refined version.

| Configuration | Full transfer | Strict subset | Earlier Zhu test |
|---|---:|---:|---:|
| Retrieval alone | 0.908 / 1.114 | 0.625 / 0.708 | 1.232 / 1.350 |
| Citation alone | 1.036 / 1.186 | 0.250 / 0.292 | 1.297 / 1.500 |
| Earlier E6, 75 local 2 | 1.636 / 2.044 | 0.958 / 1.042 | 1.989 / 2.319 |
| 200 max 1 | 1.798 / 2.208 | 0.917 / 1.000 | 2.042 / 2.463 |
| Expand only, 750 local 2 | 1.665 / 2.112 | 0.792 / 0.917 | 1.966 / 2.277 |
| 750 local 1 | 1.642 / 2.052 | 0.833 / 0.875 | 2.014 / 2.370 |
| 750 max 2 | 1.626 / 2.045 | 0.708 / 0.792 | 1.935 / 2.263 |
| 750 product 2 | 1.538 / 1.936 | 0.917 / 1.000 | 1.952 / 2.232 |
| 750 local 2 capped | 1.762 / 2.217 | 0.792 / 0.875 | 2.119 / 2.525 |
| 1,500 max 1 | 1.679 / 2.062 | 0.833 / 0.875 | 2.099 / 2.438 |
| Final plus three-branch reward | 1.705 / 2.114 | 0.833 / 0.875 | 1.997 / 2.353 |
| Final plus five-branch reward | 1.676 / 2.085 | 0.833 / 0.875 | 1.997 / 2.345 |
| **Final, 750 max 1** | **1.726 / 2.135** | **0.833 / 0.875** | **2.065 / 2.438** |

| Final vs earlier refined E6 | Candidate recall | List recall | Breadth | ΔM, paired 95% interval | Family wins / ties / losses |
|---|---|---|---|---|---|
| Full transfer | 24.1 → 48.8% | 17.2 → 17.5% | 25.5 → 26.3% | +0.089 [−0.103, 0.297] | 10 / 40 / 5 |
| Strict subset | 20.5 → 49.2% | 13.3 → 11.6% | 22.7 → 20.5% | −0.125 [−0.333, 0.000] | 0 / 22 / 2 |
| Zhu test | 30.5 → 55.4% | 21.8 → 21.8% | 28.9 → 30.6% | +0.076 [−0.127, 0.297] | 11 / 36 / 12 |

The intervals use 10,000 paired family resamples, seed 61213 and percentile endpoints. They are descriptive and unadjusted for multiple comparisons. The larger pool consistently improves access. The lists show mixed results and the strict view loses matches in two families. Among the tested controls, 200 max 1 scores higher on full transfer. Keeping 750 reflects the documented practical preference. An overall improvement in reading-list quality remains uncertain.

In the earlier worked example z70, parameter-efficient fine-tuning, the new pool recovered 24 of 35 known papers versus 11. Both systems selected seven. The final list represented six paths with distinct papers versus five previously. Increasing just the pool left five matches. [All scores](results/evaluation.csv) · [Means](results/summary.csv) · [Paired intervals](results/paired.csv) · [Predictions](results/predictions.json)

### Which references benefit?

Post-selection diagnostic strata use incoming core links as a proxy for visibility. These are micro counts of linked transfer instances. The threshold of 100 is a descriptive choice and has no role at inference.

| Incoming links | Eligible | Earlier E6 | Expand only | Final |
|---|---:|---:|---:|---:|
| 0 | 15 | 0 | 0 | 0 |
| 1–99 | 705 | 110 | 64 | 90 |
| 100 or more | 384 | 43 | 92 | 71 |

Expanding alone replaces many less-cited references. Reducing the weight and changing normalization recovers 26 of the lost count in the middle stratum, while retaining a net gain of 28 highly cited hits over the earlier baseline. On the strict subset the final method retrieved 21 of 193 middle-stratum references versus 25, and both methods missed all 30 high-degree instances. Citations reflect corpus boundaries, publication age and popularity. They cannot establish scientific importance on their own. [Exposure data](results/exposure.csv)

## Practical review

This is an inspection of titles, retrieval ranks and scores on four intentionally chosen CPU queries. No additional human relevance grades were collected. [Complete ranked examples and group assignments](results/live.json) · [Paired alternative lists](results/examples.json)

* **Attention Transformer.** The original Transformer paper has 13,849 incoming core links. Its retrieval rank was 699. Normalized relevance 0.08582 plus importance 1.00000 gave 1.08582 and final rank 11. ViT rose from 107 to second and Swin from 231 to thirteenth. The short query is still dominated by vision papers. A reader looking only at ten results would miss the motivating example.
* **Positional embeddings for length extrapolation in transformers.** The first two papers address length generalization and linear attention biases. YaRN enters at 15 from 79. FlashAttention and SegFormer rise from 343 and 326 to 12 and 14, illustrating residual drift. KERPLE leaves the earlier list. A display group collects eight length-related papers, while another mixes theoretical work and efficient attention.
* **Graph neural networks for molecular property prediction.** *Neural Message Passing for Quantum Chemistry* ranks first. The first display group includes molecular fingerprints, self-supervised learning and geometric models. The more general graph convolution paper enters at 14 from 465. Molecular generation at 11 and 12 is adjacent to the requested task.
* **Retrieval augmented generation for question answering.** The foundational retrieval-augmented generation paper rises from 54 to first. Self-RAG enters from 97 at 14. GQA and VQA rise from 498 and 712, displacing more directly retrieval-oriented work. Grouping brings several visual QA papers together but also groups them with graph retrieval. Example titles support browsing and should not be interpreted as validated branch names.

## Computation and reproducibility

The CPU benchmark alternated the order of the two cached rankers across 72 external topics. Median cached elapsed time was 89.2 ms for final and 92.0 ms for previous E6. Both perform full retrieval scans. The small timing difference is within ordinary runtime variation. Median live CPU query time including encoding was 111.9 ms, with an additional median 14.8 ms for grouping. Timings exclude interpreter startup, initial index verification, model loading and notebook display. The notebook launches a fresh process for each interactive query, so user-visible waits can be longer.

The deployed ranker reproduced all 228 saved benchmark top-15 orders from cached query vectors and four live examples. CPU live queries matched all 72 cached transfer top-15 sets on this run. The historical 75-paper baseline reproduced all 139 archived evaluation lists in order. The new code and evidence live separately under focused. [Measurements](results/timing.csv) · [Verification](verify.py) · [Reproduction instructions](README.md)

The contribution is an empirical decision about retrieval reach, normalization and citation influence, plus a practical separation of ranking from browsing. The evidence supports this choice for the stated tradeoff. Generalization beyond the examined panels, independent validation of direction labels and the causal effect on readers remain open.
