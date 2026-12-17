# 6 · Computation and research conclusions

## Measured costs

The run used Google Colab with a Tesla T4. Timings refer to this runtime and data placement. The [raw timings](../results/timing.json) include per-topic samples. The previous [environment](../../comparison/results/environment.json) and this replay used NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, torch 2.14.1+cu130, transformers 4.57.6 and adapters 1.3.0. Numerical equivalence across devices is approximate.

| One-time work | Observed cost |
|---|---|
| Previous lexical preprocessing | 197.6 s in the original [corpus record](../../comparison/results/corpus.json). Reused here. |
| Reassemble the comparison index | 96.0 s including Drive reads and verification. Used for baselines. |
| MiniLM corpus | 268.6 s through the final saved block, including startup, topic vectors and data preparation. The eight [block timers](../results/mini_manifest.json) sum to 232.8 s. |
| Build compact serving index | 9.63 s from assembled lexical data and verified MiniLM blocks, including core indegrees. |
| Open compact index and load encoder | 1.14 s for checks and index opening, 5.53 s for CPU encoder initialization. Legacy index and graph opening took 12.44 s with cached queries. |
| Training | None. Development selected parameters on public survey evidence. |
| Evaluation | The 72 and 67 topic loops took 107.50 and 101.89 s respectively. They ran concurrently, share computation across variants, and exclude initialization. These times should neither be summed for wall time nor divided by system count to infer latency. |

The serving files total 364,099,860 bytes (347.2 MiB), including a 200,993,408-byte float32 matrix, 523,548 bytes of indegrees, a 162,582,528-byte SQLite index and metadata. Model files are separate. The process high-water mark before loading the legacy engine was approximately 1.29 GiB RSS. This includes Python, imported research libraries, setup and a CPU model. It is an observed process footprint, not a lower bound on RAM. No separate peak GPU estimate is claimed for MiniLM.

## Per-query costs

The [sequential benchmark](../benchmark.py) used 72 transfer topics and one CPU thread for numerical libraries. Query embeddings were cached for the first three rows. E6 used GPU PageRank. Final used a CPU matrix scan, two rank lists and a fixed-size rerank including metadata lookup. The two legacy timings exclude the timed E1–E5 selectors inside the shared adapter. They include remaining adapter overhead and can be affected by cache warmth and shared runtime load. Each legacy mode had a warmup. These are implementation comparisons, with no controlled claim about hardware-independent speed.

| Time in ms at 15 | Mean | Median | P95 |
|---|---:|---:|---:|
| E6 original | 196.3 | 188.1 | 323.0 |
| E6 open | 389.6 | 286.9 | 910.0 |
| Final cached | 85.3 | 82.5 | 108.5 |
| MiniLM CPU encoding alone | 18.0 | 17.1 | 23.0 |
| Final live CPU including encoding | 102.9 | 100.0 | 128.8 |

Mean cached time was about 2.3 times lower than screened E6 and 4.6 times lower than open E6. Open E6 averaged 219 ms in retrieval, 60 ms for graph calculations, 101 ms on facets and 6.5 ms in the E6 selector. Optimizing greedy selection alone would address little of the measured cost. Final still sorts full arrays, and a smaller pool does little to reduce dense scans.

The cached T4 queries reproduced all 139 experimental final lists exactly. In live float32 CPU inference 68 of 72 top-15 **sets** agreed exactly with cached inference. The other four differed by one paper each. The mean intersection was 14.944. A single-query live encoder and a padded half-precision batch can produce different ranks close to a tie. Use cached vectors for exact replay.

## Scaling

Let \(T\) be indexed tokens, \(P\) term–document postings, \(E\) observed links, \(d=384\), \(B=75\), and \(P_q\) the postings visited by the unique query terms. Let \(F(l)\) denote one encoder pass at length \(l\le256\). Ignoring database page management, offline core indexing and counting require \(O(T+E+N\log N)\) for scanning and stable ID sorting plus \(\sum_i F(l_i)\) for encoding. Storage is \(O(P+Nd+N)\) plus vocabulary, titles and encoder weights. Updates affect document frequencies, mean lengths and incoming counts, so pin or refresh them together.

The current implementation uses \(O(F(l_q)+P_q+Nd+N\log N+B\log B)\) query work plus result lookups. It uses \(O(N+B)\) extra ranking space and encoder workspace. Stable sorting dominates the rank computation. The original selector also computes topic-weighted incoming mass, iterative PageRank over all graph nodes and edges, candidate clustering and greedy facet gains. With \(V\) nodes, \(I\) iterations, \(R\) restarts, \(J\) K-means iterations, \(C\) clusters and \(A\) facet columns, these add approximately \(O(E+I(V+E)+RJB C d_\mathrm{old}+kBA)\) for candidate size \(B\) in the baseline. Here \(d_\mathrm{old}=768\). Final avoids storing the graph at query time.

## Contribution and scope

The practical contribution is a controlled simplification of an existing system. The evidence separates the cost of rejecting candidates, the influence of citation normalization and the small average contribution of explicit coverage on these panels. The factorial comparison and the later depth reversal also show why sequential component deletion can mislead. The implementation records scores and ranks for audit without generating unsupported claims of influence.

[Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114), [MiniLM embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and combining [citation and content evidence in paper recommendation](https://www.jstage.jst.go.jp/article/transinf/E104.D/8/E104.D_2020BDP0008/_article/-char/en) have established precedents. The strongest research claim is empirical and methodological. This study does not establish priority for the score, an intrinsically new recommendation algorithm, causal scientific importance or improved learning by readers.

**Final decision.** Use the locked 75-candidate method at 15. It gives strong gains over the adopted screened reference, removes dependence on a query-time graph and is operational on CPU. The best evidence against a stronger claim is the near tie against open E6 on the overlap-reduced panel, the missed depth interaction and severe suppression of uncited papers. The method is better suited to finding established core work than surveying recent or under-cited work. No evidence supports deploying it as an exhaustive reading list, a chronology or an explanation of scientific lineage. A new independent comparison should prespecify pool depth and citation weighting jointly and include an explicit recent-paper endpoint.
