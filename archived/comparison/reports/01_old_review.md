# 1A · What OldMethod actually optimizes

**Decision for a recommendation task.** Treat E1–E6 as six selection rules operating on a shared candidate set. Keep E1 as the relevance control. E4 is the clearest test of whether a small set represents a larger relevant population. E5 and E6 test a different idea, rewarding first coverage of a cluster or year. A final version should earn its added terms on development topics. The supplied materials contain no outcome that establishes a winner.

## Scope of evidence

The supplied [README](../../OldMethod/README.md), [Colab notebook](../../OldMethod/Research_Paper_Set_Selection_Colab%20%282%29.ipynb) and 51 Python files under [research_roadmap](../../OldMethod/research_roadmap/) describe a working implementation path. The notebook has 15 cells with no saved outputs. The folder contains no result tables, saved configurations from completed runs, model artifacts, annotations or test logs. The referenced **docs**, **tests**, **scripts**, **examples**, requirements lists and sample data are absent from this copy. In particular, the Colab install cell expects a missing requirements file. Display-only execution is the notebook default. These facts limit the historical evidence to code and settings. Any newly measured results belong to the current comparison.

### Which configuration is historical?

| Setting | Generic library | Historical preset | Supplied notebook |
|---|---|---|---|
| Model | all-MiniLM-L6-v2 | MiniLM at commit 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 | Qwen/Qwen3-Embedding-0.6B at commit 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 |
| Embedding batch size | 64 | 64 | 8 |
| Relative weights for topic, PageRank and year | 1, 0, 0 | 0.5, 0.3, 0.2 | 0.5, 0.3, 0.2 |
| Year bin width | 5 | 1 | 1 |
| Candidate count and output size | Runner defaults 300 and 15 | Per call | 1,500 and 15 for the query “NLP” |
| Extended candidate generation, Louvain and bridge scoring | Off | Off | Off |

Source locations include [configuration/root.py](../../OldMethod/research_roadmap/configuration/root.py#L75), [retrieval settings](../../OldMethod/research_roadmap/configuration/retrieval.py), [analysis settings](../../OldMethod/research_roadmap/configuration/analysis.py), [graph settings](../../OldMethod/research_roadmap/configuration/graph.py), and notebook section 3. Calling the preset alone does not select Qwen. Running the six selectors with another encoder, a common retrieval pool, different preprocessing or a reduced graph is a controlled transfer of the corresponding rules. Identify those changes when interpreting a comparison.

## Retrieval and observation model

The notebook reads **papers_final.jsonl** and **references_final.jsonl**. The normalizer builds a sparse binary matrix $A$ indexed by all metadata IDs and observed edge endpoints. $A_{ui}=1$ means that $u$ cites $i$. It drops self-loops, collapses duplicate edges and, by default, retains the first record per metadata ID. Bibliography flags distinguish observed empty, observed nonempty, missing and unobserved cases. A target without text can remain an endpoint. The generic retriever permits outside metadata with text by default. Keeping the paper table core-only and checking every recommended ID against the permitted core view avoids inadvertently making those records selectable. See [data.py](../../OldMethod/research_roadmap/data.py) and [retrieval.py](../../OldMethod/research_roadmap/retrieval.py#L156).

The retriever cleans HTML and whitespace, applies NFC normalization and joins the available title and abstract with a period and a space. It prefers separate query and document encoding methods and falls back to a general encoder. Float32 vectors are unit normalized. The original dense search is exact inner product. The lexical path uses lowercased word tokens, BM25 with $k_1=1.5$, $b=0.75$ and query term frequencies. To request $n$ candidates, take the top $2n$ positive lexical scores and top $2n$ dense scores, limited by availability. Dense matches have no minimum cosine. Rank the union by

$$
h_i=\sum_{s\in\{\mathrm{lexical},\mathrm{dense}\}\,:\,i\in L_s}
\frac{1}{60+\mathrm{rank}_s(i)} .
$$

Retain the first $n$, resolving exact ties by string ID. Retrieval exports $h_i/\max_j h_j$. Selection applies a further pool min–max normalization $r_i=\mathcal N(h_i)$. A constant positive feature maps to one and a constant nonpositive feature maps to zero. Varying $n$ can therefore alter both the initial fusion and the score gaps between retained items. See [candidate ranking](../../OldMethod/research_roadmap/retrieval.py#L460) and [selector normalization](../../OldMethod/research_roadmap/selection.py#L24).

## Three graph features

For the historical weights let $G_i$ denote the final graph feature scaled for selection. Its construction in [graph.py](../../OldMethod/research_roadmap/graph.py#L146) and [utils.py](../../OldMethod/research_roadmap/utils.py#L76) matters to replication.

1. **Topic-weighted citations.** Each text-eligible citing paper distributes its nonnegative dense query cosine over its complete observed bibliography. With $d_u=\sum_j A_{uj}$ and unit vectors $x_u$, this gives $T_i=\sum_u A_{ui}\max(0,q^\top x_u)/\max(1,d_u)$. A citer outside the candidate set can contribute. Removing outside targets changes the denominator.
2. **Personalized PageRank.** Seeds are proportional to the candidate retrieval scores before selector min–max normalization. Follow citing-to-cited edges with probability 0.85. Return dangling mass to the seeds. Use an absolute $L_1$ change threshold of $10^{-8}$ with at most 200 iterations. A nonconverged result is unavailable. A graph reduced to core nodes and renormalized changes both the walk and the destinations of its mass.
3. **Year-relative influence.** Rank $\log(1+\mathrm{indegree})$ among metadata papers in the same year, including zeros. Ties use midpoint ranks. The monotone log transform leaves ranks unchanged. When fewer than 20 records are available, expand symmetrically up to five years and then fall back to the global known-year cohort. The default count is observed indegree, independent of the supplied global citation-count metadata.

Topic and PageRank require an observed incoming edge from a scored citer. Year-relative influence requires a usable cohort score and positive observed indegree under the default policy. Min–max scale each feature over available pool entries. For each paper form the weighted mean over its available features, redistributing the weights proportionately. Min–max scale that composite over observed candidates once more to obtain $G_i$. The fallback used when no feature is available depends on the selector.

The three terms can reward similar papers. For example, homogeneous positive query cosines make the first term close to degree-discounted incoming citations. Year ranking reduces one age effect but cannot repair missing bibliographies. In a survey-based evaluation, remove the source survey and known duplicate records from text statistics, graph rows and columns before computing these quantities. Otherwise the source bibliography can directly increase the scores of the evaluation targets.

## E1 through E6

Let $S$ be the selected set and $c_{ij}$ the cosine between unit document vectors. The default objective coefficients are in [configuration/selection.py](../../OldMethod/research_roadmap/configuration/selection.py). [select_papers](../../OldMethod/research_roadmap/selection.py#L189) returns exactly $\min(K,n)$ distinct IDs. Ties favor the smaller string ID.

| Rule | Implemented selection | Implication for a short reading list |
|---|---|---|
| E1 | Top $K$ by $r_i$ | Preserves strong matches. Repeated near-identical papers receive no redundancy penalty. |
| E2 | Top $K$ by $0.7r_i + 0.3G_i$, substituting $r_i$ for missing $G_i$ | Can surface heavily supported papers. No direct incentive to cover different directions. |
| E3 | Repeatedly maximize $0.7r_i-0.3\max_{j\in S}c_{ij}$, with zero redundancy at the first step | Discourages local repetition. A distant paper can be unusual yet peripheral. Negative cosine is retained. |
| E4 | Greedily maximize $\sum_{j\in C}r_j\max_{i\in S}\max(0,c_{ji})$ over candidate set $C$ | Each candidate contributes demand for a good representative. Only the represented paper carries weight, so a low-relevance item can win by being central to many high-weight items. |
| E5 | Greedily maximize $\sum_{i\in S}r_i+H(S)$ | Rewards the first member of each observed branch and period. Publication time is a separate proxy from direction. |
| E6 | Greedily maximize $\sum_{i\in S}(r_i+G_i)+H(S)$, setting missing $G_i$ to zero | Combines coverage and influence. The full unit graph bonus can dominate a small coverage gain. |

The default coverage function is $H(S)=\sum_f w_f\min(1,\sum_{i\in S}M_{if})$. Membership $M$ is binary. [Candidate K-means](../../OldMethod/research_roadmap/communities/discovery.py#L89) uses unit document vectors sorted by ID, Euclidean distance, seed 42, ten initializations and at most five clusters, capped by the number of unique vectors. [Facet construction](../../OldMethod/research_roadmap/facets.py#L151) gives each observed cluster weight $1/B$ and each observed year weight $1/Y$ for $B$ clusters and $Y$ years. Missing years confer no temporal coverage. Interaction facets are off. The default [TF-IDF names and nearest-centroid examples](../../OldMethod/research_roadmap/communities/naming.py#L62) summarize clusters without selecting or reserving examples in the final reading list.

**Scale matters.** With five clusters and ten years, an unseen branch earns 0.20 and an unseen year 0.10. A paper covering both can gain at most 0.30 over one covering neither, even in E6 where graph importance alone can range from zero to one. Across a whole selection the total default facet bonus is at most two. Once all facets have appeared, only the modular terms can distinguish further choices. Where all graph evidence is missing, E2 reduces to E1 and E6 to E5.

For E4 the marginal gain sums improvements over the existing best similarity for each demand paper. For E5 and E6 the remaining reward for a facet decreases with coverage. These diminishing returns, fixed nonnegative terms and zero empty-set value justify the standard greedy bound on each fixed objective. They do not establish a bound for external direction coverage, relevance, an adaptive retrieval loop or E3. Recomputing weights or assignments after each choice would require a separate argument.

## Engineering cost and extensions

Let $N$ be the number of indexed documents, $d$ the dimension, $V,E$ graph size, $a$ the number of observed facets, and $t$ the number of PageRank iterations. These are analytical costs derived from the implementation.

| Stage | Work and storage |
|---|---|
| One-time indexing | Stream metadata and adjacency, deduplicate and hash inputs, encode all eligible texts and build sparse postings. Disk vectors need $4Nd$ bytes, and exact FAISS stores a further vector copy in memory. CSR needs $O(V+E)$ storage. |
| Per-query retrieval and graph | Encode the query, scan $O(Nd)$ dense values and score matching postings. The original graph path also calls query encoding and dense relevance over the full eligible set. Topic aggregation is linear in graph size. PageRank costs $O(t(V+E))$. |
| Per-query facets | K-means costs approximately $O(10 I n B d)$ for $I$ iterations per start, plus candidate-local text naming and $O(na)$ coverage storage. |
| Selection | Every selector normalizes candidate vectors at $O(nd)$ cost. Further work is $O(n\log n)$ for E1/E2, $O(Knd)$ for E3, $O(n^2d+Kn^2)$ for E4 and $O(Kna)$ for E5/E6, alongside ID tie ordering. E4 materializes a float64 candidate similarity matrix. At 1,500 candidates it occupies about 17.2 MiB before temporary arrays. |

The [pipeline](../../OldMethod/research_roadmap/pipeline.py#L212) prepares graph features and facets once for all requested methods on a nonempty pool. Its selector timer excludes both costs. Standalone E1 requires neither. A fair latency report should separate shared work, method-specific preparation and selection, and disclose whether query vectors or graph features were reused.

The [embedding cache](../../OldMethod/research_roadmap/retrieval.py#L241) records a fingerprint derived from cleaned text, sorted IDs and retrieval configuration. It flushes each chunk before advancing the manifest. Reuse depends on model revision, normalization, document-view compatibility, complete row coverage and exact ID alignment. The embedding cache alone does not establish that a survey-excluded lexical index or graph is safe to reuse.

[ResearchFramework](../../OldMethod/research_roadmap/framework.py#L111) also implements bounded citation expansion, graph propagation for candidate retrieval and source fusion. Other optional modules include [semantic neighbors](../../OldMethod/research_roadmap/relations/semantic.py), [bounded co-citation and coupling](../../OldMethod/research_roadmap/relations/overlap.py), Louvain communities, [bridge features](../../OldMethod/research_roadmap/scoring/bridge.py) and a [composable objective engine](../../OldMethod/research_roadmap/objectives/components.py). Enabling graph retrieval can change the candidate pool and the meaning of selector relevance. The default extended fusion path uses dense query relevance for selection. Such a change needs its own ablation. The supplied notebook leaves those extensions inactive.

## Implications for comparative evaluation

The original [evaluation interfaces](../../OldMethod/research_roadmap/evaluation.py) support external graded relevance, single categorical branch or milestone labels and optional ordering preferences. They require unique query–paper judgments. An overlapping survey taxonomy needs a separate many-to-many mapping to count all distinct groups a paper can represent. The notebook does not conduct this external evaluation. Its cluster coverage, temporal spread, cosine diversity, mean relevance and graph importance describe the generated output. Using them to certify their own selectors would reward optimization of the same proxies.

For the new objective, report exact-ID recovery alongside independent group coverage and the number of supported items. Distinguish a missing benchmark match from a verified irrelevant paper. An E4-style design can add a direct relevance term to control central but peripheral selections, provided the two terms are scaled and assessed on development topics. A graph or year term should be retained only if its incremental value survives a matched-pool test and the intended information-access policy. These are design hypotheses derived from the code, with no historical performance claim.
