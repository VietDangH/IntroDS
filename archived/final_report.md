# Topic-Conditioned Representative Scientific Paper Recommendation with E6

## 1. Problem Formulation

### 1.1 Research objective

Given a research topic and a fixed reading budget, recommend papers that are relevant, influential within the corpus, and representative of distinct research directions. This study tests whether combining lexical and semantic retrieval with citation-based reranking improves recovery of survey references and coverage of directions through distinct papers.

### 1.2 Corpus, inputs and outputs

Let $\mathcal D=\{p_1,\ldots,p_N\}$ be the fixed collection of eligible **core papers**. Each paper $p_i$ has a unique, case-sensitive identifier, title $t_i$, possibly empty abstract $a_i$, publication year $y_i$, and set of observed reference identifiers $\mathcal R_i$. An edge $(j,i)$ means that $p_j$ cites $p_i$. The observed internal citation graph is

$$
\mathcal G=(\mathcal D,\mathcal E),\qquad
\mathcal E=\{(j,i):p_j,p_i\in\mathcal D,\ j\ne i,\ \operatorname{id}(p_i)\in\mathcal R_j\}.
$$

The input is a free-text topic $q$ containing at least one letter or number and a requested list length $k$. The output is an ordered sequence $\pi_k(q)=(p_{i_1},\ldots,p_{i_k})$ of distinct members of $\mathcal D$. Write $S_k(q)$ for the corresponding unordered set. The experiments use $k=15$.

### 1.3 Formal task

For each topic, retrieval defines a candidate set $C_B(q)\subseteq\mathcal D$ of size $B$, with $k\le B\le N$. Let $\mathcal P_q$ denote the set of research directions associated with the topic, and let $A_q\subseteq\mathcal D\times\mathcal P_q$ specify which papers provide examples of which directions. A paper may exemplify several directions. For a reading list $S$, define its representative coverage as

$$
M_q(S)=\max_{F\subseteq A_q\cap(S\times\mathcal P_q)} |F|
\quad\text{subject to}\quad
\deg_F(v)\le 1\quad\text{for every }v\in S\cup\mathcal P_q .
$$

The task is to obtain high $M_q(S_k)$ and recover relevant papers. Paper–direction assignments are latent at inference. Evaluation uses observed survey assignments, while E6 ranks by a surrogate based on textual relevance and citation prominence.

## 2. Proposed Method

E6 ranks papers in three steps. It retrieves papers by keyword match and semantic similarity, combines the two rankings to form a pool of 750 candidates, and reranks that pool using relevance and citations.

### 2.1 Offline preprocessing

The system indexes the terms in each paper's title and abstract for keyword search, giving both fields equal weight. It uses the same text to build a semantic representation with pretrained all-MiniLM-L6-v2. The model encodes up to 256 tokens as a 384-dimensional unit vector. The system uses the title alone when the abstract is missing. [Index and encoder settings](refine/final.py)

The system also counts how many other core papers cite each paper. For paper $p_i$, this observed citation count is

$$
c_i=\sum_{j=1,\ j\ne i}^{N}\mathbf 1[\operatorname{id}(p_i)\in\mathcal R_j].
$$

Each citing paper contributes at most one citation to this count.

### 2.2 Semantic and lexical retrieval

**Semantic retrieval.** MiniLM maps the query and every paper into the same vector space. Papers whose vectors point in similar directions to the query receive higher cosine similarity. With query vector $x_q$ and paper vector $x_i$, the score is

$$
d_i(q)=x_i^\top x_q.
$$

Rank all papers by decreasing $d_i(q)$ to obtain one-based semantic ranks $r_D(i)$.

**Keyword retrieval.** BM25 ranks papers by how well their titles and abstracts match the query terms. It gives more weight to rare terms and accounts for document length. E6 scores each distinct query term once and uses $k_1=1.2$ and $b=0.75$. Let $b_i(q)$ be the BM25 score. Papers with positive scores receive one-based lexical ranks $r_L(i)$ in descending score order. Break ties in all rankings by ascending case-sensitive paper ID. [BM25 reference](https://doi.org/10.1561/1500000019)

### 2.3 Reciprocal rank fusion and candidate selection

Reciprocal rank fusion (RRF) rewards papers that rank highly in either search. E6 gives both rankings equal weight and uses offset $\kappa=60$.

$$
u_i(q)=\frac{1}{\kappa+r_D(i)}
+\begin{cases}
\dfrac{1}{\kappa+r_L(i)},&b_i(q)>0,\\
0,&b_i(q)=0.
\end{cases}
$$

Let $\operatorname{Top}_B$ return the set of papers occupying the first $B$ positions in descending score order. The candidate set is

$$
C_B(q)=\operatorname{Top}_B\big((p_i,u_i(q))_{i=1}^N\big),\qquad B=750.
$$

Rank the full dense list and all positive lexical matches before applying the 750-paper cutoff to the fused ranking. [Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114)

### 2.4 Normalization and citation importance

Let $C=C_B(q)$ be the candidate pool. E6 puts text relevance on a common scale within each query by dividing each fused score by the largest in the pool.

$$
R_i(q)=\frac{u_i(q)}{\max_{j:p_j\in C}u_j(q)} .
$$

For any candidate feature $v$, define $v_{\min}=\min_{j:p_j\in C}v_j$ and $v_{\max}=\max_{j:p_j\in C}v_j$. The implementation uses

$$
g_C(v_i)=
\begin{cases}
(v_i-v_{\min})/(v_{\max}-v_{\min}),&v_{\max}>v_{\min},\\
1,&v_{\max}=v_{\min}>0,\\
0,&v_{\max}=v_{\min}\le 0 .
\end{cases}
$$

Citation importance is

$$
\ell_i=\ln(1+c_i),\qquad I_i(q)=g_C(\ell_i).
$$

The logarithm reduces the influence of very large citation counts. The scaling uses the full candidate pool, including uncited papers.

### 2.5 Final objective and inference

The final method uses an additive score with unit citation weight

$$
\boxed{s_i(q)=R_i(q)+I_i(q)}.
$$

E6 solves the fixed-cardinality problem

$$
S_k^*(q)\in\underset{S\subseteq C,\ |S|=k}{\arg\max}
\sum_{p_i\in S}s_i(q).
$$

For $1\le k\le750$, sorting by decreasing $s_i(q)$ and taking the first $k$ papers maximizes this additive objective. [Final implementation](focused/final.py) · [Locked configuration](focused/results/lock.json)

## 3. Experiments and Results

### 3.1 Evaluation setup

We form queries from survey titles or topics by removing standard phrases such as “A Survey of”. We match TaxoBench-CS (Zhu et al.) references to core papers by exact ID and TaxoBench (Zhang et al.) references by unique normalized title. [TaxoBench-CS](https://aclanthology.org/2025.emnlp-main.788/) · [TaxoBench](https://arxiv.org/abs/2601.12369) · [Zhu matching procedure](comparison/prepare.py) · [Zhang matching procedure](refine/panels.py)

We identify each research direction by its full path in the survey taxonomy. A paper can belong to several directions, but counts once per survey in Table 1. A query is linked if at least one assigned reference matches a core paper. We use Zhu development for tuning and ablations, and Zhu test and Zhang full for the primary comparison. Both primary panels had been examined before and provide exploratory evidence. Appendix A describes query families and the reduced Zhang panel.

**Table 1. Evaluation panels and corpus linkage**

| Panel | Queries | Linked queries | Linked families | Placed instances before projection | Eligible instances |
|---|---:|---:|---:|---:|---:|
| Zhu development | 89 | 88 | 47 | 6,378 | 1,721 |
| Zhu test | 67 | 65 | 59 | 4,544 | 976 |
| Zhang full | 72 | 71 | 55 | 3,815 | 1,104 |

### 3.2 Evaluation metrics

Let $G_q$ be the eligible reference papers for query $q$, $P_q(i)$ the direct paths for $p_i\in G_q$, and $\mathcal P_q^{\mathrm{obs}}=\bigcup_{p_i\in G_q}P_q(i)$ the surviving paths. Let $H_q=S_k(q)\cap G_q$ be the hits and $D_q=\bigcup_{p_i\in H_q}P_q(i)$ the directions they touch.

$$
\begin{aligned}
\operatorname{Matches}@k &= M_q(S_k),\\
\operatorname{Hits}@k &= |H_q|,\\
\operatorname{Recall}@k &= |H_q|/|G_q|,\\
\operatorname{Breadth}@k &= |D_q|/|\mathcal P_q^{\mathrm{obs}}|,\\
\operatorname{PoolRecall}@B &= |C_B(q)\cap G_q|/|G_q|.
\end{aligned}
$$

Matches uses the maximum matching from Section 1.3 on the observed edges from hit papers to their assigned paths. Each paper and direction can supply at most one match. Breadth counts every touched direction. Pool Recall measures how much reference evidence is available before reranking. All five metrics depend on membership at the cutoff. Unlisted recommendations remain unjudged. [Metric implementation](comparison/metrics.py)

**Worked example.** Suppose a survey has two directions, $A$ and $B$. Paper $p_1$ is assigned to both and paper $p_2$ only to $A$. With only $p_1$ selected, Breadth is $2/2$ and Matches is 1 because $p_1$ can represent only one direction in the matching. With both papers selected, assign $p_2$ to $A$ and $p_1$ to $B$. The maximum matching now has size 2, while Breadth remains $2/2$.

Compute each metric per linked query, average within each family, and then weight all linked families equally. A linked family contains at least one linked query. Paired differences subtract the comparator's family mean from E6's for the same queries. The descriptive 95% intervals use 10,000 paired family bootstrap resamples (seed 61213) and are unadjusted for multiple comparisons. [Aggregation and bootstrap](final_comparison/consolidate.py)

### 3.3 Baselines and primary comparison

All systems use the same corpus, queries and evaluation labels, and return 15 recommendations from 750 candidates. Hybrid RRF, Citation-only and Final E6 use the same candidates. [Query-level results and provenance](final_comparison/results/query_metrics.csv)

**Table 2. Ranking rules**

| Method | Candidate generation | Score for selecting 15 papers |
|---|---|---|
| BM25 | Highest positive BM25 scores on title and abstract | $b_i(q)$ from Section 2.2 |
| MiniLM | Highest cosine similarities over all core papers | $d_i(q)$ from Section 2.2 |
| Hybrid RRF | Top 750 by equal-weight BM25 and MiniLM rank fusion | $u_i(q)$ with offset 60 |
| Citation-only | Same 750 hybrid candidates | $I_i(q)$, monotonic in observed core indegree |
| Final E6 | Same 750 hybrid candidates | $R_i(q)+I_i(q)$ |

**Table 3. Primary comparison at 15 recommendations and 750 candidates**

| Panel | Method | Matches@15 | Hits@15 | Recall@15 | Breadth@15 | Pool recall@750 |
|---|---|---:|---:|---:|---:|---:|
| Zhu test | BM25 | 0.845 | 0.895 | 10.9% | 16.1% | 46.0% |
| Zhu test | MiniLM | 1.161 | 1.246 | 12.4% | 20.1% | 54.1% |
| Zhu test | Hybrid RRF | 1.232 | 1.350 | 13.8% | 21.5% | 55.4% |
| Zhu test | Citation-only | 1.297 | 1.500 | 8.1% | 13.7% | 55.4% |
| Zhu test | **Final E6** | 2.065 | 2.438 | 21.8% | 30.6% | 55.4% |
| Zhang full | BM25 | 0.605 | 0.777 | 7.1% | 11.4% | 39.7% |
| Zhang full | MiniLM | 0.880 | 0.998 | 8.4% | 15.4% | 46.1% |
| Zhang full | Hybrid RRF | 0.908 | 1.114 | 9.7% | 15.5% | 48.8% |
| Zhang full | Citation-only | 1.036 | 1.186 | 8.9% | 15.6% | 48.8% |
| Zhang full | **Final E6** | 1.726 | 2.135 | 17.5% | 26.3% | 48.8% |

E6 led both panels on Matches, Hits, Recall and Breadth. Against Hybrid RRF, its gain in Matches was **0.833** on Zhu test (95% interval [0.508, 1.189]) and **0.818** on Zhang full ([0.576, 1.085]). Against Citation-only, the gains were **0.768** ([0.322, 1.232]) and **0.689** ([0.336, 1.053]), respectively. All three systems rank the same candidates, so these differences reflect reranking. On Zhang full, the hybrid pool contained 48.8% of eligible references on average, and E6 recovered 17.5% in the top 15. [Family means](final_comparison/results/summary.csv) · [Full paired results](final_comparison/results/paired.csv)

On Zhu test, Citation-only had more Hits than Hybrid RRF (1.500 versus 1.350) and lower Recall (8.1% versus 13.8%). These measures weight recovery differently because a hit contributes more to Recall in a query with fewer eligible references.

### 3.4 Zhu development ablations and model selection

The development study crossed four candidate depths, two citation weights $w\in\{1,2\}$ and three scores. All settings use the same text channels and citation importance $I_i$.

$$
\begin{aligned}
s_i^{\mathrm{minmax}} &= g_C(u_i)+wI_i,\\
s_i^{\mathrm{max}} &= R_i+wI_i,\\
s_i^{\mathrm{product}} &= R_i(1+wI_i).
\end{aligned}
$$

Six additional settings capped the two additive scores at weight two and depths above 75. They allowed at most three of the 15 selections to come from fused ranks below the first 75. The selection criterion $U=\overline{\operatorname{Matches}@15}+0.25\,\overline{\operatorname{Hits}@15}$ uses family means. The text-only control is excluded from selection. [Development protocol](focused/plan.md) · [Grid results](focused/results/grid.csv)

**Table 4. Zhu development Pool Recall and selection criterion $U$**

| Depth | Pool recall | Min–max 1 | Min–max 2 | Max 1 | Max 2 | Product 1 | Product 2 | Capped min–max 2 | Capped max 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 75 | 23.5% | 1.495 | 1.565 | 1.564 | 1.513 | 1.443 | 1.551 | — | — |
| 200 | 31.1% | 1.666 | 1.651 | 1.728 | 1.678 | 1.414 | 1.578 | 1.707 | 1.728 |
| 750 | 46.6% | 1.674 | 1.487 | 1.718 | 1.488 | 1.359 | 1.564 | 1.657 | 1.657 |
| 1500 | 55.5% | 1.672 | 1.437 | 1.687 | 1.428 | 1.265 | 1.558 | 1.766 | 1.766 |

Increasing depth from 75 to 750 nearly doubled Pool Recall. Under min–max relevance, this change lowered $U$ from 1.565 to 1.487 at weight two and raised it from 1.495 to 1.674 at weight one. At depth 750, maximum scaling changed little at weight two (1.488), while reducing its weight to one raised $U$ to 1.718. The multiplicative rule scored lower than Final E6 at that depth.

The selection rule kept settings within 0.10 of the best $U$, preferred those that retrieved *Attention Is All You Need* in the top 15 for “Attention Transformer”, and retained candidates within 0.05 of the best remaining $U$. It selected the setting that maximized the family mean of the average query–paper cosine across each top-15 list. Ties favored an uncapped rule, then a smaller pool and finally the configuration identifier. Final E6 achieved $U=1.7177$ and mean cosine 0.4998. The best $U$ (1.7662) came from capped maximum scaling with 1,500 candidates and weight two, with mean cosine 0.4837. The motivating paper had fused rank 699 and final rank 11, so the example favored a depth above 200. The paper-specific criterion applied only during development. [Selection code](focused/study.py) · [Archived example](focused/results/live.json)

### 3.5 Limitations

- **Partial labels.** Corpus projection retained 24.7% of placed references in TaxoBench-CS and 28.9% in TaxoBench. Paths without a surviving paper leave the denominator. ID and title matching can miss equivalent records, and title matching can link the wrong paper. These benchmarks measure agreement with surviving survey evidence. They offer no direct measure of reader usefulness or within-list ordering.
- **Corpus and citation bias.** Venue coverage, missing abstracts and incomplete reference records affect both retrieval and observed prominence. Papers and citations may postdate source surveys. On Zhang full, E6 recovered 71 of 384 instances with at least 100 observed citations, up from 43 for the earlier E6. Recovery at 1–99 citations fell from 110 to 90 out of 705, and both recovered zero of 15 uncited instances. [Citation exposure audit](focused/results/exposure.csv)
- **Generalization.** Development used a known example and cosine as a topicality proxy. Zhu development and test share 257 eligible papers. The primary panels were previously examined, and the smaller overlap-reduced view gives less precise estimates. [Zhu projection counts](comparison/results/support.json) · [Appendix A](#appendix-a-supplementary-procedures-and-results)

## Appendix A. Supplementary Procedures and Results

### A.1 Query families and split

For two sets $A,B$, use $J(A,B)=|A\cap B|/\max(1,|A\cup B|)$. Within each release, connect queries when Jaccard similarity is at least 0.50 for query token sets or 0.35 for mapped reference ID sets. For this step alone, remove the generic query terms `in on an a for the with and of to from via using through at survey comprehensive overview review`. The connected components define families.

In TaxoBench-CS, also link arXiv IDs `2408.08632` and `2411.15296`. Assign their family to development, along with families containing a survey whose title matches the case-insensitive pattern `graph neural|graph convolut|\bgnns?\b|position(al)? (encod|embed)`. For each remaining family, hash the string `rec20261213-` followed by its lexicographically smallest survey ID with SHA-256. Interpret the first eight hexadecimal digits as an integer. A remainder of zero modulo three assigns the family to development. The rest enter test. [Family and split code](comparison/prepare.py)

### A.2 Overlap-reduced TaxoBench

Exclude a Zhang family if any of its queries meets either Jaccard threshold against any Zhu query. From the retained evidence remove every reference ID appearing in Zhu. This leaves 26 queries, of which 24 are linked, in 24 linked families. Of 1,322 references originally placed in these surveys, 232 instances survive both reductions. Score the same rankings against this evidence. [Panel construction](refine/panels.py)

**Table A1. Overlap-reduced Zhang comparison**

| Method | Matches@15 | Hits@15 | Recall@15 | Breadth@15 | Pool recall@750 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.375 | 0.417 | 4.7% | 9.4% | 38.5% |
| MiniLM | 0.583 | 0.625 | 6.1% | 12.5% | 44.8% |
| Hybrid RRF | 0.625 | 0.708 | 9.4% | 16.1% | 49.2% |
| Citation-only | 0.250 | 0.292 | 2.7% | 4.1% | 49.2% |
| **Final E6** | 0.833 | 0.875 | 11.6% | 20.5% | 49.2% |

**Table A2. Paired differences on Zhang reduced, Final E6 minus each comparator**

| Comparator | Δ matches [95% interval] | Δ hits [95% interval] | Match wins / ties / losses |
|---|---:|---:|---:|
| BM25 | +0.458 [0.208, 0.708] | +0.458 [0.167, 0.750] | 9 / 15 / 0 |
| MiniLM | +0.250 [-0.042, 0.542] | +0.250 [-0.083, 0.583] | 8 / 13 / 3 |
| Hybrid RRF | +0.208 [0.000, 0.417] | +0.167 [-0.042, 0.375] | 6 / 17 / 1 |
| Citation-only | +0.583 [0.250, 0.958] | +0.583 [0.167, 1.042] | 12 / 10 / 2 |

Hybrid RRF was the closest comparator. E6 gained 0.208 Matches per family, with an interval reaching zero and ties in 17 of 24 families. The corresponding interval against MiniLM spans zero. The panel reduces identifiable overlap and remains a subset of Zhang full. [Family means](final_comparison/results/summary.csv) · [Paired estimates](final_comparison/results/paired.csv)

### A.3 Exploratory ablation results

**Table A3. Selected ablations on the evaluation panels**

Cells report Matches / Hits at 15. The score variants and cap follow Section 3.4.

| Configuration | Zhu test | Zhang full | Zhang reduced |
|---|---:|---:|---:|
| Earlier E6, 75, min–max, weight 2 | 1.989 / 2.319 | 1.636 / 2.044 | 0.958 / 1.042 |
| 750, min–max, weight 2 | 1.966 / 2.277 | 1.665 / 2.112 | 0.792 / 0.917 |
| 750, min–max, weight 1 | 2.014 / 2.370 | 1.642 / 2.052 | 0.833 / 0.875 |
| 750, maximum, weight 2 | 1.935 / 2.263 | 1.626 / 2.045 | 0.708 / 0.792 |
| 750, product, weight 2 | 1.952 / 2.232 | 1.538 / 1.936 | 0.917 / 1.000 |
| 750, min–max, weight 2, capped | 2.119 / 2.525 | 1.762 / 2.217 | 0.792 / 0.875 |
| 200, maximum, weight 1 | 2.042 / 2.463 | 1.798 / 2.208 | 0.917 / 1.000 |
| 1,500, maximum, weight 1 | 2.099 / 2.438 | 1.679 / 2.062 | 0.833 / 0.875 |
| **Final E6, 750, maximum, weight 1** | 2.065 / 2.438 | 1.726 / 2.135 | 0.833 / 0.875 |

Final E6 improved mean Matches over the earlier 75-candidate E6 on Zhu test and Zhang full, while Matches declined from 0.958 to 0.833 on Zhang reduced. At fixed maximum scaling and unit weight, depth 200 gave the most Matches on Zhang full and depth 1,500 gave the most on Zhu test among the three depths shown. [Ablation results](focused/results/summary.csv)
