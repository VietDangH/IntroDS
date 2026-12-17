# 4 · Final method for topic-conditioned representative paper recommendation

The selected method is **E6 with MiniLM–BM25 retrieval and log-citation reranking**. Given a topic \(q\), return up to \(k=15\) different core papers. The topic determines a short list and each paper's relevance within it. Incoming references supply a static importance signal. The method aims to recover representative papers across several directions through the ranking itself. It produces a ranked list with evidence, without estimating a taxonomy or guaranteeing coverage of any direction.

## Offline preparation

Let \(D\) be the set of \(N=130{,}855\) core records in the pinned papers table. Order by the original, case-sensitive paper ID. Use only the corresponding references table. For each record \(i\) form title, a single space, and abstract (empty if missing). Store normalized token lengths \(L_i\), mean length \(\bar L\), inverted term counts \(f_{ti}\) and document frequencies \(n_t\). Tokenize title and abstract separately for lexical indexing with Unicode NFKC, case folding and maximal letter/number runs.

Use [all-MiniLM-L6-v2 at revision 1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). Apply the model tokenizer to the original text, truncate at 256 tokens including special tokens and use the last hidden layer. Let \(h_{ij}\) denote a 384-dimensional token state and \(m_{ij}\) its attention mask. Compute

\[
z_i=\sum_j m_{ij} h_{ij},\qquad x_i=z_i/\lVert z_i\rVert_2.
\]

Dividing by the token count before normalization gives the same direction. Cache unit vectors as float32, with explicit ID alignment. The experiments used T4 half-precision model inference and float32 pooling. Use the identical mapping for \(q\).

For bibliography \(R_j\), define observed core indegree
\[
c_i=\sum_{j\in D,\ j\ne i} \mathbf 1\{i\in R_j\}.
\]
Count each source at most once. The original preprocessing rejects repeated targets and self-links. Outside targets add nothing to this statistic. A zero records no observed incoming core link. It gives no evidence about global citation counts. Neither publication dates nor a complete graph are required for ranking.

## Online retrieval

Use unique topic terms \(T(q)\). With \(k_1=1.2\) and \(b=0.75\), compute

\[
B_i=\sum_{t\in T(q)}
\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)
\frac{2.2 f_{ti}}{f_{ti}+1.2(0.25+0.75 L_i/\bar L)},\qquad
D_i=x_i^\top x_q .
\]

Rank all core papers by decreasing \(D_i\) and positive lexical matches by decreasing \(B_i\). Use one-based ranks, settle ties in ascending ID order and give absent lexical matches a zero term. Apply equal [reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114)

\[
u_i=\frac{1}{60+r_D(i)}+\frac{\mathbf 1\{B_i>0\}}{60+r_B(i)}.
\]

For \(B_i=0\) omit the second term entirely. Let \(C\) be the top 75 papers by \(u_i\). Keep all dense candidates eligible even when no lexical terms match. Reject empty or punctuation-only queries. There is no confidence threshold. Full lists may include off-topic papers, especially for ambiguous topics.

## Reranking and exact selection

For a feature \(a\) on \(C\), write \(m=\min_C a_i\) and \(M=\max_C a_i\). Set \(g_C(a_i)=(a_i-m)/(M-m)\) when \(M>m\). For a constant feature return one if its value is positive and zero otherwise. Include zeros when scaling counts. The locked objective is

\[
s_i=g_C(u_i)+2g_C\big(\log(1+c_i)\big),\qquad
S^*=\arg\max_{S\subseteq C,\ |S|=\min(k,|C|)}\sum_{i\in S}s_i.
\]

The score range is [0,3]. It is relative to the pool and has no probabilistic interpretation. A unit difference in normalized importance receives twice the weight of a unit difference in relevance. This is a material preference for well-cited papers. The objective is modular. Exchanging any selected paper for a higher-scoring omitted one increases the objective. Therefore descending score with ID tie-breaking gives an exact optimum at every prefix. The guarantee applies only to this objective. Survey labels never enter the score.

~~~text
prepare once
    verify the lexical index, MiniLM revision, source digest and each vector block
    align vectors and count incoming references in sorted core ID order
    store title, year, lexical postings, lengths, vector matrix and indegrees
recommend(topic, k)
    encode topic and evaluate BM25 and cosine
    fuse stable ranks and take 75
    scale fused scores and log indegrees independently within those 75
    sort by decreasing relevance + 2 × importance, then ascending ID
    return first k with IDs, bibliographic fields, candidate ranks and both features
~~~

The [inference module](../final.py) has no assessment or legacy-selector dependency. The [research driver](../study.py) keeps alternative algorithms for replication. [Locked settings](../results/lock.json) determine the released implementation. Scores and ranked evidence for a live CPU query are in [example.json](../results/example.json). Only \(k=5,15,30\) were assessed. The API accepts integer budgets from 1 to 75. Cached query vectors should be used for exact experimental replay.
