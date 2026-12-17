# Final E6 · Topic-conditioned representative scientific paper recommendation

**Return 15 core papers from a pool of 750.** Rank them by the sum of normalized retrieval relevance and log citation importance, both on a 0–1 scale. For browsing, group the returned papers after ranking. The change addresses a concrete failure of the earlier 75-candidate method. On “Attention Transformer”, *Attention Is All You Need* entered the pool at rank 699 and finished 11th. The model still surfaces some tangential highly cited papers.

[Results and limitations](study.md) · [Colab notebook](Run_in_Colab.ipynb) · [Implementation](final.py) · [Locked configuration](results/lock.json) · [Earlier E6](../refine/README.md)

## Run a query

Open **MyDrive/IntroDS_3_E6_final/Run_in_Colab.ipynb** in Colab and select a CPU runtime. Run setup once. Enter a topic, choose the result count and run the query cell. Its table always shows the global ranking. The optional group view uses actual example titles as headings. The next cell reproduces saved scores for survey z70. The last cell verifies results and optionally runs the entire focused study.

For local use, extract **e6_final.zip**. From **MyDrive/IntroDS_3_E6_refinement** copy the service folder into the extraction root and copy model to a folder named mini, retaining its revision subdirectory. Run from the extraction root in the earlier Python environment. A fresh environment needs Python 3.11+, NumPy, regex, pandas, scikit-learn, torch, transformers 4.57.6, huggingface-hub 0.36.2 and tokenizers 0.22.2. The notebook uses Colab's preinstalled scientific stack.

~~~powershell
python -m focused.final service --topic "Attention Transformer" -k 15 --group
python -m focused.verify
~~~

Omit --group for the ranked list alone. To test a custom pointwise score, request all 750 rows and resort by the chosen score, breaking ties by paperId. This preserves the retrieval pool. Experiments and calibration here use 15 outputs. Larger k values expose additional candidates for inspection.

## Mathematical specification

### Offline

Let \(D\) be the 130,855 original core records in increasing, case-sensitive ID order. Use the checked lexical postings, vector matrix and incoming counts from the [prior index](../refine/reports/04_final.md). The source is MyDrive/s2_data. For a core paper \(i\) with title \(t_i\) and abstract \(a_i\), encode \(t_i\), a space and \(a_i\) (empty if missing) with all-MiniLM-L6-v2 at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, including at most 256 tokens. Sum the masked last hidden states and divide by the L2 norm. Store the 384-dimensional unit vector \(x_i\). Core incoming degree is

\[
c_i=\sum_{j\in D,\ j\ne i}\mathbf 1[i\in R_j],
\]

where \(R_j\) is the set of observed reference IDs in paper \(j\). This measures observed citation exposure in this snapshot. Only core papers may be returned. The saved index includes its original configuration metadata. The loader verifies the original checksums before the new ranker uses the static arrays.

### Online

Normalize lexical text by Unicode NFKC and case folding and extract runs of letters and numbers. Use distinct topic terms \(T(q)\). Write \(f_{it}\) for title-plus-abstract term count, \(n_t\) for document frequency, \(L_i\) for document length and \(\bar L\) for mean length. Compute

\[
B_i=\sum_{t\in T(q)} \log\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)
\frac{2.2f_{it}}{f_{it}+1.2(0.25+0.75 L_i/\bar L)},\qquad
D_i=x_q^\top x_i .
\]

Use the same encoder for the topic. Rank descending by dense cosine over all documents and by BM25 among positive matches. Ranks start at one. Give a zero contribution to a missing lexical match. Fuse equal reciprocal ranks and retain the top 750

\[
u_i = \frac1{60+r_D(i)}+
\begin{cases}
1/(60+r_B(i)), & B_i>0\\
0,& B_i=0
\end{cases}
\qquad C=\operatorname{Top}_{750}(u).
\]

Write \(l_i=\log(1+c_i)\) and define \(g_C(z_i)=(z_i-\min_C z)/(\max_C z-\min_C z)\). A constant positive feature maps to one and a constant zero maps to zero. The final ranking is

\[
R_i=\frac{u_i}{\max_{j\in C}u_j},\qquad I_i=g_C(l_i),\qquad
s_i=R_i+I_i,\qquad
S^*=\arg\max_{S\subseteq C,\ |S|=k}\sum_{i\in S}s_i.
\]

All score ties use ascending original ID. Sorting by decreasing \(s_i\) solves the modular objective exactly, since replacing any selected paper with a higher-scoring alternative increases the sum. Relevance retains its ratio to the best retrieval score even when the pool expands. The importance range can still change with pool size. A final score is relative to the query. Its two contributions have equal maximum magnitude and can have different empirical variances.

### Browsing groups

As an optional display operation, fit K-means on the **returned** MiniLM vectors with up to three distinct centroids, sorted by paper ID, seed 42 and ten initializations. For cluster \(G\), use the title of the member maximizing \(x_i^\top |G|^{-1}\sum_{j\in G} x_j\) as an example. Break representative ties by earlier global rank. Number groups by their first ranked member. Preserve ranking within groups. These are hard assignments for browsing. A paper can cover more than one real direction even though it appears once. The grouping conveys no estimate of the true number of directions.

### Costs

For \(P_q\) query postings, encoder cost \(F(q)\), dimension \(d\), pool \(B\) and \(N\) records, ranking takes \(O(F(q)+P_q+Nd+N\log N+B\log B)\) plus k metadata lookups. Working space is \(O(N+B)\) beyond model and index. The code sorts all dense and fused ranks. Optional grouping adds roughly \(O(10Jk\,3d)\) for \(J\) iterations plus sorting, vector access and duplicate checks. The earlier index occupies 347.2 MiB plus model files. This phase reused it directly. All new computation ran on CPU.

## Reproduction and files

* The new Drive directory holds the notebook, ZIP, checksum, experiment results and a 1,500-deep cache. It relies on the previous two Drive runs for saved input data. The ZIP includes the prior release files byte for byte and all new code, reports, configurations, benchmark predictions and practical examples. The model and corpus index stay on Drive.
* [Study plan](plan.md) records the design case, tolerances and branch decision. [Study code](study.py) writes the lock before processing the reused evaluation panels. The fingerprint covers the plan and four study modules in their original byte representation. Use the extracted files to avoid line-ending conversion.
* [Verification](verify.py) recomputes family means, selection and paired intervals, checks ordered baseline IDs and validates the four live results. Offline checks use saved metrics. [Benchmark code](benchmark.py) reruns the deployed ranker against cached vectors, checks its lists and measures elapsed times. The notebook's replication switch builds a fresh directory. Exact reruns require the earlier query caches and reference projections.
* The earlier 75-candidate system is still available as **python -m refine.final service --topic "Attention Transformer" -k 15**. [Historical E6 controls](../refine/reports/05_evaluation.md) and [OldMethod](../OldMethod/README.md) retain their original definitions.
