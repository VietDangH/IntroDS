# Measuring representative paper recommendations

**Primary endpoint.** At a budget of 15 distinct core papers, how many different directions in a published survey can each be represented by a different recommended paper? Count the largest such matching per survey. Average over evaluable surveys within each family, then average those family means with equal weights. The key secondary endpoint is the number of distinct survey papers recovered at the same budget, aggregated in the same way. Both endpoints score sets, so a system can compete without emitting headings, paper assignments or a reading order.

## From a public survey to a topic and evidence

[Zhu et al.](https://aclanthology.org/2025.emnlp-main.788/) collected survey diagrams and paper assignments for a taxonomy generation task. Here the titles supply topics, while the diagrams supply **partial, external evidence** about representative papers and directions. Discovery from a larger corpus is an adaptation of the published task. The [official release](https://github.com/zhukun1020/TaxoBench-CS) is for [academic research](https://aclanthology.org/2025.emnlp-main.788.pdf#page=10). Reproduce the projection from the [source archive](https://raw.githubusercontent.com/zhukun1020/TaxoBench-CS/main/data/ground_new.zip) and the two current core tables in `MyDrive/s2_data`. [Input hashes](../encode.py) pin all three files.

[Preparation](../prepare.py) uses the following rules.

1. Strip a fixed list of generic survey prefixes or suffixes from each title, retaining the original if stripping empties the query. No reference count, path name, citation list or external paper text enters the topic.
2. Traverse `taxo_tree`. At an ID found in `papers_index`, check the indexed `paperId` and record its full parent path. Deduplicate identical paper–path pairs. Keep all distinct direct placements, without adding ancestor memberships. Ignore unplaced inventory records. Path IDs are local to one survey.
3. Exclude core works matching any source survey by version-stripped arXiv ID or exact normalized title token sequence. Apply the exclusion before building corpus statistics and citation rows, and omit those IDs when assembling the search matrix. This check can miss renamed versions without linked identifiers.
4. Intersect direct placements with permitted core IDs by exact paper ID. Use only surviving nonempty paths in path denominators. Distinct paths can project to the same member set. Keep both path identities. Surveys with no surviving papers cannot distinguish methods and are excluded from the primary and secondary means. An empty recommendation on an evaluable survey earns zero on both endpoints.

## Development and held-out families

Connect surveys when query token sets after removing generic words have Jaccard similarity at least 0.50, or eligible reference ID sets have Jaccard similarity at least 0.35. Link `2408.08632` and `2411.15296` explicitly. A family is a connected component, identified by its lexicographically smallest survey ID. Eligible reference identities enter this grouping only to reduce overlap across splits. They remain unavailable to recommendation.

The two linked surveys appeared in the earlier corpus analysis. Related graph neural network and positional embedding topics appeared in implementation checks. Force their families into development using the title patterns in `divide`. For each remaining family, hash `rec20261213-` followed by its identifier with SHA-256. Interpret the first eight hexadecimal digits as an integer. A remainder of zero modulo three assigns development, otherwise test. The split manifest and the two evidence files are saved separately. This procedure reduces leakage across similar surveys. Residual paper sharing, paraphrases, overlapping scientific themes and pretrained model exposure remain possible.

## Set metrics

For one survey let $G$ be the eligible reference IDs and $D$ the surviving direct paths. Let $S$ be the selection, $\lvert S\rvert\le k$, $H=S\cap G$, and $c_d$ the number of distinct papers in $H$ assigned to path $d$. Let $M$ be the maximum cardinality of a bipartite matching between $H$ and $D$ using recorded placements, with capacity one on each side. [The scorer](../metrics.py) uses augmenting paths so that an earlier assignment can be changed to accommodate another paper.

| Fields | Meaning |
|---|---|
| `matched`, `utility`, `spread` | $M$, $M/k$, $M/\lvert D\rvert$ |
| `hits`, `hit_rate`, `recall` | $\lvert H\rvert$, $\lvert H\rvert/k$, $\lvert H\rvert/\lvert G\rvert$ |
| `paths`, `breadth` | Number of paths with $c_d\ge 1$ and the fraction of $D$ they represent |
| `support` | Fraction of $D$ with $c_d\ge 2$ |
| `unjudged`, `fill` | $\lvert S\rvert-\lvert H\rvert$ and $\lvert S\rvert/k$ |

A paper listed under three paths touches all three but contributes at most one match. Several hits in one path demonstrate depth while yielding at most one match for that path. Budget denominators stay fixed when a method returns fewer papers. Reference-dependent fractions are undefined for empty evidence.

Matching treats each path equally and does not identify the most influential work within a direction. Its ceiling varies with eligible evidence, overlap and path granularity. Survey authors make selective choices, and unlisted recommendations may be useful. These measures quantify recovery of documented examples and coverage in a static snapshot. They cannot establish exhaustive relevance, reader preference or a historically available reading list.
