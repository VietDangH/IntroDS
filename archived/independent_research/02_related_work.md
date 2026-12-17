# 02 · What scientific search and mapping systems already do

**A topic can already lead to an organized collection of papers.** The sharper question is whether a map helps a reader find, distinguish and verify research directions that would be missed in a ranked list. A system may retrieve excellent papers yet hide a small direction, recover a survey's headings yet misassign papers, or display intelligible themes over a biased sample. These are three different errors.

This is a targeted evidence review as of 12 December 2026. It began with searches for scientific literature exploration, topic-to-map systems, research taxonomies and reading-list generation. Searches then followed specific problems raised by those papers, including query-driven topic models, field delineation, citation clusters for retrieval, overlap, faceted similarity, classification of citation intent and evolving taxonomies. The sources include ACL Anthology, COLM proceedings, ACM, Wiley, Springer, arXiv, authors' manuscripts, repositories and Zenodo. Published versions take priority when identifiable. This is a purposive selection, with no claim of exhaustive screening or a cross-paper leaderboard.

The first six entries below have dedicated method and evaluation analyses in [03](03_closest_related_work_analysis.md). [04](04_dataset_and_benchmark_review.md) compares datasets separately. For the complementary studies profiled here, numbers and findings belong to the linked authors. Each **Local use** paragraph is an interpretation for the [inspected collection](../01_dataset_inspection.md). No method was run. “Unverified” means a runnable author implementation could not be established from the sources checked.

## Comparing the tasks

| Work | Starting information → output | What organizes or selects papers | What the evidence establishes | Local use or obstacle |
|---|---|---|---|---|
| [Knowledge Navigator, 2024](https://aclanthology.org/2024.findings-emnlp.516/) | Broad query → navigable topics, subtopics and papers | Retrieval, clustering, LLM descriptions, follow-up search | Tests an interactive exploration workflow | Closest interactive comparator. Separate first response from feedback rounds |
| [Eliot, 2026 preprint](https://arxiv.org/abs/2605.27610) | Query and filters → themes, keywords and year distributions | Live arXiv search, text representations and clustering | Intrinsic diagnostics plus scenario responses and expert feedback | Close text-only design. Corpus and search backend change here |
| [TaxoAdapt, 2025](https://aclanthology.org/2025.acl-long.1442/) | Evolving paper collection → multidimensional taxonomy | LLM prior and corpus-driven expansion | Taxonomy properties including model-judged coherence | Useful on a supplied pool. Discovering that pool is a separate challenge |
| [Zhu et al., 2025](https://aclanthology.org/2025.emnlp-main.788/) | Paper set → context-aware hierarchy | Summaries for different scientific aspects, clustering | Agreement with curated taxonomies | Check annotation multiplicity and text requirements before transfer |
| [From Papers to Panoramas, 2026](https://proceedings.colm.cc/paper_files/paper/2026/file/9d87a0c38431d0ec8d8b8ece95198c04-Paper-Conference.pdf) | Large collection → navigable hierarchies | Embeddings and LLM abstraction | Includes agent navigation to target papers | Global organization alternative. Target finding is a narrower endpoint than direction coverage |
| [HiGTL, revised preprint](https://arxiv.org/html/2410.03761v2) | Citation graph, text and guidance → taxonomy tree | Recursive graph and semantic grouping with concept abstraction | Graph-conditioned organization and downstream uses | Graph-aware precedent. Restrict leaves to core, audit missing links |
| [ISLE, 2025 preprint](https://arxiv.org/abs/2512.12760) | Search → ranked papers, topics and typed graph | Rank fusion then topic models | End-to-end case demonstration | Strong integration precedent. Missing authors, institutions and full text |
| [GIST, 2026](https://doi.org/10.1145/3837127) | Topic and publication stream → updated concept hierarchy | Evidence retrieval, partial hierarchies and learned containment | Reproducing a final survey hierarchy across updates | Requires related-work passages. Useful benchmark design |
| [Fang et al., 2021](https://aclanthology.org/2021.findings-acl.154/) | Phrase and corpus → parent topic, subtopics and document weights | Expansion and constrained Bayesian inference | Category retrieval, coherence and diversity in nonscholarly corpora | Model-based alternative to clustering a shortlist |
| [TopicGPT, 2024](https://aclanthology.org/2024.naacl-long.164/) | Corpus and examples → described topics and assignments | Prompted proposal, refinement and attribution | Category alignment and stability | Compare grounded naming separately from LLM assignment |
| [Bascur et al., 2023](https://doi.org/10.1007/s11192-023-04681-x) | Citation hierarchy and known labels → selected cluster | Simulated selection with relevance already known | Optimistic search behavior under different preferences | Diagnostic only in original form |
| [Waltman et al., 2020](https://doi.org/10.1162/qss_a_00035) | Papers and pairwise relations → alternative partitions | Citation, extended citation, coupling, co-citation or text | Agreement with a third signal at comparable granularity | Explicit precedent for auxiliary nodes |
| [Klavans & Boyack, 2017](https://doi.org/10.1002/asi.23734) | Scopus records → topic taxonomies | Clustering under different citation definitions and horizons | Reference concentration | Metric and evidence coverage jointly affect apparent winner |
| [Bascur et al., 2025](https://doi.org/10.1007/s11192-024-05218-6) | PubMed maps plus subject labels → topic-by-topic diagnostics | Coverage-constrained cluster selection | Text and citation quality vary by topic and scale | Needs local labels to repeat |
| [Xie & Waltman, 2025](https://doi.org/10.1007/s11192-025-05324-z) | One field → linked textual and citation maps | Local topic mixtures vs global citation clusters | Many-to-many relations between maps | Test the two information sources separately from scope |
| [Havemann et al., 2017](https://arxiv.org/abs/1702.02808) | Seed subgraphs → overlapping link communities | Evolutionary and local search | Structural overlap in astronomy networks | Overlap precedent, computationally demanding |
| [LitSearch, 2024](https://aclanthology.org/2024.emnlp-main.840/) | Natural-language question → target papers | Lexical and dense search, optional reference expansion and reranking | Recall of known targets | Good discovery control on matched IDs |
| [SciRepEval, 2023](https://aclanthology.org/2023.emnlp-main.338/) · [SciNCL, 2022](https://aclanthology.org/2022.emnlp-main.802/) | Text → task-aware or neighbor-informed representations | Citation-supervised training with different sampling schemes | Multiple retrieval and representation tasks | Frozen search and proximity controls. Pretraining already uses graph evidence |
| [ASPIRE, 2022](https://aclanthology.org/2022.naacl-main.331/) · [GRAFT, 2026 preprint](https://arxiv.org/abs/2608.22381) | Paper or paper facet → related papers | Sentence matching or graph-distilled identifiers | Facet relevance or graph fidelity, respectively | Require a query paper or an explicit adaptation |
| [TaxoIndex, 2024](https://aclanthology.org/2024.emnlp-main.407/) | Query plus pre-existing concept inventory → ranked papers | Learned semantic index | Ranking under external taxonomy guidance | Direction-first search precedent. No local equivalent taxonomy |
| [Dynamic Topic Models, 2006](https://www.cs.columbia.edu/~blei/papers/BleiLafferty2006a.pdf) | Dated text → evolving topic distributions | Temporal smoothing and mixture inference | Predictive fit and interpretable examples | Descriptive time analysis, subject to venue censoring |
| [James et al., 2024](https://aclanthology.org/2024.acl-long.11/) | Time-indexed topic words → temporal diagnostics | Word co-occurrence and repeat appearances | Association with human judgments | Needs aligned topic histories |
| [ACL-rlg, 2025](https://aclanthology.org/2025.coling-main.327/) | Novice query → reading set | Search or prompted generation | Inclusion in a tutorial list | External references lower corpus coverage |
| [Cohan et al., 2019](https://aclanthology.org/N19-1361/) · [Gordon et al., 2017](https://aclanthology.org/W17-5029/) | Citation sentence → intent, or learner need → sequence | Context classification or pedagogical organization | Labeled intent or edits by readers | Requires information beyond a citation edge and year |

## Topic, corpus and direction discovery

### An integrated prototype with limited validation

Sina Jani, Arman Heidari, Amirmohammad Anvari and Zahra Rahimi. [Intelligent Scientific Literature Explorer using Machine Learning (ISLE)](https://arxiv.org/pdf/2512.12760), arXiv preprint, 2025, §§3–5.

ISLE connects search, topic discovery and visualization over a reported 1.73 million arXiv/OpenAlex records with text and bibliographic enrichment. It fuses BM25 and MiniLM cosine ranks by summing inverse offset ranks. On retrieved papers it either fits nonnegative factors to a document–term matrix by reconstruction loss, selecting topic count by word coherence, or uses Qwen3 embeddings, UMAP, HDBSCAN and class TF-IDF. A typed graph links papers, people, affiliations, countries, topics and citations. The retrieval component uses pretrained models without relevance-label training.

For the machine translation case with a 5,000-paper cap, the authors report 14 topics and 20,792 graph nodes. The node count includes other entity types. Their discussion favors the neural topics but §4.2 acknowledges missing large-scale relevance judgments. The paper does not establish a comparative gain in topic recall or assignment quality.

**Local use.** A text-only fusion-and-grouping adaptation is feasible. Full replication needs the source snapshot, index configuration, models, full text, author links and affiliation data. An official implementation was unverified. Rebuilding this combination would principally be engineering.

### Jointly retrieving evidence and maintaining a taxonomy

Daomin Ji, Hui Luo, Zhifeng Bao, Junhao Gan and Zi Huang. [Taxonomy Maintenance in the Wild over Evolving Scholarly Data: Reliability, Efficiency, and Cost-Effectiveness](https://doi.org/10.1145/3837127), Proceedings of the ACM on Management of Data 4(4), SIGMOD, 2026. [Full paper](https://arxiv.org/pdf/2607.09149), §§3–7 and Tables 1–2.

GIST updates a rooted directed acyclic graph of concepts as new papers arrive. The research topic anchors the root. Selecting useful evidence is part of the method because the amount of text sent to an LLM is limited.

1. Retrieve candidate papers and extract partial hierarchies from their related-work sections. The authors use these to supervise concept organization. Individual passages still reflect local author choices.
2. Map frozen concept embeddings to geometric boxes. A parent should contain the child. Training penalizes uncovered child volume, inaccurate reconstruction of the input embedding through a reverse mapping and near-zero box volume.
3. Select a consistent set of relations using reliability and coverage. Retain a weighted subset of older training evidence balancing loss preservation against novelty in new arrivals.
4. Use gaps in the learned representation to hypothesize search concepts. Acquire evidence under a token budget. Keyword and existing-concept retrieval serve as controls.

The study uses over 270,000 CS arXiv HTML documents. For each of 12 topics the authors manually verified a taxonomy from one survey, removed the benchmark surveys and simulated seven intervals. All intervals were scored against the final hierarchy. Node soft F1 uses semantic bipartite alignment. Edge soft F1 rewards parent–child matches by endpoint similarity. Table 2 reports final scores of 73.5 and 65.4 for incremental GIST with hypothesized retrieval, against 66.2 and 57.8 for TaxoAdapt rebuilt with concept retrieval, on the authors' scale. Rebuilding GIST with hypothesized retrieval scored 76.0 and 67.6. This is evidence about the authors' quality and update-cost trade-off. Early scores conflate missing future concepts with errors about contemporary knowledge.

**Local use.** A useful precedent for evaluating direction-driven expansion against a fixed information budget. The concept hierarchy scores leave paper membership and reader usefulness unresolved. Reproduction needs full related-work passages, dated streams, the extracted references, a box model, GPU and prompts. The authors used GPT-5-mini. Their [linked repository](https://github.com/DataAutonomyLab/gist) exposed only a README on the main branch when checked. A title-and-abstract variant changes the main supervision source.

### Discovering subtopics from the query itself

Zheng Fang, Yulan He and Rob Procter. [A Query-Driven Topic Model](https://aclanthology.org/2021.findings-acl.154.pdf), Findings of ACL-IJCNLP, 2021, §§3–4, Tables 1 and 3. [Official code](https://github.com/Fitz-like-coding/QDTM).

The goal is to expose different contexts of a user concept even when the concept is rare. An initial text search provides expansion candidates. The alternatives score them by frequency, a relevance model or their contribution to divergence between retrieved and background word distributions. The method fixes selected words to a concept topic in hierarchical Dirichlet process inference, then samples subordinate topics. Embedding-based word reinforcement and filtering adjust the vocabulary. Inference yields topic-word and document-topic weights, with the subtopic count inferred.

The authors derive queries from meaningful category names in 20 Newsgroups, TagMyNews and SearchSnippets, collections of roughly 18,000 posts, 32,000 news items and 12,000 snippets. They average five runs, examine category classification and coherence, and set the retrieval cutoff equal to the known category size. On TagMyNews, divergence expansion scored 0.755 precision at that cutoff versus 0.687 for LDA. For subtopics, cohesion was 0.79 versus 0.53 for the hierarchical baseline, but diversity fell from 0.93 to 0.68. Neither proxy establishes a good scientific division.

**Local use.** Adapt on pooled core text to challenge fixed partitions. Reproduction requires expansion search, vocabulary, embeddings, collapsed sampling settings and category definitions. Per-query fitting, mixed senses of fixed words and unavailable true category sizes limit direct transfer.

### Generating names, descriptions and assignment evidence

Chau Minh Pham, Alexander Hoyle, Simeng Sun, Philip Resnik and Mohit Iyyer. [TopicGPT: A Prompt-based Topic Modeling Framework](https://aclanthology.org/2024.naacl-long.164.pdf), NAACL, 2024, §§3–5 and Table 1. [Official code](https://github.com/chtmp223/topicGPT).

TopicGPT prompts a model on sampled documents with example topics and an evolving inventory. Optional refinement proposes similar pairs for merging and removes infrequent topics. A second pass assigns labels, descriptions and supporting excerpts. Generation and assignment use existing LLMs without fitting a corpus-specific model. The method can allow multiple topics, but the main experiments require one label to match the datasets.

On Wikipedia and US bill summaries the tests include purity combined with inverse purity, adjusted Rand index and normalized mutual information. On 8,024 held-out Wikipedia documents at 22 refined topics, harmonic purity was 0.74 versus 0.64 for LDA. On bills, changing presentation order changed the generated inventory from 79 to 118 topics. Category alignment and stability are distinct.

**Local use.** Compare naming a fixed grouping with allowing the model to change assignments. Check quoted text literally and count how often a proposed phrase occurs in competing groups. Semantic adequacy remains unverified. Exact reproduction needs prompts, samples and order, GPT-4 and GPT-3.5-turbo versions and decoding settings. Frequency pruning may erase emerging directions.

## Science mapping as a way to discover papers

### Searching the map with known relevance

Juan Pablo Bascur, Suzan Verberne, Nees Jan van Eck and Ludo Waltman. [Academic information retrieval using citation clusters: in-depth evaluation based on systematic reviews](https://link.springer.com/content/pdf/10.1007/s11192-023-04681-x.pdf), Scientometrics, 2023, methods, Fig. 1 and discussion. [Code](https://github.com/jpbascur/citation_clusters_evaluation) and [partial data](https://zenodo.org/records/6702252).

This is a particularly useful test of the claim that a global map could substitute for topic search. The authors built top-down Leiden hierarchies on three 11-year MEDLINE citation snapshots using Dimensions, roughly 6.55 to 7.19 million documents each. At each split they merged small groups to limit branching. A simulated user greedily descends to a better child according to Fβ calculated with true relevance, stopping when no child improves the score. Training is unnecessary, but both the selective expansion of branches and evaluation use labels.

From 177 Cochrane reviews they retained 25. Their screening task counts included studies and full-text exclusions as relevant. The reference sets were restricted to available records found by reconstructed Boolean queries. They examined precision, recall, Fβ, overlap and search depth. Performance varied substantially even with informed navigation. The authors identify the most favorable balance around β of 2, 4 or 8.

**Local use.** An oracle diagnostic can ask whether relevant papers concentrate in a few branches. It cannot forecast unaided users' performance. A deployable baseline must navigate with query information alone. Rebuilding the original graph requires restricted source data. Locally, retain unmatched evidence separately and obtain independent query judgments before using any such diagnostic.

### Why results about the best citation relation disagree

**Reference concentration.** Richard Klavans and Kevin W. Boyack. [Which Type of Citation Analysis Generates the Most Accurate Taxonomy of Scientific and Technical Knowledge?](https://doi.org/10.1002/asi.23734), JASIST, 2017. [Manuscript](https://arxiv.org/pdf/1511.05078), Table 2 and Fig. 2.

The authors compare global document groupings, using CWTS clustering with resolution and minimum-size settings to produce taxonomies. Direct citation uses Scopus source years 1996–2012. Bibliographic coupling starts from 2010 papers linked by shared references and assigns qualifying cited items to dominant clusters. Co-citation uses 2011–2013 citing papers. No learned relevance function is involved. They evaluate 37,207 articles with at least 100 references using mean Herfindahl concentration, the sum of squared fractions of each bibliography assigned to each cluster, averaged over articles. Missing references relative to the broadest direct-citation map are accounted for in the calculation. Direct citation concentrated references best at similar taxonomic scale.

**Local use.** This compares operational maps with different evidence windows and coverage. Long bibliographies can deliberately span directions. Use direct citation as a structural baseline under equal windows and candidate eligibility. Full reproduction requires Scopus data, pruning, historical assignments and clustering settings. An exact author pipeline was unverified.

**Agreement with an independent signal.** Ludo Waltman, Kevin W. Boyack, Giovanni Colavizza and Nees Jan van Eck. [A principled methodology for comparing relatedness measures for clustering publications](https://doi.org/10.1162/qss_a_00035), Quantitative Science Studies, 2020. [Manuscript](https://arxiv.org/pdf/1901.06815), §§2–4 and [Appendix C](https://arxiv.org/pdf/1901.06815#page=35).

Across 2007–2016 Web of Science papers in cell biology, condensed matter physics and economics, the authors vary the pairwise evidence and optimize within-cluster relatedness with a scale penalty using an iterative Louvain variant. They compare agreement with a third relation at matched sums of squared cluster sizes. This matches the number of within-group ordered pairs, which raw cluster count cannot do. Against text-based BM25 evidence, coupling outperformed direct citation and co-citation. Extended direct citation performed similarly to or slightly better than coupling. The criterion rewards alignment with text, with no human direction labels.

A particularly relevant precedent is easy to miss. Let F be focal papers and A additional papers directly connected to at least two focal papers. Normalize each focal paper's undirected citation adjacency over both sets to obtain r. Ignoring a constant from self-pairs, their extended objective is

$$
\sum_{i\in F}\sum_{j\in F\cup A}
\mathbf{1}[c_i=c_j]\left(r_{ij}-\gamma\mathbf{1}[j\in F]\right).
$$

Only focal rows contribute, the size penalty applies only to focal pairs and the auxiliary assignments are discarded. A standard same-weight partition of the enlarged graph is a different method.

**Local use.** This is clear prior art for letting ineligible documents inform organization. Here only links originating in the core are available. One-sided attachment to outside identities is an adaptation. Retain blank-list papers as eligible even when no structural assignment is supported. Original replication needs the citation database, text extraction rules and modified optimizer. A complete original code release was unverified.

### Different topics favor different signals

Juan Pablo Bascur, Suzan Verberne, Nees Jan van Eck and Ludo Waltman. [Which topics are best represented by science maps? An analysis of clustering effectiveness for citation and text similarity networks](https://link.springer.com/content/pdf/10.1007/s11192-024-05218-6.pdf), Scientometrics, 2025, methods and Figs. 1–3. [Notebook and mappings](https://zenodo.org/records/11181030).

The authors use six existing Leiden maps of 2,941,119 PubMed records from 2013–2017, combining three resolutions with extended direct citation or BM25 over title/abstract noun phrases. MeSH annotations supply the external topics. For each term they select clusters in descending number of matching papers until the required share is covered. They measure purity of the selected union and inverse number of clusters needed. No supervised fitting is involved. Across 45 combinations of size bin, resolution and coverage, every subject branch showed variation in the relative performance of the two networks. Disease and organism categories tended to favor citations. Results for apparent text-favoring categories were less stable.

**Local use.** Adapt the logic with published survey assignments and report by topic. No graded local topics have been verified. The oracle knows the topic labels and rare topics below the paper's size filters lack direct evidence here. The provided mappings enable analysis without constructing the original maps. Full rebuilding requires matching publication links, texts and terms.

### Do textual topics and citation communities name the same things?

Qianqian Xie and Ludo Waltman. [A comparison of citation-based clustering and topic modeling for science mapping](https://link.springer.com/content/pdf/10.1007/s11192-025-05324-z.pdf), Scientometrics, 2025, Table 1 and methods. [Preprocessing and LDA scripts](https://github.com/Qianqian727/Preprocessing-procedure-and-LDA-traning) and [data deposit](https://doi.org/10.5281/zenodo.8334551).

The authors study 433,642 cardiovascular publications from Web of Science, 2010–2020. They fit latent Dirichlet allocation to local title and abstract terms, choosing 40 topics after expert inspection. Each paper carries topic probabilities. They separately select 142 relevant clusters from a global direct-citation classification, with one cluster per classified paper. They compare topic mass conditional on cluster and the reverse conditional distribution, then inspect labels and example publications with domain input. Overlap exceeding one-third in either direction was rare. Highly similar textual topics were another concern.

**Local use.** One-to-many matches could reflect complementary views, duplicate groups or different scales. This design changes representation, scope, assignment type and granularity together. Cross local/global scope with text/links on common papers before attributing a difference to citations. Full replication needs the global classification, field extract and expert decisions beyond the released scripts.

### Overlap without forcing a partition

Frank Havemann, Jochen Gläser and Michael Heinz. [Memetic search for overlapping topics based on a local evaluation of link communities](https://arxiv.org/pdf/1702.02808), Scientometrics, 2017, Algorithms 1–2, §§5–7. [Journal version](https://doi.org/10.1007/s11192-017-2302-5).

The unit of assignment is a citation link. Seed subgraphs evolve through mutation, crossover and deterministic local improvement. A size-normalized boundary cost rewards cohesive link sets. Sharing links or nodes across solutions is allowed. No topic labels are used in optimization. The authors studied about 15,000 astronomy and astrophysics papers from 2010 with cited sources and about 100,000 papers in a multi-year direct-citation graph. They examined costs, link coverage, overlap, descriptive terms and matches to Infomap. In the 2010 analysis they selected 127 communities, including one covering 74% of links. The emergent overlap depends on the cost and selection criteria.

**Local use.** A relevant conceptual control for papers with several roles. A query would need to supply seeds and evidence for interpreting each membership. Multiple searches and sensitivity to missing edges weigh against an initial full-scale run. Reproduction needs the network, seed scheme and search settings. An official executable was unverified.

## Choosing the right unit of retrieval and comparison

### A natural-language question with known target papers

Anirudh Ajith, Mengzhou Xia, Alexis Chevalier, Tanya Goyal, Danqi Chen and Tianyu Gao. [LitSearch: A Retrieval Benchmark for Scientific Literature Search](https://aclanthology.org/2024.emnlp-main.840.pdf), EMNLP, 2024, §§2–3 and Tables 3, 6. [Data and code](https://github.com/princeton-nlp/LitSearch).

The authors test 597 reviewed ML/NLP questions, 351 generated from citation contexts and 246 written by paper authors. Against a reported 64,183 ACL/ICLR papers, they compare frozen lexical and dense rankings and GPT-4o reranking of titles and abstracts. One variant adds references of retrieved seeds before reranking. No task-specific ranker is fitted. For broad recall at 20 and specific recall at 5, respectively, Table 3 reports BM25 at 39.9 and 50.0, GritLM-7B at 70.8 and 74.8, reranked GritLM at 75.3 and 79.2 and its one-hop variant at 73.2 and 77.0. For BM25, one-hop improved broad recall over ordinary reranking. Candidate and context budgets differed across those variants.

**Local use.** Use frozen retrieval and equal-budget one-hop expansion as discovery controls with mapped targets, released questions, models and query prompts. Questions derived from citations can favor paths through the citing paper. Test independently written topics separately. Even broad questions here have particular target papers, with no required division into directions.

### A short query and a paper need different representations

Amanpreet Singh, Mike D’Arcy, Arman Cohan, Doug Downey and Sergey Feldman. [SciRepEval: A Multi-Format Benchmark for Scientific Document Representations](https://aclanthology.org/2023.emnlp-main.338.pdf), EMNLP, 2023, §§3–5, Tables 1–2. [Benchmark code](https://github.com/allenai/scirepeval) and [SPECTER2 models and instructions](https://github.com/allenai/SPECTER2).

SPECTER2 starts with title–abstract embeddings trained on six million triples across 23 fields, including citation positives, easy negatives and hard second-order negatives. Task-specific control codes or adapters produce different embeddings. Training uses classification losses, regression error and triplet margins for proximity and search. SciRepEval covers 24 tasks across four formats, evaluated by task-specific measures including F1, correlation, MAP and nDCG, with in-training and held-out tasks distinguished. Table 2 reports aggregate scores of 69.1 for Base, 70.9 for Adapters and 71.2 for the adapters plus control-codes ensemble. These averages combine tasks with different meanings.

**Local use.** Freeze a documented version. The authors specify the ad hoc query adapter for short text and allow the proximity adapter for candidate papers. Use proximity on both sides for paper-to-paper comparisons. Reproduction needs the benchmark splits, checkpoints, tokenizer, truncation rule and adapter versions. Title-only records warrant a separate check. This is a pretrained baseline with citation exposure even when no local graph is used.

### Learning proximity when direct citations are sparse

Malte Ostendorff, Nils Rethmeier, Isabelle Augenstein, Bela Gipp and Georg Rehm. [Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings](https://aclanthology.org/2022.emnlp-main.802.pdf), EMNLP, 2022, §§3–5 and Table 1. [Code and models](https://github.com/malteos/scincl).

SciNCL embeds the S2ORC citation graph using PyTorch BigGraph, then uses controlled neighbor-rank ranges to select similar and dissimilar papers, leaving a gap to reduce contradictory pairs. It fine-tunes a title–abstract SciBERT encoder with a triplet margin. Two 684,000-triplet regimes distinguish replication of earlier exposure from excluding mapped SciDocs papers. In the latter, the mean of 12 SciDocs metrics was 81.1 versus 79.4 for SPECTER. This includes classification, citation prediction, co-view/co-read and recommendation measures. The authors mapped 98.6% of test-collection identities, leaving possible residual overlap.

**Local use.** A frozen paper-similarity control for grouping. Raw phrases differ from the training objects. Reproducing the training needs the S2ORC graph snapshot, ID crosswalk, embedding training and neighbor search. A local graph with absent outside-source rows changes neighbor geometry and supplies no direct supervision for direction labels.

### A shared method may be more informative than global resemblance

Sheshera Mysore, Arman Cohan and Tom Hope. [Multi-Vector Models with Textual Guidance for Fine-Grained Scientific Document Similarity](https://aclanthology.org/2022.naacl-main.331.pdf), NAACL, 2022, §§3–4 and Table 1. [Code, data and models](https://github.com/allenai/aspire).

ASPIRE represents abstract sentences separately. One variant matches a single closest pair, with guidance derived from co-citation sentences. Another uses optimal transport over sentence distances to model multiple matches. Contrastive training uses 1.3 million co-citation triples. On expert-judged CSFCube, queries target background, method or results. Across two folds and three reruns the SPECTER-initialized transport model reported aggregate MAP 40.79 and nDCG 61.41 at the first 20% of each pool. SciNCL scored 39.37 and 59.24. On the method facet, ASPIRE's single-match variant exceeded its transport version in MAP, 28.86 versus 27.64.

**Local use.** A useful fixed-pool control for finding a method among topically different papers. Requires a query example or explicit facet, abstract segmentation, checkpoints and a policy for title-only records. Retraining needs co-citation *sentences*, which cannot be reconstructed from two reference IDs. A matched sentence is evidence for similarity, subject to human review of its meaning.

### When organization helps retrieval

SeongKu Kang, Yunyi Zhang, Pengcheng Jiang, Dongha Lee, Jiawei Han and Hwanjo Yu. [Taxonomy-guided Semantic Indexing for Academic Paper Search](https://aclanthology.org/2024.emnlp-main.407.pdf), EMNLP, 2024, §§3–5 and Table 1.

TaxoIndex maps papers to coarse topics and finer phrases using Microsoft's academic field taxonomy, text and LLM selection. It trains an add-on network to predict index entries for documents and queries, combining that objective with contrastive query–document ranking and hard negatives mined by topic and lexical overlap. The 431,416-node external taxonomy and synthetic training queries supply information absent from the local collection. Tests use CSFCube and DORIS-MAE with nDCG, MAP and recall. With SPECTER-v2 on CSFCube, TaxoIndex reports nDCG@10 of 0.417 versus 0.368 for full fine-tuning. The evaluation concerns rankings, leaving the scientific quality of the index as a user-facing organization unresolved.

**Local use.** A precedent for letting an offline structure inform search. Direct replication needs the taxonomy snapshot, generated queries, extraction prompts, backbone and learned modules. An official implementation was unverified. A corpus-derived index changes the source of concept supervision and needs its own control.

### A learned graph can reproduce its own labels

Italo Luis da Silva, Hanqi Yan, Yujing Wang, Jiangnan Ye, Lin Gui and Yulan He. [GRAFT: Graph-Distilled Generative Retrieval for Facet-Aware Scientific Literature Exploration](https://arxiv.org/pdf/2608.22381), arXiv preprint, 2026, §§3–5.

For 11,359 NLP papers with full text, the authors use GPT-5-mini to extract problems, methods, results and contributions, then combine within-facet MiniLM similarity with compressed shared-reference and co-citation counts. The resulting typed graph supervises a Llama-3.2-1B-Instruct retriever trained by cross-entropy to emit facet-text identifiers. Sampling floors and reversed neighbor examples improve identifier coverage. A trie limits valid identifiers. Graph-weighted reciprocal rank fusion filters and merges facet results.

The authors use 2019–2022 query papers for training, 2023 for development and 2024–2026 for testing. The 2,941 held-out query papers can still appear as training targets. Gold neighbors come from the full graph. Micro recall@20 was 0.326 for GRAFT and 0.357 for the graph retriever. Reported attribution precision of 0.922 measures agreement with graph labels. A separate manual check concerned extracted text items. Neither supplies independent topic judgments.

**Local use.** Relevant as an explanation and supervision caution. It requires a paper input, extracted facets, graph and identifier snapshots, full fine-tuning and decoding resources. An official runnable release was unverified. Constrained identifiers would enforce eligibility only if the allowed set were restricted to the core. They would still permit irrelevant choices.

## Scope limits for time, scientific claims and reading order

### Temporal vocabulary and its evaluation

David M. Blei and John D. Lafferty. [Dynamic Topic Models](https://www.cs.columbia.edu/~blei/papers/BleiLafferty2006a.pdf), ICML, 2006, §§2–4 and Figs. 4–5. [Author-lab code](https://github.com/blei-lab/dtm).

Dynamic topic models learn evolving distributions over words and document mixtures from time-binned counts. Gaussian state transitions connect adjacent natural parameters. Variational inference uses Kalman or wavelet approximations to optimize a likelihood bound. On 30,000 *Science* articles the authors explored 20 topics and compared prediction of the following year's articles at rolling origins. The dynamic model obtained better likelihood bounds throughout their comparison with static models fitted to the previous year or all previous years. The number of trajectories was fixed, and predicting vocabulary is a different endpoint from detecting a new direction.

**Local use.** A reference for descriptive longitudinal modeling if sufficiently stable annual coverage is established. Reproduction requires the original dated texts, dictionary, time bins and inference specification. Changes in which venues are represented, especially in 2026, could masquerade as changes in vocabulary.

Charu James, Mayank Nagda, Nooshin Haji Ghassemi, Marius Kloft and Sophie Fellenz. [Evaluating Dynamic Topic Models](https://aclanthology.org/2024.acl-long.11.pdf), ACL, 2024, §§4–6 and Table 3. [Official code](https://github.com/CharuJames/Evaluating-Dynamic-Topic-Models).

They evaluate a sequence of topic words using cross-time co-occurrence in a reference corpus and smoothness from recurring words in a time window. No learned evaluator is required. Tests include simulated intrusions and topic trajectories on NeurIPS, New York Times and UN debates. Crowd workers assessed word relatedness and smoothness on samples from two models. On NeurIPS, Spearman correlations with mean ratings were 0.57 for temporal coherence and 0.83 for smoothness.

**Local use.** These are possible diagnostics with aligned topics, time windows and a fixed reference corpus. Reproduction also needs model outputs and human-rating instructions. A sudden genuine innovation can lower smoothness. Novelty, historical influence and correctness of a claimed extension need separate evidence.

### Citation intent requires context

Arman Cohan, Waleed Ammar, Madeleine van Zuylen and Field Cady. [Structural Scaffolds for Citation Intent Classification in Scientific Publications](https://aclanthology.org/N19-1361.pdf), NAACL, 2019, §§2–4 and Tables 2–4. [Code and data](https://github.com/allenai/scicite).

The input is a sentence containing a citation. An attention-based bidirectional LSTM with contextual embeddings jointly learns intent classification, section-title prediction and citation worthiness. The auxiliary tasks provide supervision from document structure. SciCite includes 9,159 crowd-labeled train/development examples and 1,861 expert test examples from computer science and medicine. Its three classes cover background, method use and result comparison. Macro F1 reached 84.0 on SciCite and 67.9 on the distinct ACL-ARC scheme. The class inventories and task difficulty differ.

**Local use.** A boundary on claims. Reproducing this method needs marked passages, section information for auxiliary training, labels and the encoder. The current reference table supports a recorded citation. A claim that one method solves a predecessor's limitation requires a separate, explicitly supported proposition and usually passage-level expert checking.

### Reading-list inclusion and order are separate targets

Julien Aubert-Béduchaud, Florian Boudin, Béatrice Daille and Richard Dufour. [ACL-rlg: A Dataset for Reading List Generation](https://aclanthology.org/2025.coling-main.327.pdf), COLING, 2025, §§3–4, Table 5 and Appendix B. [Author repository](https://github.com/jjbes/aclanthology-tutorial-reading-lists).

The authors manually extracted 85 tutorial lists containing 662 distinct papers and created independently worded novice queries from tutorial descriptions. Twenty-seven lists had sections. They tested off-the-shelf systems with recall, nDCG and reciprocal rank at 20, using curated inclusion as evidence. BM25 recall was 9.7 against 6.6 for the reported SPECTER2 setup on their percentage scale. Appendix B describes the proximity adapter for both queries and documents. The authors flag possible LLM exposure to published tutorials. The experiments provide no validation of optimal reading order.

**Local use.** An inclusion benchmark after identifier and coverage audit. Retain the original and mappable denominators because references date back to 1977. Reproduce using the released tutorial queries, collection snapshot and model settings. Compare the documented short-query adapter as a separate adaptation. The contrast with LitSearch illustrates why a model ranking for detailed search questions cannot settle the reading-list task.

Jonathan Gordon, Stephen Aguilar, Emily Sheng and Gully Burns. [Structured Generation of Technical Reading Lists](https://aclanthology.org/W17-5029.pdf), BEA workshop, 2017, §§2–4 and Tables 1–4. [Author release address](http://techknacq.isi.edu) cited in the paper, current accessibility unverified.

TechKnAcq adds encyclopedic articles, book chapters and tutorials to 22,084 ACL papers. It fits bigram LDA, manually retains and names 238 of 300 topics, estimates concept links using top-word overlap and asymmetric cross-entropy, and predicts pedagogical roles from role annotations plus source priors. Query overlap and learner familiarity determine which related concepts to visit and which introductory or advanced documents to place around them.

The authors recruited 33 NLP researchers for 16 topics, eight with comparison lists. They assessed edits, movement, deletions, additions and pedagogical value. On the comparison topics, normalized stability was 0.70 for generated and 0.69 for expert lists, while normalized deletions were 0.23 and 0.16. Stable order can coexist with weaker selection.

**Local use.** Adapt the edit study if learning sequences become a goal. Full reproduction requires expanded educational materials, annotated roles, named topics, learner settings and readers. The original candidate expansion violates the core-only policy. Measuring whether users learn from a sequence would additionally require a learning outcome.

## What would constitute a contribution here?

**Separate the units of evidence.** A paper pair can share method language without sharing a research problem. A literature cluster can concentrate relevant papers without describing a useful direction. An author can cite two papers together to contrast them. Each relation can help generate candidates for inspection. A representative should be judged on how well it explains a particular direction to a reader. A historically foundational work requires historical evidence and a clearly stated universe. The [dataset inspection](../01_dataset_inspection.md) already documents an influential pre-2010 omission. No ranking function restores absent works to a core-only collection.

Three questions survive the comparison with prior work. The current study uses public data only. The first two can be tested against [published survey assignments](05_exploratory_data_analysis.md). The last would require a future change in scope.

| Research question | Why the literature leaves room | Minimum discriminating test | What would weaken the claim |
|---|---|---|---|
| When does structural evidence recover a missing direction? | Waltman et al. already admit auxiliary nodes. Bascur et al. show strong topic effects. Neither establishes an advantage under a one-sided bibliography and a fixed eligible corpus | Compare equal-budget text, core links and auxiliary-ID evidence. Check exclusive additions against published memberships, stratify by year and bibliography availability, and repeat after suppressing hub influence | Gains reduce to popularity, greater candidate volume or credit from reusing citations as judgments |
| Does the same paper pair need different grouping under different queries? | ASPIRE and multi-aspect taxonomies support aspect-specific views. Aggregated map quality can hide errors on papers that connect topics | Use pairs assigned differently in two published surveys. Compare global labels with query-conditioned assignments while fixing the papers | Any apparent effect is confined to different pools, different granularity or an unobservable editorial choice |
| Does organized discovery help people find a defensible example of each distinct approach? | Hierarchy matching, cluster coherence, list inclusion and target navigation measure different parts of this goal | Hold the available papers and reading budget fixed. Ask readers to identify different approaches and supply examples with evidence. Assess correctness, time, omissions and redundant distinctions. Repeat end to end with discovery enabled | Improved headings or cluster separation fail to change tasks completed correctly |

A **methodological contribution** would require a specified rule addressing one of these failure modes and matched controls against the closest alternative. An **empirical contribution** could establish where text or citation evidence helps, including a credible negative result. A **benchmark contribution** would require new, independently checked judgments of relevance, membership or usefulness, published with coverage accounting where permissions allow. A search engine, topic model and visualization connected together would be an **integration**. ISLE, Eliot and Knowledge Navigator already demonstrate that general idea.

The [inspected collection](../01_dataset_inspection.md) supports a first comparison based on core titles, available abstracts and recorded reference identities. All 130,855 core papers remain eligible. The 1,856 without nonblank abstracts and 14,454 with empty reference lists warrant separate reporting. These groups can overlap. An outside identifier may inform a connection but cannot become an example paper. This boundary makes matched discovery and direction judgments more informative than unrestricted survey recall.
