# Discovering scientific literature by testing where a direction leads

**Primary method proposal · 13 December 2026 · Conceptual design**

## 1. Research idea

A topic query such as *positional embeddings* may retrieve many papers on one popular approach and just two on another. A clustering routine can put those two papers together. The more useful question is whether treating them as a distinct direction would lead the reader to additional, otherwise overlooked work.

I propose **an iterative search in which each tentative direction must earn further search effort**. A direction starts with a discriminating phrase and two core papers that share evidence beyond that phrase. From the same unseen corpus, run one search conditioned on that direction and one continuation of the original topic search. Before looking at either page, freeze what counts as support for the direction and for its rivals. Renew the specialized search only if it brings back more distinct support than the ordinary continuation. Both pages remain available to improve the map.

This separates two decisions that are easy to confuse. A small direction can deserve a place on the map even when another search for it would waste the reader's time. A popular direction may warrant no special expansion because the ordinary search already covers it. A paper can support several directions without being counted as a unique discovery for all of them.

The main deliverable for a query is a **flat, overlapping map of named groups**, with core papers, one representative per displayed group, evidence for membership, recorded core-to-core references, years, and an explicit area for unassigned matches. It makes no claim to recover a unique taxonomy, establish scientific priority, or teach a prerequisite sequence. It uses a pretrained encoder, with no local training, generative model, paid service, global partition or outside-paper text.

### Research claim and status

The proposed contribution is a **branch-level decision rule** tying the next search to the measured difference in new, nonredundant peer support under a common, frozen test. Its scientific claim is falsifiable. At matched search and display budgets, this rule should recover more of the distinct groups in public surveys without sacrificing membership quality relative to searching every branch uniformly. This is a hypothesis. No effectiveness measurements have been made.

[Knowledge Navigator](https://aclanthology.org/2024.findings-emnlp.516/) already supports further search within named subtopics. [IterSurvey](https://arxiv.org/html/2510.21900v1#S3.SS1) revises an outline and proposes more searches. [GIST](https://arxiv.org/html/2607.09149v1#S5) allocates retrieval effort to hypothesized concepts, and [Petcu et al.](https://aclanthology.org/2026.eacl-long.322.pdf) dynamically choose among subqueries. The proposed comparison concerns the **specific renewal signal and its effect on the returned organization**. Neither feedback, multiple queries, overlap nor their combination justifies a priority claim.

## 2. Architecture

~~~text
ONCE PER VERSIONED CORPUS
  Core titles, abstracts, years, provenance          Recorded reference rows
                    |                                          |
        Validate IDs and freeze eligible core mask C <---------+
                    |                                          |
       Text statistics, title phrases,                 Directed C -> C edges
       lexical postings, frozen document vectors       for factual display
                    |                                          |
PER QUERY           v                                          |
  Topic -> eligibility and topicality -> original ranking       |
                    |                         |                |
            initial inspected set             |                |
                    v                         |                |
  +-------> propose labels and anchor pairs   |                |
  |         assign by evidence beyond label   |                |
  |         suppress redundant directions     |                |
  |                 |                         |                |
  |           freeze current map              |                |
  |                 |                         |                |
  |         one direction's search       next topic page       |
  |                 +------------+------------+                |
  |                              v                             |
  |          compare new, distinct support at equal depth       |
  |          renew or stop that search, retain both pages      |
  +------------------- while slots remain                      |
                                 |                             |
                  rebuild and fit the reading budget           |
                                 v                             v
       named groups + shared papers + representatives + observed links
                    + years + unassigned matches
                                 |
                    final core-ID and evidence checks
~~~

The loop always reserves ordinary topic exploration. When no direction can be queried, only the original ranking advances. The relational overlay has no feedback path into the primary search. Section 9 specifies a separate citation-based challenger.

## 3. Problem, observations and constraints

Let $C$ contain the 130,855 unique core paper IDs. Let $O$ be 277,741 catalogued outside IDs and $U$ the 357,441 other observed targets without a record. Set $A=O\cup U$ and $V=C\mathbin{\dot\cup} A$. For each $i\in C$, keep title $t_i$, possibly blank abstract $a_i$, year $y_i$, venue $v_i$ and provenance/availability flags $m_i$. Every title is available. There are 1,856 blank abstracts, 14,454 empty reference lists and 8,144 internally isolated papers. The [audited data](../independent_research/05_exploratory_data_analysis.md) support textual access even in the absence of links.

The binary directed incidence matrix $D\in\{0,1\}^{|C|\times|V|}$ records only observed citations. There are 5,519,091 observations, of which 2,474,686 have core targets. Auxiliary nodes have **no observed outgoing rows**. A zero is absence from this snapshot. An empty list does not assert an empty bibliography. No external count supplies missing edges.

A request gives nonempty text q, optional core filters and an optional display limit b. Let $C_q\subseteq C$ be the eligible IDs after applying these filters and, in evaluation, excluding the source survey and its known versions. The ordinary static setting uses all of C. The system has an inspection limit B independent of b. If the reader supplies no b, expose all inspected, topically eligible papers, with representatives first and remaining items expandable. Work limits are configuration parameters, never the unknown size of a reference bibliography.

The output is $Y_q=(S,\mathcal G,M,r,L,E,Z)$, where

* $S\subseteq C_q$ is the set of distinct displayed papers, with $|S|\le b$ when b is supplied.
* $\mathcal G$ contains displayed direction records. $M\subseteq S\times\mathcal G$ contains every retained assignment, allowing several per paper. $r_g$ is a representative in group g.
* $L$ contains recorded directed citations among displayed papers and links between directions through shared displayed members. $E$ stores supporting spans, token matches, provenance, search origin and scores. Z contains displayed papers without an assignment and coverage warnings.

A direction is an **observed, query-specific group defined by two anchor papers, a phrase and a membership predicate**. It is neither a permanent field label nor an inferred causal relationship. The method seeks useful breadth and faithful grouping at finite cost. It makes local, deterministic choices rather than claiming to solve a global optimum. The internal search objective is incremental support. Independent external agreement is the research endpoint.

## 4. Offline preparation

All ID comparisons use the exact opaque paper ID. No title merge or alias substitution is implicit. Use stable bytewise ID order for ties. Store source hashes, model revisions, tokenizer, preprocessing choices and all parameters in a manifest. Enforce group evidence over distinct IDs. Flag known duplicate versions for sensitivity analysis. Unresolved versions can still inflate evidence.

| Input | Operation and reusable output | When to rebuild | Cost and limitation |
|---|---|---|---|
| Three current tables | Validate joins, flags and membership. Build integer IDs, core mask and immutable metadata view. Keep raw fields. | Any snapshot or ID policy change | Linear in input bytes. A correct join cannot establish field coverage. |
| Core title and available abstract | Normalize a matching view with Unicode NFKC and case folding. Split into maximal letter/digit runs. Retain raw offsets and original case. Keep title and abstract boundaries. Store term frequencies, distinct token sets, document frequencies and lengths. | Text or tokenizer change. Update corpus counts after additions. | Linear in tokens. Punctuation may carry scientific meaning, so preserve raw text for display and the encoder. |
| Core titles | Enumerate contiguous two- and three-token title phrases in the matching view. Store title document frequencies, original spellings and offsets. | Title or corpus change | Linear in title length for these widths. Unseen synonyms can split a field. |
| Lexical fields | Build postings over concatenated title and available abstract. Use distinct query terms with the BM25 rule below. | Text, tokenizer or corpus change | Linear postings storage. Standard lexical evidence favors repeated wording. |
| Core texts and frozen weights | Encode title, separator and available abstract with the SPECTER2 proximity adapter, first output token, L2 normalization, maximum 512 subword positions including special tokens. Log truncation. Store $u_i\in\mathbb R^{768}$. | Re-encode changed records, or all for a model change | One pass per paper. A scientific embedding can conflate related tasks and methods. |
| Observed references | Store sparse directed core-to-core rows and coverage flags for the factual overlay. Keep the original source file. Auxiliary inverse postings are needed only for the graph experiment. | Edge or identity change | Linear in observations. No global pair projection. |

Use the [official SPECTER2 models and adapters](https://huggingface.co/allenai/specter2_adhoc_query). Use a locally cached, pinned revision. This is a learned representation with prior citation exposure. “No local graph in discovery” is the appropriate experimental label. No corpus-specific fitting is performed. When an evaluation removes sources, exclude their text, document frequencies, edges and any derived statistics from the relevant view. Frozen per-document vectors need only be masked.

## 5. Starting a topic search

Encode q with the matching SPECTER2 ad hoc query adapter, first token and L2 normalization to obtain $u_q$. Let $x_i=u_q^\top u_i$. A zero-norm or failed document vector has no semantic rank. An encoder failure on the query is a reported error. A blank tokenized request requires clarification.

The topical eligibility set $T$ contains core papers in $C_q$ with $x_i\ge\tau_q$ **or** an exact contiguous match of the full normalized topic in either text field. Here $\tau_q$ denotes a common development-calibrated floor for the query encoder, not a fitted threshold per test topic. Exact matches keep named techniques accessible. The semantic path admits papers without the literal query. This screen has a real ceiling. Report known references lost here. Nothing outside T can be recovered by later expansion.

For distinct query terms w, compute BM25 using $N$ documents in the permitted statistics view, field length $\ell_i$, mean length $\bar\ell$, term frequency $f_{iw}$ and document frequency $df_w$.

$$
l_i=\sum_{w\in q}\log\!\left(1+\frac{N-df_w+0.5}{df_w+0.5}\right)
\frac{f_{iw}(k_1+1)}{f_{iw}+k_1(1-\beta+\beta\ell_i/\bar\ell)}.
$$

Use $k_1=1.2,\ \beta=0.75$ as the [documented Lucene reference settings](https://lucene.apache.org/core/9_12_1/core/org/apache/lucene/search/similarities/BM25Similarity.html). Within T, rank valid dense scores and positive lexical scores separately. Missing ranks contribute zero. The original topic order $\pi_0$ is descending

$$
R_i=\frac{1}{60+\operatorname{rank}_x(i)}+
\frac{1}{60+\operatorname{rank}_l(i)}.
$$

Ranks start at one. The 60 is the conventional [reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) reference choice. It does not specify a number of outputs. Resolve ties by ID. Inspect the first $\min(s,B,|T|)$ papers to create $P_0$. Here s is the initial evidence allowance. “Inspected” means admitted to phrase mining, peer checks and map construction. A vector scan can score the full eligible corpus without inspecting every paper in that sense. Charge both forms of work separately.

If T is empty return an explicit empty-result flag. If fewer than two papers can support a group, return available matches as unassigned. Exact-only records without vectors can enter groups via lexical evidence. Skip a direction search if its anchors have no usable semantic evidence, while retaining the group.

## 6. How papers become research directions

### 6.1 Propose a checkable label

At each update, enumerate title phrases p over the inspected set P. Let $A_p$ be the inspected papers containing p in the title. Require two distinct carriers, at least one token outside q, and both endpoint tokens below the high-frequency cutoff $\gamma$ in the corpus (document frequency fraction). Let $df_p^{title}$ be the count of titles containing p. Rank by

$$
J(p,P)=\log(1+|A_p|)\log
\frac{(|A_p|+1)/(|P|+2)}{(df_p^{title}+1)/(N+2)}.
$$

Keep positive J only. This favors repeated phrases enriched in the topical evidence, rather than globally common text. Resolve equal J by longer phrase, then normalized spelling. An eligible phrase may denote a task, method, application, dataset or artifact. Do not automatically label it as one of these. The presented name is an actual title span from an anchor. Restore original spelling.

### 6.2 Require evidence beyond the phrase

Let $W_i$ be the distinct normalized tokens of the title and abstract whose corpus frequency fraction is at most $\gamma$. Define

$$
V_i^p=W_i\setminus(\operatorname{tokens}(q)\cup\operatorname{tokens}(p)),\qquad
w_p(i,j)=\frac{|V_i^p\cap V_j^p|}{\sqrt{|V_i^p||V_j^p|}}.
$$

Set $w_p$ to zero for an empty vector or fewer than two shared residual token types. This binary cosine is an intentionally simple, inspectable second view. Removing the query and name prevents a shared headline alone from passing. Retain the matching tokens and their original sentence or title offsets. The dense search and this lexical check are correlated through the same text. They are not independent judges.

For each proposed p, take its first h carriers by $\pi_0$, or all if fewer. Among distinct pairs maximize $w_p(a,b)$, breaking ties by the better worst original rank and then the ordered ID pair. If the maximum is below $\sigma>0$, no group is created. Otherwise store $F_g=\{a,b\}$ and p as immutable anchors and name for g. This deliberately avoids allowing later recruits to quietly redefine the standard by which they are judged. At most one record per normalized phrase is registered in a query.

### 6.3 Define assignments, including overlap

For an eligible paper i and direction g with phrase p, define

$$
e_g(i)=\min_{j\in F_g\setminus\{i\}} w_p(i,j),\qquad
v_g(i)=\mathbf1[e_g(i)\ge\sigma],\qquad
M_g(P)=\{i\in P:v_g(i)=1\}.
$$

An anchor is supported by the other anchor. Everyone else needs support from both. A newly discovered paper need not contain p or the literal query. An anchor influenced proposal selection, so its evidence is weaker than a fresh hit. The output distinguishes these roles. A paper outside all retained sets remains a topic match without a direction.

Two directions g and h are allowed to coexist only when

$$
F_g\setminus M_h(P)\ne\varnothing,\quad
F_h\setminus M_g(P)\ne\varnothing,\quad
\frac{|M_g(P)\cap M_h(P)|}{|M_g(P)\cup M_h(P)|}<\delta .
$$

The first two tests guarantee an anchor unique to each side of this comparison. The last suppresses near duplicates even when a few members differ. This is a flat view. Nested or synonymous groups can be suppressed together. The system does **not** assert scientific equivalence or union their members without checking them.

Use an ordered greedy pass. Reconsider all registered records in creation order. Retain a record when compatible with every already retained record. A suppressed record keeps its history. Then consider up to H highest-J unregistered phrases, in priority order, adding qualifying compatible groups until the registry safety cap K is reached. Mark conflicting attempts for diagnostics. Reconsider unregistered phrases at the next update. Registered predicates and anchor pairs do not change. Membership sets grow on P, so duplicate suppression may change. A previously stopped search stays stopped even if its label reappears.

Skip a previously failed pair-strength test while its ordered top-h carriers are unchanged. A compatibility rejection must be reconsidered after the map changes. A finite H can still hide valid lower-ranked phrases. This is a measurable truncation risk.

This construction produces overlap without an extra classifier. If i belongs to both g and h, there is a distinct anchor in each group outside the other. Each has a qualifying link to i. If i is itself an anchor shared by both groups, the two exclusive anchors are still different from i. This is pairwise support, not a guarantee of a unique witness for each direction against all other directions simultaneously. The claim remains valid on display because both anchors for each displayed group are always shown.

### 6.4 Granularity and small directions

The group count depends on observed title recurrence, the strength of non-label evidence and redundancy. $\sigma$ controls how narrowly membership is drawn, while $\delta$ controls how similar surviving groups may be. The two distinct anchors are a structural minimum. A pair may remain a **tentative direction**. A third qualifying paper supplies further support. A single emerging paper stays discoverable even when a defensible group is impossible. There is no citation minimum or age bonus.

The current map can split a broad theme when new, more specific phrases acquire distinct support. There is no learned hierarchy or semantic synonym oracle. The fixed width of title phrases, the priority of earlier anchors and the finite exploration budget introduce biases. These are explicit tests in the evaluation, especially for very small directions and alternative terminology.

## 7. Let the map change the search

### 7.1 Choose a search to test

For the retained map $\mathcal G_t$, define the papers exclusive to g as $X_g=M_g(P_t)\setminus\bigcup_{h\ne g}M_h(P_t)$. The current feedback set is $S_g=F_g\cup X_g$. This preserves the original identity while preventing a newly discovered bridge from steering several searches. Use only nonzero vectors in averages. Choose an open, retained direction with at least one valid anchor vector, prioritizing fewest previous probes, then smallest current membership, then creation order. This gives new, small directions an opportunity before repeatedly funding large ones.

Average the two sources of semantic evidence without fitted weights. For unseen $i\in T\setminus P_t$ with a valid vector,

$$
\mu_g=\frac{1}{|S_g^+|}\sum_{j\in S_g^+}u_j,\qquad
d_{gi}=\tfrac12 x_i+\tfrac12 u_i^\top\mu_g,
$$

where $S_g^+$ contains the valid feedback vectors. Keep the mean unnormalized. A diffuse set automatically exerts less influence. For an unseen exact-only paper with no valid vector, place it after scored candidates in original topic order. The half weights express equal treatment of original and local evidence, and are a design convention for sensitivity testing. This is a dense retrieval proposal. It does not decide membership.

### 7.2 Decide whether to search this direction again

Freeze P, all retained predicates and the original order. With remaining inspection slots c and configured page depth m, take $a=\min(m,\lfloor c/2\rfloor,|T\setminus P_t|)$. From the **same unseen set**, form the first a results $D_g$ by $d_{gi}$ and the first a results $Q$ by $\pi_0$. No labels from these pages may change the current test. Define a binary indicator

$$
z_g(i)=v_g(i)\prod_{h\in\mathcal G_t\setminus\{g\}}(1-v_h(i)).
$$

The observed marginal support is

$$
\Delta_g=\frac{\sum_{i\in D_g} z_g(i)-\sum_{i\in Q} z_g(i)}{a}.
$$

Only $\Delta_g>0$ renews g for a later turn. A tie or loss closes its search for this query. A closed direction can still gain members found elsewhere and remain visible. Do not delete the group as a consequence of this test. A new registration cannot reset a closed record for the same phrase. A genuinely different alias remains a possible source of duplicated effort.

A shared page item contributes equally and cancels. A multi-direction paper gets no *exclusive* reward, yet it can be a valuable displayed bridge. This matters because allocating separate searches for the same easily reached papers spends effort without widening the map. It can also penalize interdisciplinary work, which must be measured. If the direction page returns two exclusive matches and the ordinary page one at depth four, the gain is $1/4$. This is a difference in **proxy support**. It is not a causal treatment effect, a probability, a significance test or evidence that the recovered papers are scientifically correct.

### 7.3 Update and terminate

Charge $2a$ slots, including cross-page duplicates. Add $D_g\cup Q$ to P once per ID. Recompute groups, including new proposals from all inspected topical matches, and recalculate the feedback sets. Unassigned results can initiate a new direction. If no open branch is available, or c is one, take up to $\min(m,c)$ unseen original results and charge the actual number. Continue until the charged limit is reached or T is exhausted. Rebuild after the last addition before rendering. Each update consumes a slot and adds at least one new ID whenever work remains. There are at most $\min(B,|T|)$ additions of distinct papers and at most B rounds. A budget stop never certifies topic completeness.

The control page supplies the comparison and keeps looking for directions that the existing map would otherwise neglect. Its cost is real. Since both pages are consumed, the actual alternative at the same total cost is the **first two original pages**. A positive difference against the first page can coexist with a loss to that alternative. The primary benchmark therefore charges both pages and checks the two-page alternative as well as complete search policies. Report an additional comparison at equal distinct inspected counts.

## 8. Construct the reader's map

1. Order retained groups by whether they have a non-anchor member, then by the better worst anchor rank in $\pi_0$, then creation order. With a finite b, admit each group whose two anchors fit in the remaining **unique-paper** slots, counting already included IDs once. Skip a group that does not fit. If b is absent, admit all.
2. For each admitted direction, order its members by decreasing $e_g(i)$, then original topic rank and ID. Add one unseen paper per direction in round-robin order until b is reached or these lists are exhausted. Fill spare slots from the inspected set by original order. Attach every passing assignment for admitted directions, including assignments to papers selected through another direction. Mark papers with no visible assignment. Distinguish hidden-by-budget from unsupported.
3. The Jaccard suppression test applies to the inspected pool P. Projection to S may change Jaccard, so expose visible and total support counts and flag visible group pairs crossing the duplicate threshold. Label groups with only two visible papers as tentative in the display even when additional support exists off screen. For each displayed group $G_g=M_g(P)\cap S$, choose a representative maximizing
$$
c_g(i)=\frac{1}{|G_g|-1}\sum_{j\in G_g\setminus\{i\}}w_p(i,j).
$$
Break ties by original rank and ID. This is an evidence-based exemplar among displayed members. It can differ under another display limit. It is not a judgment of influence or priority. A representative may exemplify multiple groups.
4. Present the label's literal title sources, shared residual terms with offsets for each assignment, the representative's peer score, original versus direction search provenance, evidence count and support status. Display exact years without ordering equal years. Link displayed directions through named shared core IDs. For citations, take $D$ restricted to $S\times S$, preserving arrow direction. Show recorded links only. The data do not warrant “extends”, “solves”, “depends on”, or historical-origin claims.
5. Enforce $S\subseteq T\subseteq C_q$, representatives in their groups, both anchors visible, membership evidence present, and all endpoints and linked paper records in S. Fail closed on any violation. Auxiliary targets cannot be returned as records, examples, references, tooltips or inferred recommendations.

## 9. Why citations are used conservatively

The primary method displays observed core edges but does not require any paper to have them. One outside ID accounts for 14.67% of auxiliary shared-reference pair contributions. All 357,441 uncatalogued IDs occur once, so they connect no two distinct core bibliographies in this snapshot. Missingness is strongly associated with year and venue. A link-based admission requirement would give newer and incompletely observed papers fewer opportunities.

The strongest structural alternative is a **substitute discovery route**. For each scheduled direction expand one hop to core citers and references of its feedback set, plus core papers reached by shared targets. Rank by distinct seed support, fractionally discounting large target degrees. Apply the same topic screen, frozen verifier, page depth and renewal rule. This tests whether citation neighborhoods expose sources the semantic search misses. Outside identities supply an inverted incidence lookup only. No walk follows an invented outgoing reference from an auxiliary node. The [evaluation plan](method_evaluation_plan.md) defines this route precisely and controls for hubs, missing rows, time and venue. It is a challenger, not an unresolved component of the selected architecture.

## 10. Parameters, cost and falsification

| Decision | Fixed in this proposal | Development or user choice |
|---|---|---|
| Representation | Core-only, frozen paired encoder, lexical topic order, residual text verification | Pin exact model and tokenizer revision. Test a different encoder as a control. |
| Structure | Two anchors, support beyond the label, compatibility between groups, flat overlap | Frequency ceiling $\gamma$, semantic floor $\tau_q$, support floor $\sigma$, duplicate cutoff $\delta$ |
| Search | Same unseen pages, strict positive exclusive difference for renewal, continued topic search, frozen predicates | Initial depth s, page depth m, inspection budget B, phrase shortlist H, carrier cap h and registry cap K |
| Display | Include both anchors, preserve visible assignments, choose a peer-based exemplar | Optional reader limit b. No fixed universal paper or group count. |

Require $0<\gamma,\sigma,\delta\le1$, $-1\le\tau_q\le1$, integer $B,s,m,H,K\ge1$, $h\ge2$, and nonnegative integer b if present. Choose thresholds only in development families, comparing stability, legitimate abstention, assignment burden and retrieval loss under declared resource limits. No test gold size, names or paths set these values. If supervision cannot support selection, report sensitivity across preregistered settings and avoid a tuned superiority claim.

At N = 130,855 a single 768-wide float32 matrix is about 383.36 MiB. One complete semantic scan uses 100,496,640 multiply–accumulates. Each direction probe adds another scan if computed exactly. The original order can be reused. With average token-set comparison length L and R map builds, naive proposal checks scale as $O(RHh^2L)$. Cached membership for registered records costs $O(KBL)$, with up to $O(RHBL)$ more for proposals later rejected. Compatibility checks cost up to $O(R(K^2+HK)B)$ with simple sets. Paper-pair work for representatives is local to the display. There is no full-corpus quadratic matrix. Colab GPU encoding is plausible, with CPU lexical processing and local checks. No device speed, latency or effectiveness is asserted. [Resource and failure analysis](method_feasibility_and_limitations.md) separates the stages.

The primary test uses public survey assignments. The audited exact-ID projection of [Zhu et al.](https://aclanthology.org/2025.emnlp-main.788/) covers 2,697 of 10,922 paper–survey instances. There are 232 cases in 59 surveys with different peers on both sides of an overlap. These figures describe the available evidence, prior to splitting. They are not predictions or independent sample sizes. Evaluate selection against original and eligible denominators, group alignment on fixed and discovered pools, and overlapping membership against public groups. Compare ordinary search, fixed-pool groups, equal-turn expansion and raw-yield expansion under the same work limits. If the renewal signal fails to predict independent next-page value or a simple schedule gives equivalent organization, the proposed contribution is unsupported.

## 11. What this proposal commits to

The central idea is to let a provisional direction **search for more papers and face a competing use of the same search effort**. Its definition stays fixed while that decision is being made. This may uncover specialized work, preserve oversight of the broader topic and keep a shared paper from rewarding every branch. It fits an incomplete, core-only collection because the search needs the available titles and abstracts, without requiring citation prose or local training labels.

The main uncertainty is whether evidence supported by recurring terminology agrees with scientific distinctions people care about. Public data can test agreement with documented organizations. They cannot establish reader benefit or complete coverage. Approval is requested at review time for the flat overlapping output, the conservative two-paper minimum and the proposed experimental priorities. Actual deployment budgets and any later implementation, model training or paid resource use remain separate decisions.

**Companion documents** · [Design choice](method_selection_rationale.md) · [Pseudocode and numerical example](method_algorithm_and_example.md) · [Novelty review](method_novelty_analysis.md) · [Tests and baselines](method_evaluation_plan.md) · [Resources and critical review](method_feasibility_and_limitations.md)
