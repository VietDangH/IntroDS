# 07 · The question worth testing

**For a topic expressed in words, can we find eligible papers and group them in ways that change with the topic, while preserving papers that belong in several groups?** The user chose discovery with overlapping directions, public evidence only, and flexible computing resources. The scientific test is agreement with multiple documented organizations and the extent of that agreement under a limited venue collection. Whether the result teaches a reader more remains open.

## Alternatives considered

| Formulation | Use and scientific question | Data and closest precedent | What a public test could establish | Decision |
|---|---|---|---|---|
| Topic → ranked or diversified list | Find known references or a broad sample efficiently. Does expansion improve breadth? | Core text, optional graph. [LitSearch](https://aclanthology.org/2024.emnlp-main.840/) and [Berry-LR](https://aclanthology.org/2026.emnlp-main.2678/) | Known-positive and branch recovery. Few reliable judgments on extra results. | Necessary comparison. Cannot demonstrate organization. |
| Provided set → directions | Is a representation sensitive to the user's focus when availability is fixed? | Matched survey sets and published paths. [Zhu et al.](https://aclanthology.org/2025.emnlp-main.788/) | Direct assignment, co-membership, multiple-group recovery. Selection already done. | Primary diagnostic for isolating organization. |
| Topic → core set with overlapping directions | Help a reader see which problems or approaches coexist and where papers bridge them. Does conditional grouping improve agreement after retrieval loss? | [Knowledge Navigator](https://aclanthology.org/2024.findings-emnlp.516/), [TaxoBench](https://arxiv.org/abs/2601.12369v6) and the newly audited projections | Matched selection and organization under the same budgets, without assuming a single hierarchy. Extra papers remain unjudged. | **Recommended primary task.** Allows joint, map-first or document-first inference. |
| Topic → full hierarchy or concept DAG | Recover granularity and parent relations. | Expert trees or concept labels. [TaxoAdapt analysis and official links](03_closest_related_work_analysis.md) | Can compare paths in public trees, but filtering loses branches, and a taxonomy of concepts differs from a taxonomy of papers. | Secondary only where deep paths survive. |
| Topic → temporal network, foundational works or reading order | Understand historical influence or teach prerequisites. | Core years, local citations, tutorials. [ACL-rlg](https://aclanthology.org/2025.coling-main.327/) | Dates and recorded edges can be checked. Learning and dependency lack labels and citation passages. | Retain factual overlays only. |

## Observable inputs

Let $C$ be the 130,855 core IDs. Let $O$ contain the outside catalogue and $U$ the remaining observed targets, so $V=C\cup O\cup U$ is a disjoint union. Each $i\in C$ has $x_i=(t_i,a_i,y_i,v_i,m_i)$ for title, possibly missing abstract, year, venue and provenance/availability flags. Let $B\in\{0,1\}^{|C|\times|V|}$ record observed references. Its core columns give $D=B_{:,C}$. A zero records no observed edge. $O$ and $U$ have no outgoing rows. $BB^\top$ counts shared targets and $D^\top D$ counts co-citations of core pairs. Neither estimates the direction of scientific influence.

The query $q$ is a short topic or phrase. A user may specify a lens such as “methods” or “applications”, a year bound or a reading budget. All are optional. A frozen eligibility predicate gives $C_q\subseteq C$, normally all of C. In survey tests exclude the source survey and its known versions from output, features and expansion. Use only public topic wording as input. A test bibliography is hidden except in the explicitly supplied-set diagnostic.

## Output contract, independent of architecture

An admissible output is $Y_q=(S_q,\mathcal D_q,M_q,R_q,E_q)$. Here $S_q\subseteq C_q$ is the unique displayed set. $\mathcal D_q$ is a finite collection of named directions. $M_q\subseteq S_q\times\mathcal D_q$ records assignments. $R_g\subseteq\{i:(i,g)\in M_q\}$ optionally marks representatives. $E_q$ holds traceable evidence for selection, membership and any displayed relations. Every paper in any display role must pass the same mask. An auxiliary ID can affect a count but cannot appear as a displayed example, prerequisite or recommendation.

Membership need not be exclusive. Explicitly account for $S_q$ papers without adequate assignment evidence, such as a separate unassigned count. Do not force a name for every singleton. An unsupported query may return no groups and a coverage warning. Direction labels should distinguish the organizing question and point to specific core words or spans. Broad areas may admit parallel problem and application views. Narrow techniques might be better organized by the limitation or implementation family. Treat these as testable choices, never universal rules.

The number of groups, display shape, hierarchy and number of papers remain open. With a budget $b$, compare alternatives satisfying $|S_q|\le b$ and record assignment count, number of labels and navigation effort. Without one, estimate evidence support, inspect a coverage–redundancy curve on development topics and allow abstention. A cap on inspected candidates is a compute control. A display cap is a reading constraint. Neither is a definition of relevance.

### What to optimize and what can actually be measured

The conceptual objective is to recover relevant work across distinct directions and place it accurately while controlling redundancy and reading burden. These are separate criteria. Prefer Pareto improvements at matched burden. Where criteria trade off, report the alternatives. No universal weighted sum or presumed ordering of papers is required.

For each public survey $s$, let $G_s$ be its unique placed paper identities and $H_s$ its family of direct paper sets indexed by complete paths. Projection yields $G_s^C$ and $H_s^C$. Compute selection over both full and eligible denominators. Evaluate $M_q$ against each $H_s^C$ separately. A pair not co-assigned by that survey is evidence about that view alone. Nonlisted literature has unknown relevance. No local ground truth exists for recommendation quality. [10](10_evaluation_framework.md) defines the observables and failure cases.

## What qualifies as evidence?

| Claim | Defensible statement | Insufficient or additional evidence |
|---|---|---|
| Timing | Earlier recorded core publication year, or tied/unknown order | Precise first appearance requires version history and full dates. |
| References | The current core record lists another core ID. Two papers may share observed targets. | Intent, agreement, dependence and improvement need passages or validated relation annotations. |
| Alternative or bridge | Two papers appear under a published problem heading. One paper has multiple documented memberships. | Interchangeable solutions, transfer of ideas or causal influence need contribution-level evidence. |
| Representative | An eligible member is central under a declared within-group criterion or covers distinctive examples. | This is a selection explanation. Scientific importance and pedagogical value are unverified. |
| Foundational | Show early observed examples and later local uptake separately, restricted to an explicit cohort. | Avoid the unqualified label “foundational”. It confounds age, field size, missing venues and actual priority. |
| Evolution | Compare observed group shares at comparable coverage, with visible gaps. | Name drift and new venues can simulate emerging directions. A chronological ordering is insufficient to infer a curriculum. |

A useful demonstration could say “included because its title matches the requested term and it shares references with this group” with auditable counts. It cannot turn that into “introduced the technique” without independent evidence.

## Research questions

1. Holding the papers fixed, does conditioning on the stated topic explain any of the variation in published co-membership beyond a single global similarity? The [657 discordant pairs](05_exploratory_data_analysis.md) motivate a direct falsification test.
2. At comparable assignment and reading burden, does preserving multiple memberships improve recovery of distinct peer groups, including small groups? Does this survive discovery errors?
3. Does observed reference evidence add information beyond strong text, and in which coverage strata? Evaluate only after a text control. Treat auxiliary identities as one optional source.

These are research questions. They do not commit the project to a particular inference procedure, number of outputs, model family or training regime.
