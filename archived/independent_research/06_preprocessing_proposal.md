# 06 · Preprocessing decisions

**Keep the auditable evidence separate from representations and evaluation labels.** The [audit](05_exploratory_data_analysis.md) found both highly concentrated missing abstracts and a small set of externally annotated studies with exceptionally complete metadata. Any cleaning that removes weak records will make the evaluated task easier to misinterpret.

Here N is the core size, V includes auxiliary IDs, M is the number of recorded edges, T counts input text units, D is embedding width, P is the total number of paper-to-path assignments and n is the size of a query workspace. Costs are planning estimates. No index or production pipeline has been built.

## Required for a credible study

| Operation and reason | Inputs → versioned output | When and cost | Benefit, risk and safeguard |
|---|---|---|---|
| Pin sources and parse strictly | Current JSONL bytes, schemas → digests, parse report, stable ID dictionary, C/O/U masks | Offline O(bytes + V) | Prevents mixed snapshots. Stable ordering matters for samples and ties. Stop on inconsistent joins. |
| Audit identifiers without merging | Core paperId, externalIds → namespace-specific lookup tables and conflict log | Offline expected O(N + key occurrences) | Allows strict matching and leakage checks. DBLP and normalized titles collide. Retain all versions until an auditable identity policy is approved. |
| Preserve text and provenance | Title, abstract, source fields → raw and derived views, nonblank and availability flags | Offline O(T) | Keep Unicode, mathematical notation, punctuation, case and hyphens in the raw view. A normalized lookup key can merge distinct formulae. Never replace the original. |
| Standardize time and venue | year, conference, list flags → year bins, collection status, cutoff masks | Offline O(N) plus O(M) per induced citation snapshot | Supports stratification. Equal years are ambiguous. Do not infer field, publication type or priority. |
| Preserve observed adjacency if testing structure | Source IDs and target lists → typed directed edge table or sparse incidence, separate row-presence, empty-list and target-class flags | Offline O(V + M) with integer IDs | Recompute counts under any cutoff. Preserve U even if a particular numerator can omit it. Missing lists cannot be filled with synthetic negatives. |
| Freeze external reference views | Public survey IDs, explicit paths, paper IDs → original path ledger, projection manifest, eligibility and exclusion reasons | Evaluation only, offline O(P + N) plus identifier validation | Retain repeated paths, record singleton and collapsed groups. Keep all survey headings, abstracts and memberships away from discovery. |
| Audit leakage before splitting | Query sources, versions, shared IDs, supplied papers → family blocks and per-fold purge lists | Evaluation only, offline O(P + sum of squared survey frequencies for shared papers) | Group related surveys, remove training examples touching held-out IDs in strict tests. Record how much remains. |
| Validate a request and output | Raw topic, optional user constraints, C and eligible year mask → recorded query variants, valid paper roles and evidence links | Online O(query length + output incidences) | Enforce membership before ranking and again after labeling, deduplication or expansion. Free text must not introduce external recommendations. Refuse unsupported claims. |

For deployment research, only the data steps needed by a given branch need to be built. The evaluation ledger must remain inaccessible to every inference branch. Build projections anew under each cutoff and keep sparse-group diagnostics separate from the raw projected data.

## Conditional work

| Question | Operation, input → result | Time and approximate cost | Advantage and possible loss |
|---|---|---|---|
| Are exact terms sufficient? | Tokenize title and abstract in separate fields → postings, lengths, document frequencies | Offline O(T), online proportional to postings read | Handles names and acronyms. Compare a punctuation-preserving identifier field with standard tokenization. Stopword or stemming rules can damage short technical names. |
| Are missing synonyms costly? | Frozen paper encoder on core title and available abstract → vectors plus truncation and model logs | Offline N forward passes, O(ND) storage. Online query encoding and O(ND) exact scan | Language and topic coverage may improve. Pretraining contamination, missing abstracts and truncation complicate interpretation. Estimate subword lengths before deciding on windows. |
| Are distinct facets needed? | Available core sentences → extractive spans with offsets or sentence vectors | Offline O(T) segmentation, then per-sentence encoding. Online local selection | Allows different evidence for task and method. Acronyms and formulas break sentence rules. A sentence containing a method may describe prior work. |
| Do links improve organization? | Incidence with cutoff-specific degrees → inverse postings, row support, hub strata | Offline O(M + V), online proportional to touched rows and postings | Supports local coupling and citation diagnostics. Normalize only within the declared snapshot. Capping a hub loses evidence and needs an uncapped comparison. |
| Does a global map help? | Core text or sparse edges → coarse groups, centroids and memberships | Offline per chosen learner or partitioner. Online routing plus local refinement | Amortizes repeated queries. Risks suppressing small or cross-cutting areas. Keep an unrestricted path and measure lost candidates. |
| Can names be extracted faithfully? | Member text and corpus frequencies → discriminating n-grams with document offsets | Offline global counts O(T), online O(local text) | Verifiable wording. Generic phrases and duplicated query terms can dominate. Distinguish descriptive tags from contribution claims. |
| Is temporal analysis interpretable? | Source availability and dated records → year-limited candidate, edge and vocabulary views | Offline per cutoff, O(T + M) if rebuilt | Prevents future-citer leakage. Corpus boundaries and pretrained weights still constrain historical claims. |

## Defer or avoid

* **Discarding title-only, isolated or low-citation papers** would selectively suppress ECCV years, new work and atypical venues. Carry evidence availability alongside every score instead.
* **Outside text enrichment** has no approved role. A local core-to-reference incidence already supports testing shared identities. Any later need for auxiliary text requires a distinct justification and the user's permission.
* **Global pairwise matrices or an unconditional projected graph** risk high memory use and concentration around a few reference IDs. Keep rectangular incidence and calculate selected relationships on demand.
* **Automatic field labels, reference completion, citation intent, prerequisite extraction and author features** require unsupported assumptions or additional evidence. Never fill these fields from a model and treat them as observations.
* **Full preprocessing for every architecture, a learned global taxonomy and an approximate index** are premature. Compare exact search costs and label feasibility first. Derive additional artifacts in separate, reproducible versions only when the experiment requires them.
