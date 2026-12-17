# 01 · What can this collection support?

**Finding.** The unit of discovery is a publication on a supplied venue list. Its title, sometimes its abstract, and the references observed from that list support a study of how to organize core papers under a topic. They cannot by themselves establish field completeness, scientific priority, citation purpose, or reader utility.

This report takes the [supplied inspection](../01_dataset_inspection.md) as factual evidence. Its SHA-256 is `7f492d94f8fd5b5bf5fdc7e05b227eca6df71a675f40c68162525beaac3eae6d`. Below, “reported” means verified in that inspection. Arithmetic is identified separately. See [05](05_exploratory_data_analysis.md) for the distinct follow-up measurements. No earlier methodological report entered the investigation.

## Snapshot and provenance

| Read-only source under MyDrive/s2_data | Reported bytes | Semantics |
|---|---:|---|
| papers_final.jsonl | 221,552,795 | 130,855 unique core IDs. Exactly these are eligible, subject to any evaluation time cutoff. |
| references_final.jsonl | 248,503,201 | One outgoing list per core source, including 14,454 empty arrays. |
| outside_papers.jsonl | 283,085,966 | 277,741 distinct non-core records. The catalogue is selective. |
| archive/ | 39 files | Acquisition caches, earlier snapshots and 4,238 old-to-new keys. No current target matched an old key in the inspection. Never concatenate snapshots. |
| dataset_stats.py, clean_for_embedding.py, dataset_statistics.pdf | 23,698 / 17,754 / 118,701 | Historical utilities and descriptive documentation. Neither raw observations nor a prescribed cleaning procedure. |

The inspection records 45 files totaling 3,790,480,504 bytes. It reports a second Drive check of three hashes and reproduction of five statistical outputs excluding machine-dependent fields. All 539,451 current JSONL lines parsed. Snapshot sizes sum to 753,141,962 bytes. This establishes internal consistency of the scan. It cannot establish coverage of all published work.

## Keys, text and missingness

* Join with exact opaque string `paperId`. Core and outside tables are disjoint by that key. Core `externalIds` dictionary key counts include CorpusId 129,574, DBLP 127,751, DOI 102,129, ArXiv 90,281, OpenAlex 1,533 and ACL 14. These counts overlap. Key presence is weaker than value validity or uniqueness. Never join a numeric CorpusId directly to paperId.
* Every core row has a title, year, conference, externalIds, in_official_list and list_source. All flags are true. Nonblank abstracts and abstract_from occur on 128,999 rows each. By subtraction 1,856 papers (1.42%) lack abstract text. Retain them as title-only, with weaker support for fine distinctions. citationCount is an integer on 129,574 rows. Its source population and snapshot time are not established for historical evaluation.
* references_from is populated on 116,392 rows versus 116,401 nonempty lists by subtraction. The difference of nine is a difference of margins. The cross-tabulation is unknown from those counts. Empty arrays can reflect missing acquisition. Even a nonempty list can be incomplete.
* The outside schema also includes title, year, publicationDate, venue, abstract, citationCount, source, cited_by_in_set and merged_ids. Respective coverage for the first six is 262,139 / 260,218 / 230,232 / 223,288 / 156,027 / 262,139. Source counts are 260,938 Semantic Scholar, 1,201 OpenAlex and 15,602 lookup failures. Only the identity is needed here. The catalogue threshold of at least two core citers comes from the supplied descriptive report and is distinct from an empirical check of current edges.
* No verified authors, keywords, subject tags, full text, citation contexts, relevance labels, dependency annotations or behavior logs occur in the current three schemas. Two archive samples include authors and PDF links. Neither archive coverage nor access to usable passages is established. No proposed main comparison relies on either.

## Graph observation model

Let C be the core, O the disjoint outside catalogue, and U the 357,441 distinct targets in neither catalogue. Let A = O ∪ U. The union of these observed IDs has **766,037** elements by addition, including **635,182** auxiliary identities. This is an identifier count, potentially larger than the number of distinct intellectual works. Keep the distinction between a catalogue record, a target occurrence and a real publication.

| Node type | Observed outgoing | Observed incoming | Eligible in any displayed paper role |
|---|---|---|---|
| C | Source list exists. Missing bibliographies remain possible. | Only from C. Zero means unobserved here. | Yes |
| O | No source row | From C only. Recompute from edges for a given cutoff. | Never |
| U | No source row | From C by construction | Never |

Observed edges E are ordered pairs in C × (C ∪ A), with no within-list duplicates, self-links or orphan sources reported. A reference shared by two core papers gives a **common target**. A pair cited together by a core source has a **common source**. Reversing an incidence for a similarity calculation does not create an observed reverse citation. A chain running out of an auxiliary node cannot be interpreted as forward citation traversal. Global citationCount cannot repair missing adjacency. Derived similarities, observed edges and eligibility should be separately labeled.

## Coverage and limits

The eight venue labels span 2010–2026. The 2026 collection is explicitly incomplete, including 2,952 CVPR and 2,250 ECCV papers and no NeurIPS records. The inspection also found 421 AAAI titles containing “Student Abstract” despite the supplied report's exclusion claim. Venue membership is weak evidence of subject and unreliable evidence of publication type. A field that publishes elsewhere may be poorly represented even with many matched papers. A search for topics spanning vision, NLP and ML may reflect different coverage across subfields.

A concrete boundary case from the inspection is the 2009 ImageNet paper with a stored local count of 11,052. It cannot be a returned foundation even if many eligible papers reference it. Earlier-than-2010 origins, journal work, preprints and later developments may be missing. A year establishes coarse ordering among observed records. Equal years are unresolved. First observed appearance is an upper bound on how late a topic could have begun **only if** that appearance is correctly dated and genuinely about the topic. Counts in a partial year cannot support a decline claim. The supplied 91.7% statistic concerns reference occurrences and has no interpretation as topic recall.

## Decision after reading the inspection

The schemas suffice to formulate a core-only discovery problem and exclude supervised dependency claims. They leave three decision-relevant gaps. First, venue and year imbalance and the intersection of missing text and missing edges affect what representation can cover. Second, observed internal connectivity and concentration of shared auxiliary targets determine whether expensive graph work deserves investigation. Third, a public-only study needs to know whether external survey structures retain more than isolated matches after projection. [05](05_exploratory_data_analysis.md) addresses these gaps. Running a retriever, learning representations, or fitting clusters would answer a different question and is outside this investigation.
