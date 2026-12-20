# F3 — Foundational Paper Ranking

An explainable, graph-based system for ranking **foundational scientific papers** retrospectively from citation network topology and triangulated knowledge-inheritance signals (without future prediction or black-box supervised fitting).

---

## 1. Problem Formulation

### 1.1 Input Data

The pipeline accepts three UTF-8 tables (`.jsonl`, `.json`, or `.csv`):

| File | Snapshot Count | Role | Key Fields & Coverage |
|---|---:|---|---|
| `papers_final.jsonl` | **130,855** | **In-corpus papers** from 8 ML/AI/CV venues (CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, AAAI, JMLR). **Only these papers are ranked.** | `paperId`, `title`, `year` (`130,855` valid), `conference`, optional `abstract` (`128,797` with length ≥ 50 chars; `1,991` < 20 chars) |
| `references_final.jsonl` | **130,855** | Outgoing reference lists from in-corpus papers | `paperId`, `references` (`5,519,091` raw refs; `5,161,650` matched = `93.5%`; `14,540` corpus papers have empty/missing outgoing refs) |
| `outside_papers.jsonl` | **277,741** | **External cited papers** kept strictly as graph context (cited targets, topology, bibliographic coupling). **Never ranked (`score = NaN`).** | `paperId`, `title`, `year` (`260,218` valid; `17,523` missing), `venue`, optional `abstract` (`155,734` with length ≥ 50 chars; `121,958` < 20 chars), `merged_ids` (`2,291` aliases) |

Combined graph universe: **408,596 nodes** (`130,855` corpus + `277,741` outside).

### 1.2 Citation and Knowledge-Flow Graphs

1. **`G_cite` (Directed Citation Graph: `citing -> cited`)**
   - Built over all `408,596` nodes after `merged_ids` alias resolution, edge deduplication, self-loop removal, and an **observation cutoff at `obs_year = 2025`** (dropping `724,149` edges touching 2026 papers so incomplete 2026 proceedings do not distort rankings).
   - Final `G_cite`: **408,596 nodes, 4,437,501 directed edges**.
2. **`G_flow` (Chronological Knowledge-Flow DAG: `cited -> citing`)**
   - Derived from `G_cite` by filtering out:
     - edges with missing publication year on either endpoint (`124,129`),
     - reverse-time edges where `year[cited] > year[citing]` (`16,173`),
     - same-year strongly connected cycles (`11,928`), detected via Tarjan's SCC algorithm (`scipy.sparse.csgraph.connected_components`).
   - Final `G_flow`: **4,285,271 directed edges** forming a year-consistent DAG.

### 1.3 Proposed Scoring Method

#### Step A — Topic Clustering (Corpus-Only Fit)
- Encode `title + ". " + abstract` using `allenai-specter` (`max_seq_length=256`; falls back to TF-IDF+SVD only when `--embed_backend tfidf` or `auto` fails).
- Reduce to **128 dimensions via PCA**, apply **L2 normalization**, and fit **KMeans (`k = 20`, `seed = 42`) exclusively on in-corpus papers with abstract length ≥ 50 characters (`128,797` papers)**.
- Assign the remaining `263,506` nodes that have usable text (`2,058` title-only corpus papers + `261,448` outside nodes) to their nearest centroid. The other `16,293` outside nodes have text shorter than 10 characters, get no embedding, and receive no cluster (`cluster = -1`).
- Run quality (2025 snapshot): corpus-only cosine silhouette = `0.0989` (overall = `0.0818`), 5-seed corpus ARI mean = `0.8774` (min = `0.7454`).
- k-sensitivity (`scripts/analyze_clusters.py`, `f3_final/cluster_analysis/k_sensitivity.json`): compared k = 20 and k = 40 on the corpus-only fit.

  | k | Silhouette (corpus) | Davies–Bouldin | Cohort coverage (`year × cluster`) | `year_only` fallback | cohort `rho(year)` |
  |---:|---:|---:|---:|---:|---:|
  | 20 | `0.0965` | `3.06` | `97.8%` (`42,513`) | `971` | `≈ 0` |
  | 40 | `0.0913` | `2.95` | `95.1%` (`41,374`) | `2,110` | `-0.007` |

Both settings give similar cluster quality, but k = 40 leaves more papers in cohorts smaller than `min_cohort = 30`, so more of them fall back to `year_only`. We therefore keep k = 20. This sensitivity run is a separate execution, so its k = 20 row differs slightly from the final-run numbers reported above (silhouette `0.0989`, coverage `98.3%`, `758` `year_only` papers); the final-run numbers are the ones used for all scores and evaluation tables in this README.

#### Step B — Three-Signal Edge Triangulation on `G_flow`
For each directed edge `cited -> citing` in `G_flow`, three complementary inheritance signals are evaluated:

| Signal | Definition | Availability Threshold | Coverage (`G_flow`) | Positive Rule (`q_pos = 0.75`) | Positive Rate (among available) |
|---|---|---|---:|---|---:|
| **`s1` Semantic** | Percentile rank of `cos(e_citing, e_cited)` within the citing paper's reference list | ≥ 3 embedded references in citing paper | `99.8%` (`4,276,719`) | `s1 >= 0.75` | `26.5%` |
| **`s2` Structure** | Global percentile rank of Jaccard overlap of outgoing reference sets (bibliographic coupling) | `outdeg[citing] > 0` and `outdeg[cited] > 0` | `47.1%` (`2,018,216`) | `s2 >= 0.75` and `shared >= 1` | `25.0%` |
| **`s3` Lexical** | Binary indicator: citing title/abstract contains a coined 1/2/3-gram introduced for the first time in the cited paper's title | `min_prior_docs = 500`, `df <= 0.002 * N`, and ≥ `min_adopt = 3` citing adopters | `22.9%` (`979,326`) | `s3 == 1.0` | `7.5%` |

Cross-signal Spearman correlations indicate partly complementary evidence: `rho(s1, s2) = 0.496` (moderately correlated, so these two signals are not independent), `rho(s1, s3) = 0.186`, `rho(s2, s3) = 0.136` (`s3` is nearly independent of the others but covers only `22.9%` of edges).

Edge tiering on `G_flow`:
- **`strong`** (`avail >= 2` and `npos >= 2`): `301,685` edges (`7.04%` of `G_flow`; `12.62%` of edges with `avail >= 2`).
- **`mid`** (`avail >= 2` and `npos == 1`): `646,148` edges (`15.08%`).
- **`weak`** (`avail >= 2` and `npos == 0`): `1,441,777` edges (`33.64%`).
- **`insufficient`** (`avail < 2`): `1,895,661` edges (`44.24%`).

#### Step C — Seven Core Metrics in Two Equal-Weight Groups (`S = 0.5 * A + 0.5 * F`)
- **Authority (`A`)** computed on `G_cite`:
  1. `indeg` — raw in-degree (number of unique citing papers in the corpus).
  2. `pagerank` — directed PageRank (`alpha = 0.85`, L1 tol `1e-10`).
  3. `hits_auth` — HITS authority score (L1 tol `1e-10`).
  4. `kcore` — undirected k-core number (Batagelj–Zaversnik decomposition; max core = `45`).
- **Foundation (`F`)** computed on `G_flow`:
  5. `breadth` (`breadth_disp`) — semantic dispersion `1 - mean pairwise cosine` across citing papers, shrunk toward the corpus prior (`0.6321`) with pseudo-count `m = 5.0`.
  6. `longevity` — count of distinct **strictly post-publication years** (`year[citing] > year[cited]`) with ≥ 1 citation (max = `15` in corpus, `16` overall).
  7. `descendants` (`desc_core`) — number of unique descendants reachable within `core_hops = 3` hops along `strong` edges.

Each group score (`A`, `F`) is the unweighted mean of its component percentile ranks in `(0, 1]`.

#### Step D — Eligibility, Survey Flagging, and Three Output Ranking Scales
- **Global eligible pool (`43,484` corpus papers)**: `in_corpus == True`, non-null `year`, `age = obs_year - year >= 2`, and `indeg >= 5`. All other papers (including `outside_papers`) receive `NaN`.
- **Window eligible pool (`21,972` corpus papers)**: `in_corpus == True`, `year + W <= obs_year` (`W = 5`, i.e., `year <= 2020`), and `indeg_W >= 5`.
- **Survey suspects (`24` corpus papers)**: regex title match (e.g., *"a survey"*, *"review of"*, *"taxonomy of"*) combined with `outdeg >= 15`. Flagged via `is_survey_suspect` and separated from qualitative Top-N lists while remaining in full ranking/evaluation tables.

Three ranking scales are exported:
1. **`S_seminal`**: `0.5 * A_authority + 0.5 * F_foundation` using global percentiles over the `43,484` eligible corpus papers. Captures cumulative historical standing (retains age bias: `rho(year) = -0.286`).
2. **`S_seminal_cohort`**: `0.5 * A_cohort + 0.5 * F_cohort` using within-cohort `(year × cluster)` percentiles (`98.3%` coverage, `42,726` papers; falls back to `year_only` when cohort size `< 30`, `758` papers). Percentiles are computed inside each cohort, so `rho(year) ≈ +0.001` holds **by construction** (a sanity check, not evidence that age bias was removed) and scores are normalized across subfields. Intended for within-cohort comparison via `cohort_rank_pct`; sorting `S_seminal_cohort` globally is **not** age-neutral (see §4.3).
3. **`S_window`**: `0.5 * A_window + 0.5 * F_window` computed over the fixed first-`W=5`-year post-publication window `(year, year + 5]`, where `A_window = mean(pct(indeg_W), pct(strong_indeg_W))` and `F_window = mean(pct(breadth_W), pct(longevity_W), pct(desc_core_W))` over the `21,972` eligible window papers.

Papers are also categorized into a four-quadrant taxonomy (threshold `0.9` on both `S_seminal` and `S_seminal_cohort`): `foundational_both` (`330`), `classic_by_age` (`406`), `cohort_star` (`289`), and `regular` (`42,459`).

### 1.4 Ground Truth and Evaluation Protocol

#### Three-Tier External Ground Truth (`data/ground_truth/`)
Every row includes a verified `source_url`, with **0 year mismatches** and **0 venue mismatches** against the corpus snapshot:

| Tier | File | Definition | Coverage | Venues & Years | Eligible (Global / Window) |
|---|---|---|---:|---|---:|
| **Tier 1** | `f3_tot_awards.csv` | Test-of-Time (ToT) Award winners | `47` papers (`1` title mismatch*) | ICML, CVPR, NeurIPS, ECCV, ICLR, ICCV (`2010–2016`) | `46 / 46` |
| **Tier 2** | `f3_best_papers.csv` | Best / Outstanding / Student / Honorable Mention papers | `123` papers (`1` title mismatch) | CVPR, NeurIPS, ICLR, ICML, ICCV, ECCV, AAAI (`2014–2021`) | `119 / 92` |
| **Tier 3** | `f3_oral_vs_poster.csv` | Oral / Spotlight (`2,283` positives) vs. Poster (`10,696` negatives) | `12,979` papers (`128` title mismatches) | NeurIPS, CVPR, ICLR, ICCV (`2018–2021`) | `10,062 / 7,569` |

\* For example, an `"Appendix: ..."` title prefix on one matched paper ID. Cross-tier overlaps: `t1 ∩ t2 = 2`, `t1 ∩ t3 = 0`, `t2 ∩ t3 = 42`. Default evaluation keeps all tiers intact (`--no_dedup`); pass `--dedup` to exclude overlaps from lower tiers.

#### Scoring & Statistical Testing
1. **Tier 1 — Test-of-Time (`scripts/eval_gold.py`)**
   - `Recall@100` and `Recall@500` for global rankings (`n/a` for `S_seminal_cohort`).
   - Median & Mean Percentile (`100 = best`; global for global/window scores, within-cohort for `S_seminal_cohort`) with 2,000-resample bootstrap 95% CIs.
2. **Tier 2 — Best Papers (`scripts/eval_gold.py`)**
   - Within-year percentile (`100 = best`; within-cohort for `S_seminal_cohort`), reporting Median & Mean Percentile with bootstrap 95% CIs.
3. **Tier 3 — Oral/Spotlight vs. Poster (`scripts/eval_gold.py`)**
   - Per-`(venue, year)` ROC-AUC across 11 strata with two-sided Mann–Whitney U p-values (Holm & Benjamini–Hochberg FDR adjusted), plus a stratified-bootstrap Pooled AUC (95% CI).
4. **Paired Baseline Comparisons (`scripts/eval_gold_paired.py`)**
   - Compares `S_seminal`, `S_seminal_cohort`, and `S_window` against `indeg`, `pagerank`, and `indeg_W` on the **exact same reference frame** (cohort / year / global) and paper pool.
   - Tiers 1–2: paired per-paper percentile difference (`Δ = F3 - baseline`), win/loss rates, bootstrap 95% CI, two-sided Wilcoxon signed-rank test.
   - Tier 3: joint-resample bootstrap AUC difference (same resampled indices for both scores). Holm-adjusted within each tier.
5. **Intention-to-Treat (ITT) Check (`scripts/eval_gold_extras.py`)**
   - Evaluates Tier 3 on **all** `12,979` matched papers (`9,645` with `year <= 2020` for `S_window`), assigning ineligible/missing F3 scores to bottom rank (`-1e18`) while preserving true baseline values. Guards against selection bias from eligibility filtering.
6. **Blind Edge Audit (`scripts/eval_edge_audit.py`)** — in the reported run the labels come from an LLM judge (see §4.2); the scorer only reads the filled label column, so human labels work the same way.
   - Generates a shuffled, score-free sample of `210` edges (`70 strong / 70 mid / 70 weak`; both abstracts > 200 chars, `avail >= 2`).
   - A judge labels each edge as `uses`/`extends` (positive inheritance), `background`/`compare` (negative), or `unsure` (excluded from rate denominator).
   - Scored via per-tier positive rates with 95% Wilson CIs, two-sided Fisher's exact tests (`strong vs weak`, `strong vs mid`, `mid vs weak`), and optional inter-annotator Cohen's kappa. Unweighted overall P/R/F1 is intentionally omitted due to equal-stratum sampling.

---

## 2. Directory Structure

```text
f3/
├── f3_foundational_ranking.py      # Main entrypoint with CONFIG defaults at top
├── requirements.txt                # Python dependencies
├── README.md                       # This documentation
├── f3/
│   ├── __init__.py
│   ├── config.py                   # Default config, strict CLI parser, logging, stopwords
│   ├── data.py                     # Table loading, alias reconciliation, G_cite & G_flow DAG
│   ├── clustering.py               # SPECTER embeddings, corpus-only KMeans, state I/O, c-TF-IDF
│   ├── metrics.py                  # Authority metrics, s1/s2/s3 edge evidence, Foundation & Window
│   ├── scoring.py                  # S_seminal / cohort / window, age-bias diagnostics, audit export
│   └── pipeline.py                 # End-to-end 11-step orchestration
├── scripts/
│   ├── analyze_clusters.py         # Multi-seed ARI, centroid similarity, naming packet, k-sensitivity
│   ├── eval_gold.py                # 3-tier ground-truth evaluation & attrition funnel
│   ├── eval_gold_paired.py         # Paired F3 vs. baseline significance tests (bootstrap + Wilcoxon)
│   ├── eval_gold_extras.py         # Tier 3 Intention-to-Treat (ITT) evaluation
│   ├── eval_edge_audit.py          # Blind 210-edge audit scorer (Wilson CI, Fisher exact, kappa)
│   └── export_report_tables.py     # Export summary tables (CSV/Markdown) and optional figures
├── data/
│   └── ground_truth/
│       ├── f3_tot_awards.csv
│       ├── f3_best_papers.csv
│       └── f3_oral_vs_poster.csv
└── f3_final/                       # Generated outputs (logs, analyses, report tables)
```

---

## 3. Installation & Reproduction

Run all commands from inside the `f3/` directory using Python 3.11 or 3.12. Python accepts forward slashes on every OS; the blocks below differ only in shell syntax.

| Environment | Activate virtual env | Line continuation | Notes |
|---|---|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` (if blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`) | backtick `` ` `` | use `python` |
| Windows cmd | `.venv\Scripts\activate.bat` | `^` | easiest to put each command on one line |
| Linux / macOS / WSL / Git Bash | `source .venv/bin/activate` | `\` | use `python3` if `python` is not found |
| Google Colab | not needed | none | prefix each command with `!`, one command per line; GPU runtime optional |

GPU is optional. Embedding ~392k texts with SPECTER on CPU is much slower than the authors' RTX 3050 run (~89 min); skip it by reusing a saved state (`--recluster_from` / `--cluster_state`, see Step 1). If `pip` installs a CPU-only PyTorch build and you want GPU, install the CUDA build from pytorch.org first.

**Setup**

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
```bash
# Linux / macOS / WSL / Git Bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Step 1 — Run the F3 Ranking Pipeline
Full run (computes SPECTER embeddings from scratch or reuses `<out_dir>/emb_cache.npz`):

```powershell
# Windows PowerShell
python f3_foundational_ranking.py `
  --papers path/to/papers_final.jsonl `
  --refs path/to/references_final.jsonl `
  --outside path/to/outside_papers.jsonl `
  --out_dir f3_final `
  --k 20 `
  --obs_year 2025 `
  --embed_backend st `
  --st_model allenai-specter
```
```bash
# Linux / macOS / WSL / Git Bash
python3 f3_foundational_ranking.py \
  --papers path/to/papers_final.jsonl \
  --refs path/to/references_final.jsonl \
  --outside path/to/outside_papers.jsonl \
  --out_dir f3_final \
  --k 20 \
  --obs_year 2025 \
  --embed_backend st \
  --st_model allenai-specter
```

To re-run clustering quickly without recomputing SPECTER embeddings, pass `--recluster_from path/to/cluster_state.npz`. Once cluster assignments and manual `final_name` values in `f3_final/f3_clusters.csv` are finalized, re-run with `--cluster_state f3_final/cluster_state.npz --cluster_names f3_final/f3_clusters.csv --keep_existing_audit` to refresh names without overwriting the frozen audit sample.

### Step 2 — Cluster Stability, Naming Packet & k-Sensitivity
```powershell
# Windows PowerShell
python scripts/analyze_clusters.py `
  --scores f3_final/f3_scores.csv `
  --cluster_state f3_final/cluster_state.npz `
  --papers path/to/papers_final.jsonl `
  --out_dir f3_final/cluster_analysis `
  --gold_dir data/ground_truth
```
```bash
# Linux / macOS / WSL / Git Bash
python3 scripts/analyze_clusters.py \
  --scores f3_final/f3_scores.csv \
  --cluster_state f3_final/cluster_state.npz \
  --papers path/to/papers_final.jsonl \
  --out_dir f3_final/cluster_analysis \
  --gold_dir data/ground_truth
```

### Step 3 — Ground-Truth Evaluation & Report Tables
Single-line commands, identical on every platform (use `python3` instead of `python` where needed):

```text
python scripts/eval_gold.py --scores f3_final/f3_scores.csv --gold_dir data/ground_truth --out_dir f3_final/gold_eval --no_dedup
python scripts/eval_gold_paired.py --scores f3_final/f3_scores.csv --gold_dir data/ground_truth --out_dir f3_final/gold_eval_paired
python scripts/eval_gold_extras.py --scores f3_final/f3_scores.csv --gold_dir data/ground_truth --out_dir f3_final/gold_eval_itt
python scripts/export_report_tables.py --scores f3_final/f3_scores.csv --clusters f3_final/f3_clusters.csv --out_dir f3_final/report_tables --plots
```

### Step 4 — Score the Completed Manual Edge Audit
Freeze `f3_final/edge_audit_sample.csv` and `f3_final/edge_audit_key.csv` before labeling. After filling `label_uses_extends_background_compare_unsure`, run:

```powershell
# Windows PowerShell
python scripts/eval_edge_audit.py `
  --sample path/to/edge_audit_sample_filled.csv `
  --key path/to/edge_audit_key.csv `
  --out_json f3_final/audit_results.json
```
```bash
# Linux / macOS / WSL / Git Bash
python3 scripts/eval_edge_audit.py \
  --sample path/to/edge_audit_sample_filled.csv \
  --key path/to/edge_audit_key.csv \
  --out_json f3_final/audit_results.json
```

---

## 4. Summary of Empirical Results (2025 Snapshot)

### 4.1 Ground-Truth & Age-Bias Comparison (Global Eligible Pool, `--no_dedup`)

| Method | `rho(year)` | T1 R@100 / R@500 (`n=46`) | T1 Med Pct [95% CI] | T2 Med Pct [95% CI] (`n=119`*) | T3 Pooled AUC [95% CI] | T3 ITT AUC (`n=12,979`*) |
|---|---:|---|---|---|---|---|
| `indeg` (baseline) | `-0.159` | `0.413 / 0.630` | `99.6 [98.7, 99.8]` | `84.5 [75.8, 88.6]` | `0.583 [0.568, 0.598]` | `0.589` |
| `pagerank` (baseline) | `-0.388` | `0.457 / 0.696` | `99.7 [99.2, 99.9]` | `84.6 [77.7, 87.9]` | `0.585 [0.569, 0.600]` | `0.591` |
| `A_authority` | `-0.047` | `0.435 / 0.522` | `99.3 [96.5, 99.9]` | `81.7 [70.0, 88.0]` | `0.564 [0.549, 0.580]` | — |
| `F_foundation` | `-0.586` | `0.348 / 0.565` | `99.1 [98.3, 99.8]` | `78.5 [70.5, 83.6]` | `0.561 [0.546, 0.576]` | — |
| `S_seminal` | `-0.286` | `0.370 / 0.543` | `99.3 [98.3, 99.8]` | `82.5 [67.8, 88.3]` | `0.567 [0.552, 0.583]` | `0.576` |
| **`S_seminal_cohort`** | `+0.001`‡ | `n/a (cohort)` | `98.8 [98.4, 99.4]`‡ | `82.8 [75.3, 88.9]`‡ | `0.585 [0.569, 0.600]` | `0.587` |
| `S_window` | `+0.108`† | `0.152 / 0.370` | `94.0 [88.6, 97.5]` | `73.9 [66.1, 82.6]` | `0.567 [0.549, 0.584]` | `0.577` |

\* `S_window` is evaluated on its own eligible window pool: T2 `n = 92`, T3 `n = 7,569`, T3 ITT `n = 9,645` (`year <= 2020`).  
† Computed over the `21,972` window-eligible papers (`year <= 2020`).  
‡ `S_seminal_cohort` percentiles are computed within cohorts, whereas the other rows use global (Tier 1) or within-year (Tier 2) percentiles, so these two cells are not directly comparable across rows; use the paired comparisons below. Its `rho(year) ≈ 0` is by construction (see §4.3). On Tier 3 its AUC (`0.585`) ties `pagerank` (`0.585`) and `indeg` (`0.583`).

Key paired comparisons (`Δ = F3 - baseline`, Holm-adjusted within tier):
- **`S_seminal_cohort` is statistically indistinguishable from the strong citation baselines** on Tier 1 (`Δ vs indeg = -0.52 pct-pts`, `p_Holm = 1`; `Δ vs pagerank = +0.21`, `p_Holm = 1`) and Tier 3 (`Δ vs indeg = +0.001 AUC`, `p_Holm = 1`; `Δ vs pagerank = -0.001 AUC`, `p_Holm = 1`; ITT `Δ = -0.002` / `-0.004`), while modestly trailing `indeg` on Tier 2 (`Δ = -1.94 pct-pts`, `p_Holm = 0.034`). Tier 1 has only `n = 46`, so a non-significant difference there is weak evidence of equivalence.
- **`S_seminal` and `S_window` trail `indeg`/`pagerank`** significantly on Tier 3 (`Δ ≈ -0.014` to `-0.019 AUC`, `p_Holm = 0.007`), and `S_window` loses substantial ground on Tier 1 ToT papers (`Δ = -9.93` vs `indeg`, `-3.70` vs `indeg_W`).

### 4.2 Blind LLM-as-Judge Edge Audit (`n = 210`)

The audit was labeled by an **LLM judge** that had no access to `edge_audit_key.csv` (the tier key) before `f3_final/edge_audit_sample_filled.csv` was frozen. These are LLM judgments, not human ground truth, and no inter-annotator agreement (Cohen's kappa) has been measured; spot-checking a human subset is the natural follow-up. Per-tier label distributions:

| Tier | Total | Unsure | Decided | `uses` | `extends` | `compare` | `background` | Positive Rate (`uses + extends`) [95% Wilson CI] | Non-Background (`uses + extends + compare`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`strong`** | `70` | `0` | `70` | `5` (`7.1%`) | **`9` (`12.9%`)** | **`44` (`62.9%`)** | `12` (`17.1%`) | **`20.0%`** `[12.3%, 30.8%]` | **`82.9%`** |
| **`mid`** | `70` | `0` | `70` | `6` (`8.6%`) | `5` (`7.1%`) | `26` (`37.1%`) | `33` (`47.1%`) | `15.7%` `[9.0%, 26.0%]` | `52.9%` |
| **`weak`** | `70` | `2` | `68` | `7` (`10.3%`) | **`0` (`0.0%`)** | `10` (`14.7%`) | `51` (`75.0%`) | `10.3%` `[5.1%, 19.8%]` | `25.0%` |

Two-sided Fisher's exact tests (`f3_final/audit_results.json`):
- **Primary (`uses + extends` vs. `compare + background`)**: `strong vs weak` OR = `2.18`, `p = 0.155`; `strong vs mid` OR = `1.34`, `p = 0.660`; `mid vs weak` OR = `1.62`, `p = 0.450` (consistent monotonic trend, not statistically significant at `α = 0.05` with `n = 70`/tier).
- **Exploratory sub-label insight (post hoc, uncorrected)**: `extends` drops sharply from `12.9%` (`strong`) → `7.1%` (`mid`) → `0.0%` (`weak`, `p = 0.003`), and `non-background` rises from `25.0%` (`weak`) → `52.9%` (`mid`) → `82.9%` (`strong`, OR = `14.5`, `p = 6.3e-12`). These two contrasts, and the `non-background` grouping itself, were chosen after seeing the label distribution and are not corrected for multiple comparisons, so treat them as hypothesis-generating rather than confirmatory. They suggest that `s1`/`s2` appear to capture **same-task methodological siblings** (`compare` = `62.9%` of `strong`), whereas cross-domain utility tools (`uses`, e.g., *Adam, ResNet, CLIP, CIDEr*) often exhibit lower topical/coupling overlap and fall into `mid`/`weak`.

### 4.3 Key Takeaways & Known Limitations
- **Complementary yet competing signals**: `A_authority` and `F_foundation` are only moderately correlated (`Spearman = 0.562`), but inside `F_foundation`, `breadth_disp` is negatively correlated with `desc_core` (`-0.237`) and uncorrelated with `indeg` (`-0.011`). On Tier 2 (Best Papers, within-year percentile), `F_foundation` is weaker than `A_authority` (median `78.5` vs `81.7`), `S_seminal` (`82.5`) is indistinguishable from `A_authority` (overlapping CIs), and `S_seminal_cohort` trails `indeg` by `1.94` pct-pts (`p_Holm = 0.034`). We have not isolated which component or mechanism causes this gap; a per-metric ablation on the `119` Best Paper winners is the natural next test.
- **Cohort normalization: what it does and does not show**: within-cohort percentiles are age-neutral **by construction**, so `rho(year) = +0.001` is a sanity check, not evidence (any cohort-normalized metric, including raw `indeg`, would give `≈ 0`). It surfaces `289` `cohort_star` papers that the global score ranks below the `0.9` threshold, and its Tier 3 pooled AUC is higher than `S_seminal` (`0.585` vs `0.567`, `+0.018`; unpaired point estimates with overlapping 95% CIs, and equal to `pagerank` at `0.585`). Sorting `S_seminal_cohort` **globally** is not age-neutral: `50%` of its top-100 are pre-2015 papers, although papers from 2010–2014 are only `5,095 / 43,484 = 11.7%` of the eligible pool. Discrete ties in `longevity` (capping recent years' maximum percentile) are one possible contributor; this has not been isolated. Use `cohort_rank_pct` for within-cohort comparison.
- **Fixed-window citation inflation**: Rapid ML/AI publication growth causes `S_window` to favor newer papers (`rho(year) = +0.108`; Top-100 median year `2018`, only `1%` pre-2015), penalizing 2010–2016 Test-of-Time classics.
- **Signal coverage & lexical bottleneck**: `outside_papers` lack outgoing reference lists, leaving `s2` unavailable on `52.9%` of `G_flow` edges and `44.24%` of edges with `< 2` signals. The `len >= 6` unigram filter in `s3` excludes iconic 3–5 character acronyms (e.g., *GAN, VAE, Adam, BERT, GPT, CLIP, NeRF, YOLO, GCN, ViT, SAM, LoRA, PPO*), contributing to `s3` being positive on only `1.7%` of all `G_flow` edges.
- **Validation status**: All 20 cluster `final_name` labels (`f3_final/f3_clusters.csv`) and the 210-edge blind LLM-as-judge audit (`edge_audit_sample_filled.csv` -> `audit_results.json`) are populated
