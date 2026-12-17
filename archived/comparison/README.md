# Which papers best represent a topic?

**Research decision · 13 December 2026** — Keep E6 as OldMethod-Final. It recovered more distinct documented directions than either the current method or the combined proposal under the common screen. The larger opportunity is improving candidate access. The screen excluded 786 of the 976 held-out reference instances before selection. There is insufficient evidence to adopt the combined method, require paired renewal for recommendation, or claim that a full PageRank composite is essential.

[Open the offline results viewer](results.html) · [Read the primary analysis](reports/07_results.md) · [See the same comparison with complete lists](reports/09_followup.md) · [Open the Colab notebook](Compare_in_Colab.ipynb)

## Answer in numbers

The systems draw only from **130,855 core papers** in the audited Drive snapshot. The study repurposes public [TaxoBench-CS survey diagrams](https://github.com/zhukun1020/TaxoBench-CS) as partial evidence of paper selection and direction coverage. In a list of at most 15 papers, how many different survey directions can each be represented by a different recommended paper? We use the maximum possible matching count. Equal weighting across families stops a prolific topic from dominating the result. The 67 held-out surveys include 65 with matched core evidence, in 59 evaluable families.

| Recommendation system | Primary matches | Known papers | Full-list matches without gate | Full-list known papers |
|---|---:|---:|---:|---:|
| OldMethod-Final · E6 | **1.037** | **1.172** | **1.582** | **1.777** |
| Current | 0.740 | 0.859 | 0.805 | 0.856 |
| Combined | 0.867 | 0.986 | 1.266 | 1.384 |

Under the common 0.80 screen, E6 exceeded Current by 0.297 matches and Combined by 0.169. These intervals exclude zero on the primary panel and include zero after excluding shared evidence. Most families tied. Plain unrestricted hybrid retrieval achieved 1.025 matches and filled all slots. The main methods underfilled 31 of 67 lists. E6 without the screen was a prespecified ordinary-pool control. The full three-system follow-up after seeing underfill is exploratory. No choice was retuned on those results.

**Recommended next experiment.** Freeze candidate access before looking at another evaluation set. Compare always retrieving 200 with a minimum-depth fallback and a development-calibrated abstention policy. Compare E6 against fused relevance, relevance plus year-normalized indegree and the same graph term with no facets. Use independent, non-overlapping survey families or public reviewed reading lists. Match candidate and display budgets. Record known-paper recovery, distinct representatives, judged coverage and latency. Keep the map as an optional explanation interface until independent work establishes whether it helps readers.

This study measures partial agreement with survey authors. An unlisted recommendation is unjudged. No new human ratings, novel scientific priority, comprehensive relevance or effect on learning is claimed. Prior example topics were assigned to development. Pretraining exposure, survey selection bias, shared paper IDs, aliases, future citations and post-survey publications remain limitations.

## Documents and evidence

| Question | Document |
|---|---|
| What was present in the historical package, and how do E1–E6 differ? | [OldMethod review](reports/01_old_review.md) |
| Which parts of the current proposal are implemented? | [Current method review](reports/02_current_review.md) |
| Which choices were fixed, and how was test selection prevented? | [Frozen protocol](reports/03_protocol.md) · [Settings](protocol.json) |
| How do papers, overlapping paths and families become evidence? | [Scoring and split](reports/04_measurement.md) |
| Why test an integration and how does it work? | [Architecture, equations and controls](reports/05_integration.md) |
| How was E6 selected from eight candidates? | [Development evidence](reports/06_old_final.md) · [Lock](results/lock.json) |
| What worked, failed and changed under ablation? | [Primary results](reports/07_results.md) · [Concrete cases](reports/08_cases.md) |
| What if the shared screen is removed? | [Exploratory follow-up](reports/09_followup.md) |
| What did the run cost? | [Compute and verification](reports/10_resources.md) |

Machine-readable files include [summary.csv](results/summary.csv), [paired intervals](results/contrasts.csv), [development](results/dev.jsonl), [held-out predictions](results/test.jsonl), [E6 component checks](results/mechanisms.csv), [follow-up tables](results/ungated/summary.csv) and example recommendations for [positional embeddings](results/sample_query.json) with and [without the gate](results/ungated/sample_query.json). Lists encode sets. The order is not a recommendation to read papers sequentially.

## Work with the delivered files

Extract **paper_comparison.zip**. Open **comparison/results.html** in a browser. The page is self-contained. The comparison code imports the preserved **OldMethod/research_roadmap** and **literature_map** trees. The original README and literature-map Colab notebook describe the earlier software. Use **comparison/Compare_in_Colab.ipynb** for this experiment.

**Colab, GPU.** Upload the comparison notebook and run it in a fresh T4 session. Select the ZIP when prompted. The project code runs from local runtime storage. The notebook reads **MyDrive/s2_data/papers_final.jsonl** and **references_final.jsonl**, downloads the [pinned public annotations](https://raw.githubusercontent.com/zhukun1020/TaxoBench-CS/main/data/ground_new.zip), checks inputs and writes only to a separate experiment folder on Drive. It installs the adapter dependencies in a runtime-local folder. It reuses existing model-compatible document blocks, lexical tables, query vectors and completed results. A fresh reproduction requires a different Drive experiment directory. The recorded versions are in [environment.json](results/environment.json). The original training-free SPECTER2 adapters are loaded from pinned revisions.

The persistent folder is **MyDrive/IntroDS_3_comparison_20261213**. Its **embeddings/** directory holds per-block SHA-256 values and 32 vector blocks. **run1/dev_checkpoints/** and **run1/test_checkpoints/** contain one prediction checkpoint per topic. The lock precedes test prediction. **run1/ungated/** stores the exploratory pass separately. The two source tables and old embedding cache were only read. Model weights, private corpus files, full index and public-source archives are intentionally outside the portable ZIP.

A disconnected session can resume by reopening the notebook with the same folder. The lexical stage requires fresh local scratch space if interrupted. The main runner refuses mismatched code during checkpoint resume. To remeasure the same protocol use a new name. The supplementary scripts target run1. Change the root to obtain an independent rebuild. A repeat on the same test data cannot become a new independent evaluation.

**Local checks.** With Python 3.11+ and NumPy, SciPy, pandas, scikit-learn and regex available, run these PowerShell commands from the extracted root. The model and network are unnecessary for the checks. To install all dependencies in a fresh environment use the original requirements plus the additions below.

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt scipy pandas scikit-learn
$env:PYTHONPATH = ".;OldMethod"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m unittest discover
& $py -m comparison.verify
~~~

Rebuild derived files from the saved per-query results in a working copy with the following commands. The packaged checksums describe the original files and can change on regeneration across systems.

~~~powershell
& $py -m comparison.analyze comparison/results
& $py -m comparison.diagnostics comparison/results
& $py -m comparison.analyze comparison/results/ungated
& $py -m comparison.diagnostics comparison/results/ungated
& $py -m comparison.dashboard
~~~

**Recommend a new set.** Use the notebook's query cell after assembly. With model files in .models, the assembled index under index/ and the audited reference file under data/, the equivalent command is below. The optional flag removes the cosine cutoff. The program accepts 1–30 slots, returns all three sets and joins their titles, years and venues by ID. It reads the development winner from the saved lock. New queries require no survey annotations.

~~~powershell
& $py -m comparison.query "positional embeddings" --k 15 --out reading_set.json
& $py -m comparison.query "positional embeddings" --k 15 --ungated --out reading_set_open.json
~~~

## Data conventions

Use the source survey ID as qid, an opaque core ID for every recommendation, and family for paired analysis. The main prediction files store one row per survey, method and output size. The key outside_dev holds the cross-split purge in both files, which means excluding test IDs on development and development IDs on test. CSV view names identify the direction explicitly. The term primary within the ungated directory denotes the unpurged evidence view of that exploratory run. The original primary comparison stays in the parent directory.

The public survey resource is research-only. Use the [authors' paper](https://aclanthology.org/2025.emnlp-main.788/) and repository for provenance. Raw trees and bibliographies are not redistributed here. The source-ID checks and prepared queries are included to support reproducibility.
