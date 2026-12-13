# IntroDS · Final E6

E6 recommends a short reading list for a research topic. It combines BM25 keyword ranks and MiniLM semantic ranks using reciprocal rank fusion (offset 60). It keeps 750 core papers and scores each by the sum of maximum-scaled retrieval relevance and min–max scaled log citation count. The default output contains 15 papers. Ties use ascending paper ID.

[Research report](final_report.md) · [Open in Colab](https://colab.research.google.com/github/VietDangH/IntroDS/blob/final-e6/Run_in_Colab.ipynb) · [Final configuration](e6/lock.json)

## Project layout

| Path | Purpose |
|---|---|
| `e6/prepare.py` | Build the search index from paper and citation records |
| `e6/index.py` | Pinned encoder, lexical processing and verified index loading |
| `e6/retrieve.py` | BM25, cosine similarity and rank fusion |
| `e6/ranking.py`, `e6/final.py` | Citation scoring, selection and command-line inference |
| `e6/lock.json`, `e6/verify.py` | Original ranking settings and full-index regression check |
| `Run_in_Colab.ipynb` | Drive setup, query and verification |
| `requirements.txt`, `final_report.md` | Dependencies and research findings |
| `archived/` | Local historical implementations, releases, experiments and original reports. Excluded from Git. |

## Run in Colab

Open the notebook and mount Google Drive. For the study index, select a CPU runtime and keep `rebuild` disabled. The notebook copies `MyDrive/IntroDS_3_E6_refinement/service/` to the runtime. It also uses the sibling `model/` folder when available. Edit the topic and run the query cell. For a fresh build, select a T4 GPU, enable `rebuild` and supply the two input files in `MyDrive/s2_data/`. Rebuilt files reside in the temporary Colab runtime.

## Local installation

Use Python 3.11 or later and run commands from the repository root. On Windows PowerShell use the following commands.

```powershell
git clone --single-branch --branch final-e6 https://github.com/VietDangH/IntroDS.git
cd IntroDS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS activate with `source .venv/bin/activate`. The first encoder call downloads the pinned all-MiniLM-L6-v2 model. For offline use, copy the Drive `model/` directory to `mini/` with its revision subdirectory intact.

## Required artifacts

The repository contains code and documentation. Supply **one** of the following local inputs.

1. **Existing study index.** Copy the Drive `service/` folder into the project root. It contains `manifest.json`, `search.sqlite`, `vectors.npy` and `incoming.npy` (about 347 MiB). The loader verifies checksums and accepts the original index builder's metadata. The ranking settings come from the final E6 lock.
2. **Core data.** Place the following UTF-8 JSON Lines files under `data/` and build a new index. For the original study, use the matching files from `MyDrive/s2_data/`.

| File | One record per core paper |
|---|---|
| `papers_final.jsonl` | Unique string `paperId`, nonempty `title`, optional `abstract` and `year` |
| `references_final.jsonl` | Matching `paperId` and a `references` list of distinct target IDs, possibly empty. Omit self-links. |

Only references between core papers contribute to citation counts. To build on CPU, choose a new output directory.

```bash
python -m e6.prepare data service
```

For the original GPU encoding procedure, use `python -m e6.prepare data service --device cuda --batch-size 128` with CUDA-enabled PyTorch. The saved study index is preferable for exact comparisons because embedding precision can vary by device. The code uses pretrained weights and requires no training.

## Query and verify

```bash
python -m e6.final service --topic "Attention Transformer" -k 15
python -m e6.final service --topic "graph neural networks for molecular property prediction" -k 10
python -m e6.verify service
```

The query command returns JSON records with title, year, ID, retrieval rank, core citation count, cosine similarity, relevance, importance and final score. Choose a list length from 1 to the smaller of 750 and the corpus size. The optional `--group` flag adds display labels after ranking.

Verification requires the original 130,855-paper index. It compares the ordered top 15 for “Attention Transformer” with the saved study output and checks the initial rank of *Attention Is All You Need* (699, final rank 11). The [report](final_report.md) documents the benchmark comparisons and limitations. Historical evaluation scripts and intermediate predictions are stored in the local archive.
