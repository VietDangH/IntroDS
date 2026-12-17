# Topic-conditioned representative scientific paper recommendation

**Use one final E6 configuration.** Retrieve 75 core papers by equal BM25 and MiniLM reciprocal rank fusion. Within those 75, add min–max relevance to twice the min–max log of one plus incoming core citations. Return the 15 highest scores. The implementation needs no graph walks, clustering, year quotas, model training or paid API at query time.

| Evidence at 15 | Original E6 | Ungated E6 | Final |
|---|---:|---:|---:|
| Transfer, 55 linked families | 0.548 | 1.318 | **1.636** |
| Stricter transfer, 24 linked families | 0.292 | 0.917 | **0.958** |
| Earlier panel, exploratory | 1.037 | 1.582 | **1.989** |
| Median cached ranking, ms | 188.1 | 286.9 | **82.5** |

The quality metric counts different survey directions represented by different known papers. It is a proxy based on partial reference lists. The strict improvement over original E6 was +0.667 [0.333, 1.042]. Against the ungated comparator it was +0.042 [−0.208, 0.292]. Much of the gain comes from allowing more candidates. Evidence for further improvement on unrelated topics is weak. Citation weighting strongly disfavors uncited papers. A post-lock check favored 200 on some panels. The study retains its original development choice and reports the interaction.

## Research reports

1. [Original method and bottlenecks](reports/01_audit.md)
2. [Design, public reference evidence and control of leakage](reports/02_design.md)
3. [Development, individual and joint ablations](reports/03_development.md)
4. [Mathematics, algorithms and final implementation](reports/04_final.md)
5. [Comparisons, uncertainty, sensitivity and failure cases](reports/05_evaluation.md)
6. [Measured costs, complexity, novelty and conclusions](reports/06_compute_and_conclusions.md)

[Final code](final.py) · [Colab notebook](Run_in_Colab.ipynb) · [Example result](results/example.json) · [Configuration lock](results/lock.json) · [Metrics](results/summary.csv) · [Intervals](results/paired.csv) · [Original comparison](../comparison/README.md)

## Use in Colab

Open **refine/Run_in_Colab.ipynb** in Colab. Run the first three code cells for a CPU query. The notebook reads **MyDrive/IntroDS_3_E6_refinement**. It checks the release ZIP, copies the model and compact index to temporary storage, verifies saved results, and displays the selected papers with both score components. The last cell is optional. To repeat the study, start a T4 session and set replicate to true. Set rebuild to true only to regenerate the new embeddings. Each replay uses a separate directory.

## Local use

Extract the ZIP, then work from its root. Use Python 3.11+ and a compatible PyTorch installation. The full research stack uses the versions in [the environment record](../comparison/results/environment.json). In PowerShell with an activated Python environment, install the dependencies and check results without accessing Drive or any live model.

~~~powershell
python -m pip install -r requirements.txt pandas==2.2.3 scipy==1.16.3 scikit-learn==1.6.1
$env:PYTHONPATH=".;OldMethod"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
python -m refine.verify
python -m unittest discover
~~~

For inference copy **service/** from the refinement Drive directory to the working directory and **model/** to **mini/**. Keep the model's nested revision directory. Without local weights Transformers can fetch the pinned public revision. A single command loads and verifies the index. For repeated use keep the objects open as shown below.

~~~powershell
python -m refine.final service --topic "positional embeddings" -k 15
~~~

~~~python
from contextlib import closing
from pathlib import Path
from refine.final import Recommender, encoder
encode = encoder("cpu")
with closing(Recommender(Path("service"))) as db:
    topic = "positional embeddings in transformers"
    papers = db.rank(topic, encode(topic), 15)
~~~

Rebuild the compact index from the existing Drive vectors and lexical cache with the following command, substituting the two directories. The second positional path after --prepare is the refinement root containing mini/manifest.json. The original lexical database and assembled equivalent are accepted by exact digest. Use a new destination.

~~~text
python -m refine.final new-service --prepare REFINEMENT_ROOT --lexical PREVIOUS_ROOT/lexical.sqlite
~~~

## Experiment provenance

* MyDrive/s2_data holds papers_final.jsonl and references_final.jsonl. The [original comparison](../comparison/README.md) documents how to regenerate the frozen split, public Zhu evidence, lexical database and SPECTER2 vectors. These are reused from MyDrive/IntroDS_3_comparison_20261213. The earlier code and results ship unchanged inside the new ZIP.
* MyDrive/IntroDS_3_E6_refinement holds MiniLM blocks in mini/, local weights in model/, cached query vectors, benchmark projections, feature checkpoints, evaluation records, compact service files and release archives. These data-heavy artifacts are separate from the portable code and results ZIP. The assembled index manifest was identical. The assembly helper refreshed the previous run's elapsed field during this study. The original metadata was restored byte for byte from the preserved archive. The new timing is in the refinement directory. [Replay](replay.py) stages assembly separately.
* Run **python -m refine.replay /content/drive/MyDrive NEW_DIRECTORY** on Colab/Linux from a fresh extraction with the environment in the notebook. The workflow stages the corpus, fetches the digest-checked Zhang file, reuses vector blocks, computes projections, locks development, runs both evaluation panels, benchmarks and checks results. [Rebuild](features.py) uses an optional --rebuild flag on the replay command. Exact replay depends on compatible cached vectors and original file bytes. A changed upstream file fails closed.
* [Protocol](protocol.json), [decision rules](plan.md), [driver](study.py) and [evaluation](evaluate.py) preserve the original fingerprints. The [verifier](verify.py) recomputes aggregation and intervals, checks the selection decisions, compares the two historical E6 controls with all original 15-paper lists, and validates diagnostic summaries. It does not rederive judgments or rescore raw text offline. Full replay uses the Drive inputs. Extract the original bytes without line-ending conversion.
* [Exposure](results/exposure.json) and [additional sensitivity](results/sensitivity.csv) are post-lock diagnostics. The elapsed values in per-topic evaluation logs include shared work. Use [timing.json](results/timing.json) for the separate sequential benchmark. Generated files use case-sensitive string IDs, including dotted numeric-looking survey IDs. Load key and family as strings when reading CSV.
