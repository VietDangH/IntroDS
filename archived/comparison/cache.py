"""Read-only audit and optional cross-representation diversity diagnostic."""

import json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from research_roadmap.configuration import FrameworkConfig
from research_roadmap.retrieval import RetrievalIndex
from comparison.encode import DATA, save
from literature_map.index import file_hash, rows


def check(cache, root):
    cfg = FrameworkConfig.legacy_h1()
    r = cfg.retrieval
    r.model_name = "Qwen/Qwen3-Embedding-0.6B"
    r.revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    r.batch_size = 8
    papers = pd.DataFrame(
        [
            dict(paper_id=i, title=d["title"], abstract=d["abstract"])
            for i, d in rows(DATA / "papers_final.jsonl")
        ]
    )
    with TemporaryDirectory() as tmp:
        retrieval = RetrievalIndex(papers, tmp, config=r, seed=cfg.seed)
        retrieval.prepare_texts()
        calculated = retrieval.cache_path.name
        ids = json.loads((cache / "paper_ids.json").read_text())
        x = np.load(cache / "embeddings.npy", mmap_mode="r")
        meta = dict(
            expected=calculated,
            found=cache.name,
            full_key=retrieval.cache_key,
            shape=x.shape,
            match=ids == retrieval.paper_ids.tolist(),
            norm_error=float(abs(np.linalg.norm(x, axis=1) - 1).max()),
            manifest=(cache / "embeddings_manifest.json").is_file(),
            sha=file_hash(cache / "embeddings.npy"),
        )
        print(meta)
        save(root / "cache_audit.json", meta)


def sensitivity(cache, root):
    from comparison.analyze import load_rows

    info = json.loads((root / "cache_audit.json").read_text())
    if not (
        info["match"]
        and info["norm_error"] < 1e-4
        and info["found"] == info["expected"]
        and info["sha"] == file_hash(cache / "embeddings.npy")
    ):
        raise ValueError("No verified ID, feature key and unit-vector match")
    ids = {i: k for k, i in enumerate(json.loads((cache / "paper_ids.json").read_text()))}
    x = np.load(cache / "embeddings.npy", mmap_mode="r")
    panels = load_rows(root / "run1/test.jsonl")
    checks = []
    for (k, m), panel in panels.items():
        if k != 15:
            continue
        for q, row in panel.items():
            mat = x[[ids[i] for i in row["ids"]]].astype(float)
            n = len(mat)
            if n >= 2:
                checks.append(
                    dict(
                        method=m,
                        qid=q,
                        family=row["family"],
                        distance=float(1 - (mat @ mat.T)[np.triu_indices(n, 1)].mean()),
                    )
                )
    pd.DataFrame(checks).to_csv(root / "run1/cache_diversity.csv", index=False)


if __name__ == "__main__":
    task, cache, root = sys.argv[1:]
    {"check": check, "sensitivity": sensitivity}[task](Path(cache), Path(root))
