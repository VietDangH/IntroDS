"""Exploratory, after test review. Rerun all three complete policies without the cosine gate."""

from dataclasses import replace
import sys
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from literature_map.encoder import Specter
from literature_map.index import Index
from comparison import recommend
from comparison.legacy import Legacy, CudaPageRank
from comparison.run import read, save, checkpoint, score_phase
from comparison.analyze import load_rows, main


def sensitivity(root):
    run = root / "run1"
    lock = read(run / "lock.json")
    assert read(run / "complete.json")["stamp"] == lock["stamp"]
    folder = run / "ungated"
    folder.mkdir(exist_ok=True)
    save(folder / "lock.json", lock)
    split = read(root / "split.json")
    queries = {i: r for i, r in split.items() if r["split"] == "test"}
    recommend.SETTINGS = replace(recommend.SETTINGS, floor=-1.0)
    with np.load(root / "queries.npz") as q:
        vectors = dict(zip(q["texts"].tolist(), q["matrix"]))
    enc = SimpleNamespace(query=vectors.__getitem__, width=768, signature=Specter.signature)
    records = {}
    t = perf_counter()
    with Index("index", enc) as db:
        engine = Legacy(db, Path("data/references_final.jsonl"), db.spec["exclusions"])
        engine.pagerank = CudaPageRank(engine.graph)
        for j, (key, r) in enumerate(queries.items(), 1):
            records[key] = checkpoint(
                "test", key, r, db, engine, folder, lock["old_final"], "ungated-v1-" + lock["stamp"]
            )
            if j == 1 or j % 5 == 0:
                print(j, round(perf_counter() - t, 1))
    panels = score_phase(root, folder, "test", split, records)
    primary = load_rows(run / "test.jsonl")
    for a, b in [("OldFinal", "OpenOld"), ("FixedCombined", "OpenCombined"), ("E1", "Hybrid")]:
        for key in records:
            assert panels[15, a][key]["ids"] == primary[15, b][key]["ids"]
    sys.argv = ["analyze", str(folder)]
    main()
    print("ungated complete")


if __name__ == "__main__":
    sensitivity(Path(sys.argv[1]))
