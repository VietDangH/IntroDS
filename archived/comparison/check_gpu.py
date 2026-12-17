"""Hardware parity check on the full graph with deterministic synthetic scores, no judgments."""

import sqlite3
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from comparison.legacy import Legacy, CudaPageRank, personalized_pagerank
from comparison.encode import save


def check(target):
    db = sqlite3.connect("lexical.tmp")
    ids = tuple(k for k, in db.execute("select id from papers order by id"))
    obj = Legacy(
        SimpleNamespace(db=db, ids=ids, matrix=np.random.default_rng(42).standard_normal((200, 768))),
        Path("data/references_final.jsonl"),
        set(),
    )
    x = np.arange(len(ids), dtype=float) / len(ids)
    pool = list(range(200))
    observations = []
    for mode in ["cpu", "cuda", "cuda"]:
        if mode == "cuda" and len(observations) == 1:
            obj.pagerank = CudaPageRank(obj.graph)
        seeds = np.zeros(obj.graph.shape[0])
        seeds[pool] = 1 - x[pool]
        start = perf_counter()
        raw, info = obj.pagerank(obj.graph, seeds, 0.85, 1e-8, 200)
        elapsed = perf_counter() - start
        picks, bonus, times = obj.run(pool, x, 1 - x, 30)
        if mode == "cpu":
            ref = raw
            baseline = (picks, bonus, info["iterations"])
        obs = dict(
            device=mode,
            seconds=elapsed,
            graph_seconds=times["graph"],
            iterations=info["iterations"],
            max_abs=float(abs(raw - ref).max()),
            bonus_max_abs=float(abs(bonus - baseline[1]).max()),
            same=picks == baseline[0],
        )
        print(obs)
        assert (
            obs["same"]
            and obs["max_abs"] < 1e-12
            and obs["bonus_max_abs"] < 1e-10
            and info["iterations"] == baseline[2]
        )
        observations.append(obs)
    save(target / "gpu_check.json", observations)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
