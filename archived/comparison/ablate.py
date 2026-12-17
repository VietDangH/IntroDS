"""Post-lock mechanism diagnostics for E6. No feedback to the main run."""

from pathlib import Path
from types import SimpleNamespace
import json, sys
import numpy as np
from comparison.run import read, save, score_phase
from comparison.legacy import Legacy, CudaPageRank
from comparison.recommend import _Search, SETTINGS, K
from literature_map.encoder import Specter
from literature_map.index import Index
from research_roadmap.selection import greedy_coverage, normalize_nonnegative


def extra(db, engine, r):
    state = _Search(db, r["query"], SETTINGS, None)
    pool = state.order[: SETTINGS.budget]
    normal, g, _ = engine.run(pool, state.cos, state.rrf, K)
    tests = [
        "E6",
        "NoYear",
        "NoCluster",
        "NoFacets",
        "NoImportance",
        "Popularity",
        "Shuffled",
        "YearOnly",
    ]
    if not pool:
        return {m: [] for m in tests}, set()
    ids = state.keys(pool)
    cov, w = engine.coverage, engine.weights
    nodes = engine.nodes[pool]
    year = engine.years[nodes]
    n_year = len(set(year[np.isfinite(year)]))
    boundary = len(w) - n_year
    assert 0 < boundary <= 5 and np.allclose(cov[:, :boundary].sum(1), 1)
    rel = normalize_nonnegative(state.rrf[pool] / max(state.rrf[pool]))
    pop = normalize_nonnegative(engine.incoming[nodes])
    yc = normalize_nonnegative(np.where(engine.incoming[nodes] > 0, engine.cohort[nodes], np.nan))
    shuffled = np.random.default_rng(20261213).permutation(g)
    indices = np.arange(len(w))
    records = {}
    for m in tests:
        importance = {
            "NoImportance": np.zeros_like(g),
            "Popularity": pop,
            "Shuffled": shuffled,
            "YearOnly": yc,
        }.get(m, g)
        weights = {
            "NoCluster": w * (indices >= boundary),
            "NoYear": w * (indices < boundary),
            "NoFacets": w * 0,
        }.get(m, w)
        positions = greedy_coverage(rel + importance, cov, weights, K, ids)[0]
        records[m] = [ids[j] for j in positions]
    assert records["E6"] == state.keys(normal["E6"]) and records["NoImportance"] == state.keys(
        normal["E5"]
    )
    return records, set(state.keys(state.order))


def run(root):
    run = root / "run1"
    assert read(run / "lock.json")["old_final"] == "E6"
    split = read(root / "split.json")
    with np.load(root / "queries.npz") as q:
        vectors = dict(zip(q["texts"].tolist(), q["matrix"]))
    enc = SimpleNamespace(query=vectors.__getitem__, width=768, signature=Specter.signature)
    dest = run / "mechanisms"
    dest.mkdir(exist_ok=True)
    labels = read(root / "test_gold.json")
    with Index("index", enc) as db:
        engine = Legacy(db, Path("data/references_final.jsonl"), db.spec["exclusions"])
        engine.pagerank = CudaPageRank(engine.graph)
        for j, (qid, gold) in enumerate(labels.items()):
            out = dest / (qid + ".json")
            if out.exists():
                continue
            picks, screen = extra(db, engine, split[qid])
            save(out, dict(sets=picks, screen_hits=len(set(gold) & screen)))
            if j % 10 == 0:
                print("diagnostics", j + 1)
    from comparison.analyze import load_rows
    import csv
    from comparison.metrics import score

    panel = load_rows(run / "test.jsonl")
    with (run / "mechanisms.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["qid", "family", "eligible", "screen_hits", "method", "matched", "hits", "changed", "ids"]
        )
        for qid, gold in labels.items():
            data = read(dest / (qid + ".json"))
            full = data["sets"]["E6"]
            assert full == panel[K, "OldFinal"][qid]["ids"]
            for m, ids in data["sets"].items():
                s = score(ids, gold, K)
                writer.writerow(
                    [
                        qid,
                        split[qid]["family"],
                        len(gold),
                        data["screen_hits"],
                        m,
                        s["matched"],
                        s["hits"],
                        int(set(ids) != set(full)),
                        " ".join(ids),
                    ]
                )
    print("diagnostics complete")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
