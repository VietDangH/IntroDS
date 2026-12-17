"""Return the three experimental recommendation sets for a free-text topic."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from literature_map.index import Index, file_hash
from literature_map.encoder import Specter
from literature_map.search import _Search
from comparison.legacy import Legacy, CudaPageRank
from comparison.recommend import ordinary, variants, active, SETTINGS, MAX
from comparison.encode import REF_SHA


def recommend(db, engine, topic, final, k=15, ungated=False):
    if not 1 <= k <= MAX:
        raise ValueError(f"Choose 1 to {MAX} papers")
    cfg = replace(SETTINGS, display=k, floor=-1.0 if ungated else SETTINGS.floor)
    s = _Search(db, topic, cfg, None)
    original, old, graph, _ = ordinary(s, engine)
    result = s.run()
    paired = sorted(s.pool, key=s.rank.get)
    if paired != original:
        _, graph, _ = engine.run(paired, s.cos, s.rrf, MAX)
    joint, _ = variants(s, paired, graph, active(s))
    outputs = {
        "OldFinal": s.keys(old[final][:k]),
        "Current": list(result["papers"]),
        "Combined": s.keys(joint["Combined"][:k]),
    }
    keys = set().union(*outputs.values())
    papers = {}
    for i in s.pool.union(original):
        key = db.ids[i]
        if key in keys:
            row = db.paper(i)
            papers[key] = {f: row.get(f) for f in ("title", "year", "conference")}
    assert set(papers) == keys
    return dict(
        topic=topic,
        budget=k,
        old_variant=final,
        screened=len(s.order),
        floor=cfg.floor,
        sets=outputs,
        papers=papers,
        notes=["The lists encode sets. Sequence is not a reading order."] + result["warnings"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("topic")
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--index", type=Path, default=Path("index"))
    p.add_argument("--models", type=Path, default=Path(".models"))
    p.add_argument("--references", type=Path, default=Path("data/references_final.jsonl"))
    p.add_argument("--lock", type=Path, default=Path("comparison/results/lock.json"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--ungated", action="store_true", help="Exploratory run without the primary cosine screen"
    )
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    args = p.parse_args()
    if file_hash(args.references) != REF_SHA:
        p.error("Expected the audited reference snapshot")
    lock = json.loads(args.lock.read_text(encoding="utf8"))
    enc = Specter(args.models, args.device)
    if enc.device == "cuda":
        enc.model.half()
    with Index(args.index, enc) as db:
        graph = Legacy(db, args.references, db.spec["exclusions"])
        if enc.device == "cuda":
            graph.pagerank = CudaPageRank(graph.graph)
        out = recommend(db, graph, args.topic, lock["old_final"], args.k, args.ungated)
        out["device"] = enc.device
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(text)
    else:
        print(text)
