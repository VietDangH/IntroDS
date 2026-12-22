"""Score already linked paper-to-path assignments and ranked IDs. See task3_reading_lists/README.md."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import networkx as nx
import numpy as np


def metrics(ranked, pool, paths, k=15):
    """Use distinct paper/path pairs for matches and all touched paths for breadth."""
    if k < 1 or len(ranked) != len(set(ranked)) or len(pool) != len(set(pool)):
        raise ValueError("Use positive k and unique ranked and candidate IDs")
    if not set(ranked).issubset(pool):
        raise ValueError("Ranked papers must be in the candidate pool")
    if not paths or any(not isinstance(v, list) or not v for v in paths.values()):
        raise ValueError("One linked query with nonempty path lists is required")
    hits = set(ranked[:k]).intersection(paths)
    directions = {d for ds in paths.values() for d in ds}
    touched = {d for p in hits for d in paths[p]}
    graph = nx.Graph()
    left = {(0, p) for p in hits}
    graph.add_edges_from(((0, p), (1, d)) for p in hits for d in paths[p])
    match = nx.bipartite.maximum_matching(graph, top_nodes=left)
    return {"matches": len(match) // 2, "hits": len(hits),
            "recall": len(hits) / len(paths), "breadth": len(touched) / len(directions),
            "pool_recall": len(set(pool).intersection(paths)) / len(paths)}


def evaluate(rows, k=15):
    families = defaultdict(list)
    seen = set()
    for row in rows:
        q = row["query_id"]
        if q in seen:
            raise ValueError(f"Repeated query {q}")
        seen.add(q)
        if row["paths"]:
            families[row["family"]].append(metrics(row["ranked"], row["pool"], row["paths"], k))
    if not families:
        raise ValueError("No linked queries")
    by_family = {f: {key: float(np.mean([m[key] for m in ms])) for key in ms[0]}
                 for f, ms in sorted(families.items())}
    means = {key: float(np.mean([m[key] for m in by_family.values()]))
             for key in next(iter(by_family.values()))}
    return {"queries": len(seen), "linked": sum(map(len, families.values())),
            "families": len(families), "metrics": means, "by_family": by_family}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("-k", type=int, default=15)
    args = parser.parse_args(argv)
    with args.judgments.open(encoding="utf8") as stream:
        print(json.dumps(evaluate((json.loads(s) for s in stream if s.strip()), args.k), indent=2))


if __name__ == "__main__":
    main()
