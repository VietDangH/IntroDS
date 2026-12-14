"""Independent PageRank and indegree check on the shared, unmerged core through 2025."""
import argparse
from array import array
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from e6.index import rows
from f3.utils.graph_utils import compute_pagerank_csr


def compare(raw, gold, cutoff=2025):
    years = {k: r["year"] for k, r in rows(raw / "papers_final.jsonl") if r["year"] <= cutoff}
    ids = sorted(years)
    pos = {key: i for i, key in enumerate(ids)}
    source, target = array("I"), array("I")
    for key, row in rows(raw / "references_final.jsonl"):
        if key not in pos:
            continue
        for ref in row["references"]:
            if ref in pos and key != ref:
                source.append(pos[key])
                target.append(pos[ref])
    n = len(ids)
    A = csr_matrix((np.ones(len(source), dtype=np.float64),
                    (np.asarray(source), np.asarray(target))), shape=(n, n))
    counts = np.asarray(A.sum(axis=0)).ravel()
    years_array = np.array([years[i] for i in ids])
    eligible = np.flatnonzero((years_array <= cutoff - 2) & (counts >= 5))
    with gold.open(encoding="utf-8-sig") as handle:
        winners = {row["paper_id"] for row in csv.DictReader(handle)}
    visible = {ids[i] for i in eligible}
    result = dict(cutoff=cutoff, nodes=n, edges=int(A.nnz), eligible=len(eligible),
                  award_ids=len(winners), award_ids_in_snapshot=len(winners.intersection(pos)),
                  eligible_awards=len(winners & visible))
    for name, scores in [("citations", counts), ("pagerank", compute_pagerank_csr(A))]:
        order = eligible[np.argsort(-scores[eligible], kind="stable")]
        result[name] = {"year_rho": round(float(spearmanr(years_array[eligible], scores[eligible]).statistic), 5),
                        **{f"hits_at_{k}": len(winners & {ids[i] for i in order[:k]}) for k in (100, 500)}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=Path("data/raw"), type=Path)
    parser.add_argument("--gold", default=Path("data/ground_truth/f3_tot_awards.csv"), type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.raw, args.gold), indent=2))
