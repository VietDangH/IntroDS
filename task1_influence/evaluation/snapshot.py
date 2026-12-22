"""Check the influence graph and award rankings without fitting a text model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from task1_influence.config import parse_args
from task1_influence.data import build_g_flow, load_data
from task1_influence.metrics import pagerank


def compare(raw, gold, cutoff=2025):
    args = parse_args(["--papers", str(raw / "papers_final.jsonl"),
                       "--refs", str(raw / "references_final.jsonl"),
                       "--outside", str(raw / "outside_papers.jsonl"),
                       "--obs_year", str(cutoff)])
    nodes, c, d = load_data(args)
    n = len(nodes)
    ids = nodes.paperId.to_numpy()
    years = nodes.year.to_numpy(dtype=float)
    core = nodes.in_corpus.to_numpy()
    matched = len(c)
    keep = ~(years[c] > cutoff) & ~(years[d] > cutoff)
    c, d = c[keep], d[keep]
    graph = csr_matrix((np.ones(len(c)), (c, d)), shape=(n, n))
    cf, df, stats = build_g_flow(c, d, years, n)
    gap = years[cf] - years[df]
    window_count = np.bincount(df[(gap >= 1) & (gap <= args.window)], minlength=n)
    window = core & (years <= cutoff - args.window) & (window_count >= args.min_citers)
    counts = np.bincount(d, minlength=n)
    eligible = np.flatnonzero(core & (years <= cutoff - args.min_age) & (counts >= args.min_citers))
    with gold.open(encoding="utf-8-sig") as handle:
        winners = {row["paper_id"] for row in csv.DictReader(handle)}
    result = dict(cutoff=cutoff, nodes=n, matched=matched, excluded_after_cutoff=matched-len(c),
                  **stats, eligible=len(eligible), window=int(window.sum()),
                  award_ids=len(winners), eligible_awards=len(winners.intersection(ids[eligible])))
    for name, scores in [("citations", counts), ("pagerank", pagerank(graph))]:
        order = eligible[np.lexsort((ids[eligible], -scores[eligible]))]
        result[name] = {
            "year_rho": round(float(spearmanr(years[eligible], scores[eligible]).statistic), 5),
            **{f"hits_at_{k}": len(winners.intersection(ids[order[:k]])) for k in (100, 500)}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--gold", type=Path, default=Path("data/ground_truth/f3_tot_awards.csv"))
    parser.add_argument("--check", action="store_true", help="Compare against the report data")
    args = parser.parse_args()
    actual = compare(args.raw, args.gold)
    print(json.dumps(actual, indent=2))
    if args.check:
        expected = json.loads(Path("data/results/snapshot_check.json").read_text(encoding="utf8"))
        if actual != expected:
            parser.error("The current graph or the award counts differ from the report.")
