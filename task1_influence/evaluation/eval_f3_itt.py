"""Include papers below the citation threshold in the presentation comparison."""
import os

import numpy as np
import pandas as pd

from task1_influence.evaluation.eval_f3_paired import paired_auc
from task1_influence.evaluation.eval_f3_ground_truth import ACCEPTED_TIERS, POSITIVE_TIERS, fast_auc, evaluation_parser


def pooled_auc(j, col, ids):
    d = j[j.paperId.isin(ids)].dropna(subset=[col])
    num = den = 0.0
    for _, x in d.groupby(["venue", "year"]):
        y = x.is_pos.to_numpy(int)
        if y.sum() > 0 and (1 - y).sum() > 0:
            w = y.sum() * (len(y) - y.sum())
            num += w * fast_auc(x[col].to_numpy(float)[y == 1], x[col].to_numpy(float)[y == 0])
            den += w
    return num / den if den else np.nan


def section_itt(df, t3, n_boot, seed, last_year=2020):
    ib = "indeg_W" if "indeg_W" in df.columns else "indeg"
    cols = ["paperId", "S_seminal", "S_seminal_cohort", "S_window", "indeg", "pagerank"] + (["indeg_W"] if ib == "indeg_W" else [])
    j = t3.merge(df[cols], left_on="paper_id", right_on="paperId", how="inner")
    for c in ("S_seminal", "S_seminal_cohort", "S_window"):
        j[c] = j[c].fillna(-1e18)                      # thieu bang chung -> xep cuoi
    ids = {"global": set(j.paperId), "window": set(j.paperId[j.year <= last_year])}
    pairs = [("S_seminal_cohort", "indeg", "global"), ("S_seminal_cohort", "pagerank", "global"),
             ("S_seminal", "indeg", "global"), ("S_seminal", "pagerank", "global"),
             ("S_window", ib, "window"), ("S_window", "pagerank", "window")]
    rows = [dict(score=c, pool=pl, n=len(ids[pl]), pooled_AUC=pooled_auc(j, c, ids[pl]))
            for c, pl in [("S_seminal_cohort", "global"), ("S_seminal", "global"), ("indeg", "global"), ("pagerank", "global"),
                          ("S_window", "window"), (ib, "window"), ("indeg", "window"), ("pagerank", "window")]]
    A = pd.DataFrame(rows)
    D = pd.DataFrame(paired_auc(j, ids, n_boot, seed, pairs),
                     columns=["f3", "baseline", "n", "delta", "lo", "hi", "p"])
    return A, D


def main(argv=None):
    parser = evaluation_parser("Rank ineligible papers last in the presentation test", "gold_eval_itt", 1000)
    parser.add_argument("--last_year", type=int, default=2020, help="Last year with a full window")
    args = parser.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    scores = pd.read_csv(args.scores, dtype={"paperId": str})
    labels = pd.read_csv(os.path.join(args.gold_dir, "f3_oral_vs_poster.csv"), dtype={"paper_id": str})
    labels = labels[labels.tier.isin(ACCEPTED_TIERS)].copy()
    labels["is_pos"] = labels.tier.isin(POSITIVE_TIERS).astype(int)
    absolute, delta = section_itt(scores, labels, args.n_boot, args.seed, args.last_year)
    for table, filename in [(absolute, "itt_auc.csv"), (delta, "itt_delta.csv")]:
        table.to_csv(os.path.join(args.out_dir, filename), index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
