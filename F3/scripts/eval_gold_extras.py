#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ITT (Tier 3) - chay RIENG, chua gop vao pipeline chinh. Dat canh eval_gold.py va eval_gold_paired.py. Bam Run.
  Bai khong du bang chung (low_evidence / NaN) bi xep CUOI voi score F3, baseline giu gia tri that
  -> AUC tren TOAN BO bai gold, khong chi bai eligible. Khong dedup giua cac tang.
(Phan du thua Spearman -> export_report_tables.py; phan ensemble + Best-only -> eval_gold_paired.py)
"""
import argparse
import inspect
import os

import numpy as np
import pandas as pd

import eval_gold_paired as P
from eval_gold import ACCEPTED_TIERS, POSITIVE_TIERS, fast_auc

# =============================================================================================
# CAU HINH KHI BAM "RUN". Tham so dong lenh (neu co) uu tien hon CONFIG.
# =============================================================================================
CONFIG = dict(
    scores="f3_final/f3_scores.csv",
    gold_dir="data/ground_truth",
    out_dir="f3_final/gold_eval_itt",
    n_boot=1000,
    seed=42,
)
_ALLOWED = {"scores", "gold_dir", "out_dir", "n_boot", "seed"}


def call_paired_auc(j, ids, n_boot, seed, pairs):
    """Chay duoc voi ca eval_gold_paired.py moi (co tham so pairs) lan ban cu (chi co get_pairs)."""
    if "pairs" in inspect.signature(P.paired_auc).parameters:
        return P.paired_auc(j, ids, n_boot, seed, pairs)
    old = P.get_pairs
    P.get_pairs = lambda d: pairs
    try:
        return P.paired_auc(j, ids, n_boot, seed)
    finally:
        P.get_pairs = old


def md(df, floatfmt=3):
    cols = list(df.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        L.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(L)


def pooled_auc(j, col, ids):
    d = j[j.paperId.isin(ids)].dropna(subset=[col])
    num = den = 0.0
    for _, x in d.groupby(["venue", "year"]):
        y = x.is_pos.to_numpy(int)
        if y.sum() > 0 and (1 - y).sum() > 0:
            w = y.sum() * (len(y) - y.sum())
            num += w * fast_auc(x[col].to_numpy(float)[y == 1], x[col].to_numpy(float)[y == 0]); den += w
    return num / den if den else np.nan


def section_itt(df, t3, n_boot, seed):
    ib = "indeg_W" if "indeg_W" in df.columns else "indeg"
    cols = ["paperId", "S_seminal", "S_seminal_cohort", "S_window", "indeg", "pagerank"] + (["indeg_W"] if ib == "indeg_W" else [])
    j = t3.merge(df[cols], left_on="paper_id", right_on="paperId", how="inner")
    for c in ("S_seminal", "S_seminal_cohort", "S_window"):
        j[c] = j[c].fillna(-1e18)                      # thieu bang chung -> xep cuoi
    ids = {"global": set(j.paperId), "window": set(j.paperId[j.year <= 2020])}  # S_window chi phu den 2020
    pairs = [("S_seminal_cohort", "indeg", "global"), ("S_seminal_cohort", "pagerank", "global"),
             ("S_seminal", "indeg", "global"), ("S_seminal", "pagerank", "global"),
             ("S_window", ib, "window"), ("S_window", "pagerank", "window")]
    rows = [dict(score=c, pool=pl, n=len(ids[pl]), pooled_AUC=pooled_auc(j, c, ids[pl]))
            for c, pl in [("S_seminal_cohort", "global"), ("S_seminal", "global"), ("indeg", "global"), ("pagerank", "global"),
                          ("S_window", "window"), (ib, "window"), ("indeg", "window"), ("pagerank", "window")]]
    A = pd.DataFrame(rows)
    D = pd.DataFrame(call_paired_auc(j, ids, n_boot, seed, pairs))[["f3", "baseline", "n", "delta", "lo", "hi", "p"]]
    return A, D


def run(cfg):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    df = pd.read_csv(cfg["scores"]); df["paperId"] = df["paperId"].astype(str)
    g = {1: pd.read_csv(os.path.join(cfg["gold_dir"], "f3_tot_awards.csv")),
         2: pd.read_csv(os.path.join(cfg["gold_dir"], "f3_best_papers.csv")),
         3: pd.read_csv(os.path.join(cfg["gold_dir"], "f3_oral_vs_poster.csv"))}
    g[3] = g[3][g[3].tier.isin(ACCEPTED_TIERS)].copy()
    for t in g.values():
        t["paper_id"] = t["paper_id"].astype(str)
    g[3]["is_pos"] = g[3].tier.isin(POSITIVE_TIERS).astype(int)
    glob = (df["in_corpus"].fillna(False).astype(bool) & (df["status"].astype(str) == "eligible")).to_numpy()
    nb, sd = cfg["n_boot"], cfg["seed"]
    ids = {k: set(v.paper_id) for k, v in g.items()}

    A, D = section_itt(df, g[3], nb, sd)
    out = ["# ITT (Tier 3) - khong dedup", "",
           "Toan bo bai gold; F3 thieu bang chung bi xep cuoi, baseline giu gia tri that. AUC gop theo (venue, nam). S_window chi tinh nam <= 2020.", "",
           md(A), "", "Delta = AUC(F3) - AUC(baseline), bootstrap chung mau:", "", md(D), ""]
    text = "\n".join(out)
    open(os.path.join(cfg["out_dir"], "gold_itt_summary.md"), "w", encoding="utf-8").write(text)
    for n, t in [("A_itt_abs", A), ("A_itt_delta", D), ]:
        t.to_csv(os.path.join(cfg["out_dir"], f"itt_{n}.csv"), index=False)
    return text


def main():
    bad = set(CONFIG) - _ALLOWED
    if bad:
        raise KeyError(f"CONFIG co khoa la: {sorted(bad)}; hop le: {sorted(_ALLOWED)}")
    ap = argparse.ArgumentParser()
    for k in ("scores", "gold_dir", "out_dir"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--n_boot", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    cfg = dict(CONFIG); cfg.update({k: v for k, v in vars(a).items() if v is not None})
    print(run(cfg))


if __name__ == "__main__":
    main()
