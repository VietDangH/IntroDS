#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Muc 3: So sanh GHEP CAP F3 vs baseline tren 3 tang ground truth.
Dat canh eval_gold.py. Bam Run (cau hinh trong CONFIG o cuoi file) hoac dung tham so dong lenh.

Nguyen tac: baseline duoc xep hang tren CUNG nen voi score F3 (cohort / nam / toan cuc), tren CUNG tap bai.
  Tier 1/2: hieu percentile tung bai (S - baseline), CI bootstrap, win-rate, Wilcoxon signed-rank.
  Tier 3  : hieu AUC gop theo (venue,nam), bootstrap CHUNG mau cho 2 score -> CI cua hieu.
  Holm trong moi tier. Mac dinh KHONG dedup giua cac tier (--dedup de bat).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from eval_gold import (ACCEPTED_TIERS, POSITIVE_TIERS, _pct_global, _pct_within_cohort,
                       _pct_within_year, fast_auc, holm_adjust)

# (score F3, baseline, pool)
BASE_PAIRS = [
    ("S_seminal_cohort", "indeg", "global"), ("S_seminal_cohort", "pagerank", "global"),
    ("S_seminal", "indeg", "global"), ("S_seminal", "pagerank", "global"),
    ("S_window", "indeg", "window"), ("S_window", "pagerank", "window"),
]


def get_pairs(df):
    pairs = list(BASE_PAIRS)
    if "indeg_W" in df.columns:  # baseline cung chan troi thoi gian voi S_window
        pairs.append(("S_window", "indeg_W", "window"))
    return pairs


def _pct(df, col, mask, tier, s_col):
    if s_col.endswith("_cohort"):
        return _pct_within_cohort(df, col, mask)
    return _pct_global(df, col, mask) if tier == 1 else _pct_within_year(df, col, mask)


def paired_rank(df, gold_ids, pools, tier, n_boot, seed):
    rows = []
    rng = np.random.default_rng(seed)
    is_gold = df["paperId"].astype(str).isin(gold_ids).to_numpy()
    for s, b, pool in get_pairs(df):
        mask = pools[pool] & np.isfinite(df[s].to_numpy(float)) & np.isfinite(df[b].to_numpy(float))
        ps, pb = _pct(df, s, mask, tier, s), _pct(df, b, mask, tier, s)
        d = (ps - pb).to_numpy(float)[is_gold & mask]
        d = d[np.isfinite(d)]
        if len(d) < 5:
            continue
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        bm = d[idx].mean(1)
        try:
            p = wilcoxon(d, alternative="two-sided").pvalue if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        rows.append(dict(tier=tier, f3=s, baseline=b, n=len(d), delta=d.mean(),
                         lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5),
                         win=(d > 0).mean(), loss=(d < 0).mean(), p=p, unit="pct-pts"))
    return rows


def paired_auc(joined, pools_ids, n_boot, seed):
    rows = []
    rng = np.random.default_rng(seed)
    for s, b, pool in get_pairs(joined):
        d = joined[joined.paperId.isin(pools_ids[pool])].dropna(subset=[s, b])
        parts = []
        for _, x in d.groupby(["venue", "year"]):
            y = x["is_pos"].to_numpy(int)
            if y.sum() > 0 and (1 - y).sum() > 0:
                parts.append((x[s].to_numpy(float), x[b].to_numpy(float), y))
        if not parts:
            continue

        def diff(ps):
            num = den = 0.0
            for sv, bv, y in ps:
                w = y.sum() * (len(y) - y.sum())
                num += w * (fast_auc(sv[y == 1], sv[y == 0]) - fast_auc(bv[y == 1], bv[y == 0]))
                den += w
            return num / den

        est = diff(parts)
        bs = []
        for _ in range(n_boot):
            ps = []
            for sv, bv, y in parts:
                k = rng.integers(0, len(y), len(y))  # CUNG chi so cho ca 2 score
                ps.append((sv[k], bv[k], y[k]))
            bs.append(diff(ps))
        bs = np.array(bs)
        p = max(1.0 / (n_boot + 1), 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        rows.append(dict(tier=3, f3=s, baseline=b, n=int(sum(len(y) for _, _, y in parts)), delta=est,
                         lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                         win=np.nan, loss=np.nan, p=min(p, 1.0), unit="AUC"))
    return rows


def md_table(R):
    L = ["# F3 vs baseline - so sanh ghep cap (delta > 0: F3 tot hon)", "",
         "| Tier | F3 | Baseline | n | Delta [95% CI] | Win / Loss | p | p_Holm | Don vi |", "|---|---|---|---:|---|---|---:|---:|---|"]
    for r in R.itertuples():
        wl = "-" if np.isnan(r.win) else f"{r.win:.2f} / {r.loss:.2f}"
        dd = f"{r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" if r.unit == "AUC" else f"{r.delta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
        L.append(f"| T{r.tier} | {r.f3} | {r.baseline} | {r.n} | {dd} | {wl} | {r.p:.3g} | {r.p_holm:.3g} | {r.unit} |")
    return "\n".join(L)


def run(scores_path, gold_dir, out_dir, n_boot=2000, seed=42, dedup=False):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(scores_path)
    df["paperId"] = df["paperId"].astype(str)
    t1 = pd.read_csv(os.path.join(gold_dir, "f3_tot_awards.csv"))
    t2 = pd.read_csv(os.path.join(gold_dir, "f3_best_papers.csv"))
    t3 = pd.read_csv(os.path.join(gold_dir, "f3_oral_vs_poster.csv"))
    t3 = t3[t3.tier.isin(ACCEPTED_TIERS)].copy()
    for t in (t1, t2, t3):
        t["paper_id"] = t["paper_id"].astype(str)
    if dedup:
        p1, p2 = set(t1.paper_id), set(t2.paper_id)
        t2 = t2[~t2.paper_id.isin(p1)]
        t3 = t3[~t3.paper_id.isin(p1 | p2)]

    glob = (df["in_corpus"].fillna(False).astype(bool) & (df["status"].astype(str) == "eligible")).to_numpy()
    win = glob & np.isfinite(df["S_window"].to_numpy(float))
    pools = {"global": glob, "window": win}
    pools_ids = {k: set(df.paperId[v]) for k, v in pools.items()}

    rows = paired_rank(df, set(t1.paper_id), pools, 1, n_boot, seed)
    rows += paired_rank(df, set(t2.paper_id), pools, 2, n_boot, seed)
    t3["is_pos"] = t3.tier.isin(POSITIVE_TIERS).astype(int)
    cols = ["paperId", "S_seminal", "S_seminal_cohort", "S_window", "indeg", "pagerank"] + (["indeg_W"] if "indeg_W" in df else [])
    joined = t3.merge(df[cols], left_on="paper_id", right_on="paperId", how="inner")
    rows += paired_auc(joined, pools_ids, max(500, n_boot // 2), seed)

    R = pd.DataFrame(rows)
    R["p_holm"] = np.nan
    for t, g in R.groupby("tier"):  # Holm trong tung tier
        R.loc[g.index, "p_holm"] = holm_adjust(g.p.to_numpy())
    R.to_csv(os.path.join(out_dir, "gold_paired.csv"), index=False)
    md = md_table(R)
    open(os.path.join(out_dir, "gold_paired_summary.md"), "w", encoding="utf-8").write(md)
    return R, md


# =============================================================================================
# CAU HINH KHI BAM "RUN" (khong can tham so dong lenh). Tham so dong lenh (neu co) uu tien hon CONFIG.
# dedup=False: KHONG loai trung bai giua cac tang (ket qua chinh).
# =============================================================================================
CONFIG = dict(
    scores="f3_final/f3_scores.csv",
    gold_dir="data/ground_truth",
    out_dir="f3_final/gold_eval_paired",
    n_boot=2000,
    seed=42,
    dedup=False,
)
_ALLOWED = {"scores", "gold_dir", "out_dir", "n_boot", "seed", "dedup"}


def main():
    bad = set(CONFIG) - _ALLOWED
    if bad:
        raise KeyError(f"CONFIG co khoa la: {sorted(bad)}; hop le: {sorted(_ALLOWED)}")
    ap = argparse.ArgumentParser()
    for k in ("scores", "gold_dir", "out_dir"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--n_boot", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dedup", action="store_true", default=None)
    a = ap.parse_args()
    cfg = dict(CONFIG)
    cfg.update({k: v for k, v in vars(a).items() if v is not None})
    print(run(cfg["scores"], cfg["gold_dir"], cfg["out_dir"], cfg["n_boot"], cfg["seed"], cfg["dedup"])[1])


if __name__ == "__main__":
    main()
