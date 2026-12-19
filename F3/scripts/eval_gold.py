#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Section 3: 3-Tier Ground Truth Evaluation for F3.

Evaluates S_seminal, S_seminal_cohort, S_window and baselines (indeg, pagerank,
A_authority, F_foundation) across:
  - Tier 1: Test-of-Time Awards (f3_tot_awards.csv)
  - Tier 2: Best / Outstanding Papers (f3_best_papers.csv)
  - Tier 3: Oral / Spotlight / Highlight vs Poster (f3_oral_vs_poster.csv)

Reports the full attrition funnel, title/year/venue match verification sample,
cross-tier deduplication, and bootstrap 95% confidence intervals.
"""

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

ACCEPTED_TIERS = {"Oral", "Spotlight", "Highlight", "Poster"}
POSITIVE_TIERS = {"Oral", "Spotlight", "Highlight"}
SCORE_COLS = [
    "indeg",
    "pagerank",
    "A_authority",
    "F_foundation",
    "S_seminal",
    "S_seminal_cohort",
    "S_window",
]
COHORT_COLS = {"S_seminal_cohort"}


def norm_title(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def bootstrap_ci(values, stat_fn, n_boot=2000, seed=42):
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    est = float(stat_fn(vals))
    if len(vals) == 1:
        return est, est, est
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(vals)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(stat_fn(vals[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def fast_auc(pos_sc, neg_sc):
    n_p, n_n = len(pos_sc), len(neg_sc)
    if n_p == 0 or n_n == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos_sc, neg_sc]), method="average")
    u = float(ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0)
    return u / float(n_p * n_n)


def bootstrap_auc_ci(pos_sc, neg_sc, n_boot=2000, seed=42):
    pos = np.asarray(pos_sc, dtype=np.float64)
    neg = np.asarray(neg_sc, dtype=np.float64)
    est = fast_auc(pos, neg)
    if not np.isfinite(est) or len(pos) < 2 or len(neg) < 2:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        p_b = pos[rng.integers(0, len(pos), size=len(pos))]
        n_b = neg[rng.integers(0, len(neg), size=len(neg))]
        boots[b] = fast_auc(p_b, n_b)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def holm_adjust(pvals):
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def bh_fdr_adjust(pvals):
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i, idx in enumerate(order):
        rank_from_top = m - i
        val = min(1.0, (m / float(rank_from_top)) * float(pvals[idx]))
        val = min(prev, val)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def _pct_global(df, col, mask):
    s = pd.Series(np.where(mask, df[col].to_numpy(dtype=np.float64), np.nan), index=df.index)
    return 100.0 * s.rank(ascending=True, pct=True)


def _pct_within_year(df, col, mask):
    s = pd.Series(np.where(mask, df[col].to_numpy(dtype=np.float64), np.nan), index=df.index)
    return 100.0 * s.groupby(df["year"]).rank(ascending=True, pct=True)


def _pct_within_cohort(df, col, mask):
    out = pd.Series(np.nan, index=df.index, dtype=np.float64)
    cl = df["cohort_level"].astype(str).to_numpy()
    lvl1 = mask & (cl == "year_x_cluster")
    lvl2 = mask & (cl == "year_only")
    if lvl1.any():
        s1 = pd.Series(np.where(lvl1, df[col].to_numpy(dtype=np.float64), np.nan), index=df.index)
        r1 = 100.0 * s1.groupby([df["year"], df["cluster"]]).rank(ascending=True, pct=True)
        out.loc[lvl1] = r1.loc[lvl1]
    if lvl2.any():
        s2 = pd.Series(np.where(lvl2, df[col].to_numpy(dtype=np.float64), np.nan), index=df.index)
        r2 = 100.0 * s2.groupby(df["year"]).rank(ascending=True, pct=True)
        out.loc[lvl2] = r2.loc[lvl2]
    return out


def _year_col(gt_df):
    if "paper_year" in gt_df.columns:
        return "paper_year"
    if "year" in gt_df.columns:
        return "year"
    return None


def _venue_match(v1, v2):
    a = norm_title(v1)
    b = norm_title(v2)
    if not a or not b:
        return True
    return (a == b) or (a in b) or (b in a)


def build_funnel_and_audit(gt_df, scores_df, tier_name, rng, sample_n=40):
    """Join a gold CSV to f3_scores.csv by paper_id, check title/year/venue consistency, and build funnel."""
    ycol = _year_col(gt_df)
    has_src = "source_url" in gt_df.columns
    n_source_ok = int(gt_df["source_url"].fillna("").astype(str).str.strip().ne("").sum()) if has_src else 0

    gt = gt_df.copy()
    gt["paper_id"] = gt["paper_id"].astype(str)
    sc = scores_df.copy()
    sc["paperId"] = sc["paperId"].astype(str)

    merged = gt.merge(sc, left_on="paper_id", right_on="paperId", how="inner", suffixes=("_gt", "_sc"))

    # Match consistency audit
    t_gt = merged["title_gt"].map(norm_title) if "title_gt" in merged.columns else merged["norm_title"].map(norm_title)
    t_sc = merged["title_sc"].map(norm_title) if "title_sc" in merged.columns else merged["title"].map(norm_title)
    title_ok = t_gt == t_sc

    if ycol and ycol in merged.columns and "year" in merged.columns:
        yg = pd.to_numeric(merged[ycol], errors="coerce")
        ys = pd.to_numeric(merged["year"], errors="coerce")
        year_ok = (yg == ys) | yg.isna() | ys.isna()
    elif f"{ycol}_gt" in merged.columns and "year_sc" in merged.columns:
        yg = pd.to_numeric(merged[f"{ycol}_gt"], errors="coerce")
        ys = pd.to_numeric(merged["year_sc"], errors="coerce")
        year_ok = (yg == ys) | yg.isna() | ys.isna()
    else:
        year_ok = pd.Series(True, index=merged.index)

    v_gt_col = "venue_gt" if "venue_gt" in merged.columns else ("venue" if "venue" in gt.columns else None)
    v_sc_col = "venue_sc" if "venue_sc" in merged.columns else ("venue" if "venue" in sc.columns else None)
    if v_gt_col and v_sc_col:
        venue_ok = pd.Series([_venue_match(a, b) for a, b in zip(merged[v_gt_col], merged[v_sc_col])], index=merged.index)
    else:
        venue_ok = pd.Series(True, index=merged.index)

    in_corp = merged["in_corpus"].fillna(False).astype(bool)
    elig_global = in_corp & (merged["status"].astype(str) == "eligible")
    elig_win = elig_global & merged["S_window"].notna()

    funnel = {
        "tier": tier_name,
        "n_csv_rows": int(len(gt)),
        "n_with_source_url": n_source_ok,
        "n_matched_nodes": int(len(merged)),
        "n_in_corpus": int(in_corp.sum()),
        "n_eligible_global": int(elig_global.sum()),
        "n_eligible_window": int(elig_win.sum()),
        "n_title_mismatch": int((~title_ok).sum()),
        "n_year_mismatch": int((~year_ok).sum()),
        "n_venue_mismatch": int((~venue_ok).sum()),
    }

    # Verification sample (random up to sample_n pairs)
    ver_rows = pd.DataFrame()
    if len(merged) > 0:
        pick_n = min(sample_n, len(merged))
        idx = rng.choice(len(merged), size=pick_n, replace=False)
        sub = merged.iloc[idx]
        ver_rows = pd.DataFrame(
            {
                "tier": tier_name,
                "paper_id": sub["paper_id"].values,
                "title_gold": sub["title_gt"].values if "title_gt" in sub else sub["title"].values,
                "title_scores": sub["title_sc"].values if "title_sc" in sub else sub["title"].values,
                "year_gold": sub[f"{ycol}_gt"].values if f"{ycol}_gt" in sub else (sub[ycol].values if ycol in sub else np.nan),
                "year_scores": sub["year_sc"].values if "year_sc" in sub else sub["year"].values,
                "venue_gold": sub[v_gt_col].values if v_gt_col else "",
                "venue_scores": sub[v_sc_col].values if v_sc_col else "",
                "title_match": title_ok.iloc[idx].values,
                "year_match": year_ok.iloc[idx].values,
                "venue_match": venue_ok.iloc[idx].values,
                "manual_check_ok": "",
            }
        )
    return funnel, merged, ver_rows


def eval_tier1(scores_df, gold_pids, eval_mask, n_boot=2000, seed=42):
    """Tier 1 (ToT): Recall@100, Recall@500 (global scores), Median & Mean Percentile (100=best)."""
    sub_pids = set(scores_df.loc[eval_mask, "paperId"].astype(str))
    gold_in = gold_pids & sub_pids
    res = {"n_pool": int(eval_mask.sum()), "n_gold": int(len(gold_in)), "metrics": {}}
    if not gold_in:
        return res
    is_gold = scores_df["paperId"].astype(str).isin(gold_in).to_numpy()
    for col in SCORE_COLS:
        cmask = eval_mask & np.isfinite(scores_df[col].to_numpy(dtype=np.float64))
        if col in COHORT_COLS:
            pct_s = _pct_within_cohort(scores_df, col, cmask)
            r100 = None
            r500 = None
        else:
            pct_s = _pct_global(scores_df, col, cmask)
            ranked = (
                scores_df.loc[cmask, ["paperId", col]]
                .sort_values(col, ascending=False)["paperId"]
                .astype(str)
                .tolist()
            )
            r100 = len(gold_in & set(ranked[:100])) / float(len(gold_in))
            r500 = len(gold_in & set(ranked[:500])) / float(len(gold_in))
        gp = pct_s.to_numpy(dtype=np.float64)[is_gold & cmask]
        gp = gp[np.isfinite(gp)]
        med, med_lo, med_hi = bootstrap_ci(gp, np.median, n_boot=n_boot, seed=seed)
        mean, mean_lo, mean_hi = bootstrap_ci(gp, np.mean, n_boot=n_boot, seed=seed)
        res["metrics"][col] = {
            "n_gold_eval": int(len(gp)),
            "recall_100": r100,
            "recall_500": r500,
            "median_percentile": med,
            "median_ci95": [med_lo, med_hi],
            "mean_percentile": mean,
            "mean_ci95": [mean_lo, mean_hi],
        }
    return res


def eval_tier2(scores_df, gold_pids, eval_mask, n_boot=2000, seed=42):
    """Tier 2 (Best Paper): Within-year (or within-cohort) Median & Mean Percentile (100=best)."""
    sub_pids = set(scores_df.loc[eval_mask, "paperId"].astype(str))
    gold_in = gold_pids & sub_pids
    res = {"n_pool": int(eval_mask.sum()), "n_gold": int(len(gold_in)), "metrics": {}}
    if not gold_in:
        return res
    is_gold = scores_df["paperId"].astype(str).isin(gold_in).to_numpy()
    for col in SCORE_COLS:
        cmask = eval_mask & np.isfinite(scores_df[col].to_numpy(dtype=np.float64))
        if col in COHORT_COLS:
            pct_s = _pct_within_cohort(scores_df, col, cmask)
        else:
            pct_s = _pct_within_year(scores_df, col, cmask)
        gp = pct_s.to_numpy(dtype=np.float64)[is_gold & cmask]
        gp = gp[np.isfinite(gp)]
        med, med_lo, med_hi = bootstrap_ci(gp, np.median, n_boot=n_boot, seed=seed)
        mean, mean_lo, mean_hi = bootstrap_ci(gp, np.mean, n_boot=n_boot, seed=seed)
        res["metrics"][col] = {
            "n_gold_eval": int(len(gp)),
            "median_percentile": med,
            "median_ci95": [med_lo, med_hi],
            "mean_percentile": mean,
            "mean_ci95": [mean_lo, mean_hi],
        }
    return res


def eval_tier3(scores_df, t3_df, eval_mask, n_boot=2000, seed=42):
    """Tier 3 (Oral/Spotlight/Highlight vs Poster): per (venue, year) ROC-AUC + pooled AUC + Holm/FDR."""
    clean = t3_df[t3_df["tier"].isin(ACCEPTED_TIERS)].copy()
    clean["is_pos"] = clean["tier"].isin(POSITIVE_TIERS).astype(int)
    clean["paper_id"] = clean["paper_id"].astype(str)

    sub = scores_df.loc[eval_mask, ["paperId"] + SCORE_COLS].copy()
    sub["paperId"] = sub["paperId"].astype(str)
    joined = clean.merge(sub, left_on="paper_id", right_on="paperId", how="inner")

    by_vy = (
        joined.groupby(["venue", "year"])["is_pos"]
        .agg(n_total="count", n_pos="sum")
        .reset_index()
    )
    by_vy["n_neg"] = by_vy["n_total"] - by_vy["n_pos"]

    res = {
        "n_accepted_csv": int(len(clean)),
        "n_joined_eval": int(len(joined)),
        "n_pos": int(joined["is_pos"].sum()),
        "n_neg": int((1 - joined["is_pos"]).sum()),
        "stratum_counts": by_vy.to_dict(orient="records"),
        "metrics": {},
    }

    for col in SCORE_COLS:
        df_c = joined[np.isfinite(joined[col].to_numpy(dtype=np.float64))].copy()
        strata = []
        raw_p = []
        for (ven, yr), grp in df_c.groupby(["venue", "year"]):
            pos_sc = grp.loc[grp["is_pos"] == 1, col].to_numpy(dtype=np.float64)
            neg_sc = grp.loc[grp["is_pos"] == 0, col].to_numpy(dtype=np.float64)
            if len(pos_sc) == 0 or len(neg_sc) == 0:
                continue
            auc, lo, hi = bootstrap_auc_ci(pos_sc, neg_sc, n_boot=n_boot, seed=seed)
            _, pval = mannwhitneyu(pos_sc, neg_sc, alternative="two-sided")
            strata.append(
                {
                    "venue": str(ven),
                    "year": int(yr),
                    "n_pos": int(len(pos_sc)),
                    "n_neg": int(len(neg_sc)),
                    "auc": auc,
                    "auc_ci95": [lo, hi],
                    "p_value": float(pval),
                }
            )
            raw_p.append(float(pval))

        if strata:
            holm = holm_adjust(raw_p)
            fdr = bh_fdr_adjust(raw_p)
            for s, ph, pf in zip(strata, holm, fdr):
                s["p_holm"] = ph
                s["p_fdr"] = pf
            wts = np.array([s["n_pos"] + s["n_neg"] for s in strata], dtype=np.float64)
            aucs = np.array([s["auc"] for s in strata], dtype=np.float64)
            pooled_auc = float(np.sum(wts * aucs) / np.sum(wts))

            # Stratified bootstrap CI for pooled AUC
            rng = np.random.default_rng(seed)
            stratum_arrays = []
            for (ven, yr), grp in df_c.groupby(["venue", "year"]):
                pos_sc = grp.loc[grp["is_pos"] == 1, col].to_numpy(dtype=np.float64)
                neg_sc = grp.loc[grp["is_pos"] == 0, col].to_numpy(dtype=np.float64)
                if len(pos_sc) > 0 and len(neg_sc) > 0:
                    stratum_arrays.append((pos_sc, neg_sc, len(pos_sc) + len(neg_sc)))
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                num = 0.0
                den = 0.0
                for p_arr, n_arr, w in stratum_arrays:
                    pb = p_arr[rng.integers(0, len(p_arr), size=len(p_arr))]
                    nb = n_arr[rng.integers(0, len(n_arr), size=len(n_arr))]
                    num += w * fast_auc(pb, nb)
                    den += w
                boots[b] = num / den if den > 0 else np.nan
            p_lo, p_hi = np.percentile(boots, [2.5, 97.5])
            res["metrics"][col] = {
                "n_strata": len(strata),
                "pooled_auc": pooled_auc,
                "pooled_auc_ci95": [float(p_lo), float(p_hi)],
                "strata": strata,
            }
        else:
            res["metrics"][col] = {
                "n_strata": 0,
                "pooled_auc": float("nan"),
                "pooled_auc_ci95": [float("nan"), float("nan")],
                "strata": [],
            }
    return res


def format_summary_md(results):
    lines = ["# F3 3-Tier Ground Truth Evaluation", ""]
    lines.append("## 1. Attrition Funnel & Match Verification")
    lines.append(
        "| Tier | CSV Rows | Has source_url | Matched Nodes | In Corpus | Eligible (Global) | Eligible (Window) | Title Mismatch | Year Mismatch | Venue Mismatch |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for f in results["funnels"]:
        lines.append(
            f"| {f['tier']} | {f['n_csv_rows']} | {f['n_with_source_url']} | {f['n_matched_nodes']} | "
            f"{f['n_in_corpus']} | {f['n_eligible_global']} | {f['n_eligible_window']} | "
            f"{f['n_title_mismatch']} | {f['n_year_mismatch']} | {f['n_venue_mismatch']} |"
        )
    lines.append("")
    lines.append(f"Cross-tier overlaps (paper_id): {results['cross_tier_overlap']}")
    lines.append("")

    for pool_key, pool_label in (("global_pool", "Global Eligible Pool"), ("window_pool", "Window Eligible Pool")):
        lines.append(f"## 2. Results Matrix ({pool_label})")
        lines.append(
            "| Method | T1 n | T1 R@100 | T1 R@500 | T1 Med Pct (95% CI) | T2 n | T2 Med Pct (95% CI) | T3 Pooled AUC (95% CI) |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---|---|")
        t1 = results[pool_key]["tier1"]["metrics"]
        t2 = results[pool_key]["tier2"]["metrics"]
        t3 = results[pool_key]["tier3"]["metrics"]
        for col in SCORE_COLS:
            m1 = t1.get(col, {})
            m2 = t2.get(col, {})
            m3 = t3.get(col, {})
            r100 = f"{m1['recall_100']:.3f}" if m1.get("recall_100") is not None else "n/a (cohort)"
            r500 = f"{m1['recall_500']:.3f}" if m1.get("recall_500") is not None else "n/a (cohort)"
            c1 = m1.get("median_ci95", [np.nan, np.nan])
            c2 = m2.get("median_ci95", [np.nan, np.nan])
            c3 = m3.get("pooled_auc_ci95", [np.nan, np.nan])
            s1 = f"{m1.get('median_percentile', np.nan):.1f} [{c1[0]:.1f}, {c1[1]:.1f}]" if m1 else "n/a"
            s2 = f"{m2.get('median_percentile', np.nan):.1f} [{c2[0]:.1f}, {c2[1]:.1f}]" if m2 else "n/a"
            s3 = f"{m3.get('pooled_auc', np.nan):.3f} [{c3[0]:.3f}, {c3[1]:.3f}]" if m3 else "n/a"
            lines.append(
                f"| {col} | {m1.get('n_gold_eval', 0)} | {r100} | {r500} | {s1} | "
                f"{m2.get('n_gold_eval', 0)} | {s2} | {s3} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_gold_eval(scores_path, gold_dir, out_dir, n_boot=2000, seed=42, dedup_tiers=True):
    os.makedirs(out_dir, exist_ok=True)
    scores_df = pd.read_csv(scores_path)

    t1 = pd.read_csv(os.path.join(gold_dir, "f3_tot_awards.csv"))
    t2 = pd.read_csv(os.path.join(gold_dir, "f3_best_papers.csv"))
    t3 = pd.read_csv(os.path.join(gold_dir, "f3_oral_vs_poster.csv"))

    # Keep only accepted papers in Tier 3
    t3_rejected = int((~t3["tier"].isin(ACCEPTED_TIERS)).sum())
    t3_clean = t3[t3["tier"].isin(ACCEPTED_TIERS)].copy()

    p1 = set(t1["paper_id"].astype(str))
    p2 = set(t2["paper_id"].astype(str))
    p3 = set(t3_clean["paper_id"].astype(str))
    overlap = {
        "t1_t2": int(len(p1 & p2)),
        "t1_t3": int(len(p1 & p3)),
        "t2_t3": int(len(p2 & p3)),
        "t3_non_accepted_dropped": t3_rejected,
    }

    if dedup_tiers:
        t2 = t2[~t2["paper_id"].astype(str).isin(p1)].copy()
        t3_clean = t3_clean[~t3_clean["paper_id"].astype(str).isin(p1 | p2)].copy()

    rng = np.random.default_rng(seed)
    f1, _, v1 = build_funnel_and_audit(t1, scores_df, "tier1_tot", rng)
    f2, _, v2 = build_funnel_and_audit(t2, scores_df, "tier2_best", rng)
    f3, _, v3 = build_funnel_and_audit(t3_clean, scores_df, "tier3_oral_poster", rng)

    ver_df = pd.concat([v for v in (v1, v2, v3) if len(v) > 0], ignore_index=True)
    ver_df.to_csv(os.path.join(out_dir, "gold_match_verification_sample.csv"), index=False)

    in_corp = scores_df["in_corpus"].fillna(False).astype(bool).to_numpy()
    elig_global = in_corp & (scores_df["status"].astype(str).to_numpy() == "eligible")
    elig_window = elig_global & np.isfinite(scores_df["S_window"].to_numpy(dtype=np.float64))

    g1 = set(t1["paper_id"].astype(str))
    g2 = set(t2["paper_id"].astype(str))

    results = {
        "funnels": [f1, f2, f3],
        "cross_tier_overlap": overlap,
        "dedup_tiers": bool(dedup_tiers),
        "global_pool": {
            "tier1": eval_tier1(scores_df, g1, elig_global, n_boot=n_boot, seed=seed),
            "tier2": eval_tier2(scores_df, g2, elig_global, n_boot=n_boot, seed=seed),
            "tier3": eval_tier3(scores_df, t3_clean, elig_global, n_boot=n_boot, seed=seed),
        },
        "window_pool": {
            "tier1": eval_tier1(scores_df, g1, elig_window, n_boot=n_boot, seed=seed),
            "tier2": eval_tier2(scores_df, g2, elig_window, n_boot=n_boot, seed=seed),
            "tier3": eval_tier3(scores_df, t3_clean, elig_window, n_boot=n_boot, seed=seed),
        },
    }

    with open(os.path.join(out_dir, "gold_eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    md = format_summary_md(results)
    with open(os.path.join(out_dir, "gold_eval_summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return results


# =============================================================================================
# CAU HINH KHI BAM "RUN" (khong can tham so dong lenh). Tham so dong lenh (neu co) uu tien hon CONFIG.
# Ten khoa PHAI dung (sai se bao loi ngay). dedup_tiers=False: KHONG loai trung bai giua cac tang.
# =============================================================================================
CONFIG = dict(
    scores="f3_final/f3_scores.csv",
    gold_dir="data/ground_truth",
    out_dir="f3_final/gold_eval",
    n_boot=2000,
    seed=42,
    dedup_tiers=False,
)
_ALLOWED = {"scores", "gold_dir", "out_dir", "n_boot", "seed", "dedup_tiers"}


def main():
    bad = set(CONFIG) - _ALLOWED
    if bad:
        raise KeyError(f"CONFIG co khoa la: {sorted(bad)}; hop le: {sorted(_ALLOWED)}")
    ap = argparse.ArgumentParser(description="F3 3-Tier Ground Truth Evaluation")
    ap.add_argument("--scores")
    ap.add_argument("--gold_dir")
    ap.add_argument("--out_dir")
    ap.add_argument("--n_boot", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dedup", action="store_true", default=None, help="bat dedup giua cac tang")
    ap.add_argument("--no_dedup", action="store_true", default=None, help="tat dedup giua cac tang")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    for k in ("scores", "gold_dir", "out_dir", "n_boot", "seed"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.dedup:
        cfg["dedup_tiers"] = True
    if args.no_dedup:
        cfg["dedup_tiers"] = False
    res = run_gold_eval(
        scores_path=cfg["scores"],
        gold_dir=cfg["gold_dir"],
        out_dir=cfg["out_dir"],
        n_boot=cfg["n_boot"],
        seed=cfg["seed"],
        dedup_tiers=cfg["dedup_tiers"],
    )
    print(format_summary_md(res))


if __name__ == "__main__":
    main()
