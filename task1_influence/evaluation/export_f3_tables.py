#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export summary tables and optional plots for the influence rankings."""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from task1_influence.clustering import display_names


def cohort_sizes(papers):
    """Count eligible core papers in each publication year and topic."""
    return pd.crosstab(papers.year.astype(int), papers.cluster).sort_index(axis=1)


def export_tables(scores_path, clusters_path, out_dir, make_plots=False):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(scores_path)
    ctab = pd.read_csv(clusters_path)
    names = dict(zip(ctab["cluster"], display_names(ctab)))
    df["cluster_name"] = df["cluster"].map(names).fillna(df["cluster_name"])

    in_corp = df["in_corpus"].fillna(False).astype(bool)
    elig = in_corp & (df["status"].astype(str) == "eligible")
    elig_w = elig & df["S_window"].notna()
    pool = df[elig & (~df["is_survey_suspect"].fillna(False).astype(bool))]

    # 1. Metric summary table on corpus eligible
    metric_cols = [
        "indeg",
        "pagerank",
        "hits_auth",
        "kcore",
        "breadth_disp",
        "breadth_entropy",
        "breadth_nclusters",
        "longevity",
        "desc_2hop_all",
        "desc_core",
        "credit_evidence",
        "credit_frac",
        "indeg_W",
        "strong_indeg_W",
        "longevity_W",
        "breadth_W",
        "desc_core_W",
        "A_authority",
        "F_foundation",
        "S_seminal",
        "S_seminal_cohort",
        "S_window",
    ]
    window_cols = {"indeg_W", "strong_indeg_W", "longevity_W", "breadth_W", "desc_core_W", "S_window"}
    mrows = []
    for col in metric_cols:
        if col not in df.columns:
            continue
        mask_col = elig_w if col in window_cols else elig
        yr_col = pd.to_numeric(df.loc[mask_col, "year"], errors="coerce").to_numpy()
        vals = pd.to_numeric(df.loc[mask_col, col], errors="coerce").to_numpy()
        ok = np.isfinite(vals)
        v = vals[ok]
        if len(v) == 0:
            continue
        rho_yr = float(spearmanr(yr_col[ok], v)[0]) if np.isfinite(yr_col[ok]).sum() > 3 else np.nan
        q = np.percentile(v, [50, 90, 99])
        mrows.append(
            {
                "metric": col,
                "n": int(len(v)),
                "mean": float(v.mean()),
                "median": float(q[0]),
                "p90": float(q[1]),
                "p99": float(q[2]),
                "max": float(v.max()),
                "rho_year": rho_yr,
            }
        )
    mtab = pd.DataFrame(mrows)
    mtab.to_csv(os.path.join(out_dir, "table_metrics.csv"), index=False)

    # 2. Spearman matrix among 7 main metrics
    main_7 = ["indeg", "pagerank", "hits_auth", "kcore", "breadth_disp", "longevity", "desc_core"]
    sp_mat = df.loc[elig, [c for c in main_7 if c in df.columns]].corr(method="spearman").round(4)
    sp_mat.to_csv(os.path.join(out_dir, "table_spearman.csv"))

    cohort_sizes(df.loc[elig]).to_csv(os.path.join(out_dir, "cohort_sizes.csv"))

    # 3b. F3 scores vs citation baselines: Spearman trong tung nam / trong cohort (nam x cum), n >= 30.
    #     (Spearman gop moi nam bi nhieu boi tuoi bai, nen cot chinh la median trong nam / trong cohort.)
    f3_cols = [c for c in ("S_seminal", "S_seminal_cohort", "S_window", "A_authority", "F_foundation") if c in df.columns]
    base_cols = [c for c in ("indeg", "pagerank", "indeg_W") if c in df.columns]
    de = df[elig]

    def _med_rho(d, a, b, keys, min_n=30):
        r = [g[a].corr(g[b], method="spearman") for _, g in d.groupby(keys) if len(g) >= min_n]
        r = [v for v in r if np.isfinite(v)]
        if not r:
            return np.nan, np.nan, np.nan, 0
        return float(np.median(r)), float(np.percentile(r, 25)), float(np.percentile(r, 75)), len(r)

    rrows = []
    for a in f3_cols:
        for b in base_cols:
            d = de.dropna(subset=[a, b])
            if len(d) < 30:
                continue
            ry, rc = _med_rho(d, a, b, "year"), _med_rho(d, a, b, ["year", "cluster"])
            rrows.append(
                {
                    "f3_score": a,
                    "baseline": b,
                    "n": int(len(d)),
                    "rho_pooled": float(d[a].corr(d[b], method="spearman")),
                    "rho_year_median": ry[0],
                    "rho_cohort_median": rc[0],
                    "cohort_q25": rc[1],
                    "cohort_q75": rc[2],
                    "n_cohorts": rc[3],
                }
            )
    rtab = pd.DataFrame(rrows)
    rtab.to_csv(os.path.join(out_dir, "table_f3_vs_baseline_spearman.csv"), index=False)

    # 4. Top-10 per score + Top-3 per cluster
    top10_rows = []
    for sc in ("S_seminal", "S_seminal_cohort", "S_window"):
        sub = pool.dropna(subset=[sc]).sort_values(sc, ascending=False).head(10)
        for rk, (_, r) in enumerate(sub.iterrows(), 1):
            top10_rows.append(
                {
                    "ranking": sc,
                    "rank": rk,
                    "paperId": r["paperId"],
                    "year": r["year"],
                    "venue": r["venue"],
                    "cluster": r["cluster"],
                    "cluster_name": r["cluster_name"],
                    "title": r["title"],
                    "S_seminal": r["S_seminal"],
                    "S_seminal_cohort": r["S_seminal_cohort"],
                    "S_window": r["S_window"],
                }
            )
    top10_df = pd.DataFrame(top10_rows)
    top10_df.to_csv(os.path.join(out_dir, "table_top10.csv"), index=False)

    top3_rows = []
    for j in sorted(ctab["cluster"].unique()):
        sub = pool[pool["cluster"] == j].dropna(subset=["S_seminal_cohort"]).sort_values("S_seminal_cohort", ascending=False).head(3)
        for rk, (_, r) in enumerate(sub.iterrows(), 1):
            top3_rows.append(
                {
                    "cluster": int(j),
                    "cluster_name": r["cluster_name"],
                    "rank_in_cluster": rk,
                    "paperId": r["paperId"],
                    "year": r["year"],
                    "title": r["title"],
                    "S_seminal_cohort": r["S_seminal_cohort"],
                }
            )
    top3_df = pd.DataFrame(top3_rows)
    top3_df.to_csv(os.path.join(out_dir, "table_top3_per_cluster.csv"), index=False)

    # 5. Summary Markdown
    lines = ["# F3 Final Report Tables", ""]
    lines.append(
        f"- Total nodes: {len(df)} | Corpus: {int(in_corp.sum())} | Outside: {int((~in_corp).sum())} | "
        f"Eligible global: {int(elig.sum())} | Eligible window: {int(elig_w.sum())}"
    )
    lines.append(f"- Cohort levels (corpus eligible): {df.loc[elig, 'cohort_level'].value_counts().to_dict()}")
    lines.append(f"- Quadrants (corpus eligible, threshold 0.9): {df.loc[elig, 'quadrant'].value_counts().to_dict()}")
    lines.append("")
    lines.append("## Metric Summary (Corpus Eligible)")
    lines.append(mtab.round(4).to_string(index=False))
    lines.append("")
    lines.append("## Spearman Matrix (7 Core Metrics)")
    lines.append(sp_mat.to_string())
    lines.append("")
    lines.append("## F3 Scores vs Citation Baselines (Spearman; median within year / within year x cluster cohort)")
    lines.append(rtab.round(3).to_string(index=False) if len(rtab) else "n/a")
    with open(os.path.join(out_dir, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    if make_plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Fig 1: In-degree log-log distribution (corpus)
        deg = df.loc[in_corp, "indeg"].to_numpy()
        deg = deg[deg > 0]
        if len(deg):
            vals, cnts = np.unique(deg.astype(int), return_counts=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.loglog(vals, cnts, ".", alpha=0.6)
            ax.set_xlabel("In-degree (corpus papers)")
            ax.set_ylabel("Count")
            ax.set_title("Corpus In-Degree Distribution (log-log)")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "fig_indeg_loglog.png"), dpi=160)
            plt.close(fig)

        # Fig 2: rho(year) comparison
        rho_rows = mtab[mtab["metric"].isin(["indeg", "pagerank", "kcore", "breadth_disp", "longevity", "desc_core", "S_seminal", "S_seminal_cohort", "S_window"])]
        if len(rho_rows):
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(rho_rows["metric"], rho_rows["rho_year"])
            ax.axvline(0.0, color="black", linewidth=0.8)
            ax.set_xlabel("Spearman rho(year)")
            ax.set_title("Age Bias Comparison Across Metrics and F3 Scores")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "fig_rho_year.png"), dpi=160)
            plt.close(fig)

        # Fig 3: Top-100 publication year distribution
        fig, ax = plt.subplots(figsize=(6, 4))
        yrs_top = [
            pool.dropna(subset=[c]).sort_values(c, ascending=False).head(100)["year"].dropna().to_numpy()
            for c in ("S_seminal", "S_seminal_cohort", "S_window")
        ]
        names_top = ["S_seminal", "S_seminal_cohort", "S_window"]
        try:
            ax.boxplot(yrs_top, tick_labels=names_top)
        except TypeError:  # matplotlib < 3.9 chi co tham so "labels"
            ax.boxplot(yrs_top, labels=names_top)
        ax.set_ylabel("Publication Year")
        ax.set_title("Top-100 Publication Year Distribution by F3 Score")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_top100_years.png"), dpi=160)
        plt.close(fig)

        # Fig 4: Spearman heatmap
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(sp_mat.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(sp_mat.columns)))
        ax.set_xticklabels(sp_mat.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(sp_mat.index)))
        ax.set_yticklabels(sp_mat.index)
        fig.colorbar(im, ax=ax)
        ax.set_title("Spearman Correlation of 7 Core Metrics")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_spearman_heatmap.png"), dpi=160)
        plt.close(fig)

        # Fig 5: Cluster sizes (corpus vs total)
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(ctab))
        ax.bar(x, ctab["size"], label="Total", alpha=0.5)
        if "n_corpus" in ctab.columns:
            ax.bar(x, ctab["n_corpus"], label="Corpus", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([f"C{int(c)}" for c in ctab["cluster"]], rotation=45)
        ax.set_ylabel("Papers")
        ax.set_title("Cluster Sizes (Total vs Corpus)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_cluster_sizes.png"), dpi=160)
        plt.close(fig)

        # Fig 6: F3 scores vs baselines - median within-cohort Spearman
        if len(rtab):
            pv = rtab.pivot(index="f3_score", columns="baseline", values="rho_cohort_median")
            fig, ax = plt.subplots(figsize=(5.5, 4))
            im = ax.imshow(pv.values, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(pv.columns)))
            ax.set_xticklabels(pv.columns)
            ax.set_yticks(range(len(pv.index)))
            ax.set_yticklabels(pv.index)
            for i in range(pv.shape[0]):
                for j in range(pv.shape[1]):
                    if np.isfinite(pv.values[i, j]):
                        ax.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
            fig.colorbar(im, ax=ax)
            ax.set_title("F3 vs Baselines: median Spearman within cohort")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "fig_f3_vs_baseline_spearman.png"), dpi=160)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Export F3 report tables and optional plots")
    ap.add_argument("--scores", default="artifacts/f3/f3_scores.csv")
    ap.add_argument("--clusters", default="artifacts/f3/f3_clusters.csv")
    ap.add_argument("--out_dir", default="artifacts/f3/report_tables")
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()
    export_tables(args.scores, args.clusters, args.out_dir, make_plots=args.plots)
    print(f"Exported report tables -> {args.out_dir}/")


if __name__ == "__main__":
    main()
