#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Section 2: Cluster Stability (ARI), Centroid Similarity, Naming Packet,
20-Paper Validation Sheet/Scorer, and Sensitivity Analysis across k.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from f3.config import NAME_STOP, short
from f3.data import read_table
from f3.scoring import mean_pct, pct_group
from scripts.eval_gold import eval_tier1, eval_tier2, eval_tier3


def _merge_tiny(Z, lab, min_cluster=10):
    for _ in range(5):
        sizes = np.bincount(lab, minlength=lab.max() + 1)
        tiny = np.where(sizes < max(min_cluster, int(0.003 * len(Z))))[0]
        if len(tiny) == 0 or len(tiny) == len(sizes):
            break
        cent = normalize(
            np.vstack(
                [Z[lab == j].mean(0) if sizes[j] else np.zeros(Z.shape[1]) for j in range(len(sizes))]
            )
        )
        keep = np.setdiff1d(np.arange(len(sizes)), tiny)
        for j in tiny:
            m = lab == j
            lab[m] = keep[np.argmax(Z[m] @ cent[keep].T, axis=1)]
        _, lab = np.unique(lab, return_inverse=True)
    return lab


def _fit_kmeans(Z, fit_mask, k, seed, min_cluster=10):
    Zf = Z[fit_mask]
    km = (
        MiniBatchKMeans(k, n_init=5, batch_size=8192, random_state=seed)
        if len(Zf) > 150000
        else KMeans(k, n_init=10, random_state=seed)
    )
    km.fit(Zf)
    lab = km.predict(Z)
    return _merge_tiny(Z, lab, min_cluster=min_cluster)


def _load_texts_and_fit_mask(scores_df, has_emb, papers_path=None):
    in_corp = scores_df["in_corpus"].fillna(False).astype(bool).to_numpy()
    titles = scores_df["title"].fillna("").astype(str).to_numpy()
    if papers_path and os.path.exists(papers_path):
        P = read_table(papers_path, "papers").drop_duplicates("paperId")
        abs_map = dict(zip(P["paperId"].astype(str), P.get("abstract", pd.Series([""] * len(P))).fillna("").astype(str)))
        absts = np.array([abs_map.get(str(pid), "") for pid in scores_df["paperId"].astype(str)], dtype=object)
        texts = np.array([(t + ". " + a).strip() for t, a in zip(titles, absts)], dtype=object)
        abs_len = np.array([len(a) for a in absts])
        fit_mask_full = has_emb & in_corp & (abs_len >= 50)
    else:
        texts = titles.astype(object)
        fit_mask_full = has_emb & in_corp

    idx = np.where(has_emb)[0]
    fit_m = fit_mask_full[idx]
    if fit_m.sum() < 50:
        fit_m = in_corp[idx] if in_corp[idx].sum() >= 50 else np.ones(len(idx), dtype=bool)
    return idx, fit_m, texts


def run_ari_stability(Z, fit_m, in_corp_idx, k, seeds, min_cluster=10):
    labs = [_fit_kmeans(Z, fit_m, k, sd, min_cluster=min_cluster) for sd in seeds]
    n_s = len(seeds)
    mat_all = np.eye(n_s, dtype=float)
    mat_corp = np.eye(n_s, dtype=float)
    pair_all, pair_corp = [], []
    for i in range(n_s):
        for j in range(i + 1, n_s):
            a_all = float(adjusted_rand_score(labs[i], labs[j]))
            a_corp = float(adjusted_rand_score(labs[i][in_corp_idx], labs[j][in_corp_idx]))
            mat_all[i, j] = mat_all[j, i] = a_all
            mat_corp[i, j] = mat_corp[j, i] = a_corp
            pair_all.append(a_all)
            pair_corp.append(a_corp)
    return {
        "k": int(k),
        "seeds": [int(s) for s in seeds],
        "final_ks": [int(l.max() + 1) for l in labs],
        "ari_all_mean": float(np.mean(pair_all)) if pair_all else 1.0,
        "ari_all_min": float(np.min(pair_all)) if pair_all else 1.0,
        "ari_corpus_mean": float(np.mean(pair_corp)) if pair_corp else 1.0,
        "ari_corpus_min": float(np.min(pair_corp)) if pair_corp else 1.0,
        "matrix_corpus": mat_corp.tolist(),
        "matrix_all": mat_all.tolist(),
    }


def compute_centroid_similarity(Z, lab):
    k = int(lab.max() + 1)
    cent = normalize(
        np.vstack(
            [Z[lab == j].mean(0) if np.any(lab == j) else np.zeros(Z.shape[1]) for j in range(k)]
        )
    )
    sim = cent @ cent.T
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            rows.append({"cluster_a": i, "cluster_b": j, "cosine_similarity": float(sim[i, j])})
    return pd.DataFrame(rows).sort_values("cosine_similarity", ascending=False)


def build_naming_packet_and_validation(
    scores_df, clusters, E_full, texts, out_dir, top_terms=18, n_val=20, seed=42
):
    k = int(clusters.max() + 1)
    in_corp = scores_df["in_corpus"].fillna(False).astype(bool).to_numpy()
    year = pd.to_numeric(scores_df["year"], errors="coerce").to_numpy()

    docs = []
    for j in range(k):
        mc = (clusters == j) & in_corp
        if not np.any(mc):
            mc = clusters == j
        docs.append(" ".join(texts[mc]).lower())

    cv = CountVectorizer(
        ngram_range=(1, 2),
        stop_words=list(NAME_STOP),
        max_features=150000,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
    )
    X = cv.fit_transform(docs).astype(np.float64)
    vocab = np.array(cv.get_feature_names_out())
    tf = normalize(X, norm="l1")
    tot = np.asarray(X.sum(0)).ravel()
    idf = np.log(1 + X.sum() / k / np.maximum(tot, 1))
    score = tf.multiply(idf).tocsr()

    rng = np.random.RandomState(seed)
    packet = []
    val_rows = []
    md_lines = ["# Cluster Naming Packet", ""]

    for j in range(k):
        r = score.getrow(j)
        order = np.argsort(-r.data)
        kw_all, kw_bi = [], []
        for t in vocab[r.indices[order]]:
            if any(t in s or s in t for s in kw_all):
                continue
            kw_all.append(t)
            if " " in t:
                kw_bi.append(t)
            if len(kw_all) == top_terms:
                break

        m_all = np.where(clusters == j)[0]
        m_corp = m_all[in_corp[m_all]]
        pool = m_corp if len(m_corp) else m_all

        cen = E_full[pool].mean(0)
        cen /= np.linalg.norm(cen) + 1e-12
        near_idx = pool[np.argsort(-(E_full[pool] @ cen))[:10]]
        rand_idx = rng.choice(pool, size=min(10, len(pool)), replace=False)
        indeg_vals = scores_df["indeg"].to_numpy(dtype=float)[pool]
        cited_idx = pool[np.argsort(-indeg_vals)[:10]]

        def _fmt_list(idxs):
            return [
                {
                    "paperId": str(scores_df["paperId"].iloc[i]),
                    "year": None if np.isnan(year[i]) else int(year[i]),
                    "venue": str(scores_df["venue"].iloc[i]),
                    "indeg": int(scores_df["indeg"].iloc[i]),
                    "title": str(scores_df["title"].iloc[i]),
                }
                for i in idxs
            ]

        v_counts = (
            scores_df.iloc[pool]["venue"].fillna("").astype(str).replace("", "(unknown)").value_counts().head(8).to_dict()
        )
        y_series = pd.Series(year[pool]).dropna().astype(int)
        y_counts = y_series.value_counts().sort_index().tail(10).to_dict()

        cname = str(scores_df.loc[clusters == j, "cluster_name"].iloc[0]) if np.any(clusters == j) else f"C{j}"
        info = {
            "cluster": j,
            "current_name": cname,
            "size_all": int(len(m_all)),
            "n_corpus": int(len(m_corp)),
            "year_median_all": float(np.nanmedian(year[m_all])) if np.isfinite(year[m_all]).any() else None,
            "year_median_corpus": float(np.nanmedian(year[pool])) if np.isfinite(year[pool]).any() else None,
            "keywords": kw_all,
            "bigram_keywords": kw_bi,
            "top_venues": {str(k_): int(v) for k_, v in v_counts.items()},
            "recent_years": {str(k_): int(v) for k_, v in y_counts.items()},
            "nearest_10": _fmt_list(near_idx),
            "random_10": _fmt_list(rand_idx),
            "most_cited_10": _fmt_list(cited_idx),
        }
        packet.append(info)

        md_lines.append(f"## Cluster C{j} (`{cname}`)")
        md_lines.append(
            f"- Size: {info['size_all']} total | {info['n_corpus']} corpus | "
            f"Median year (corpus): {info['year_median_corpus']}"
        )
        md_lines.append(f"- Top keywords ({len(kw_all)}): {', '.join(kw_all)}")
        md_lines.append(f"- Top venues (corpus): {info['top_venues']}")
        md_lines.append("- 10 Nearest to Centroid:")
        for p in info["nearest_10"]:
            md_lines.append(f"  - [{p['year']}] ({p['venue']}, indeg={p['indeg']}) {short(p['title'], 100)}")
        md_lines.append("- 10 Random Corpus Papers:")
        for p in info["random_10"]:
            md_lines.append(f"  - [{p['year']}] ({p['venue']}, indeg={p['indeg']}) {short(p['title'], 100)}")
        md_lines.append("- 10 Most-Cited Corpus Papers:")
        for p in info["most_cited_10"]:
            md_lines.append(f"  - [{p['year']}] ({p['venue']}, indeg={p['indeg']}) {short(p['title'], 100)}")
        md_lines.append("")

        val_pick = rng.choice(pool, size=min(n_val, len(pool)), replace=False)
        for i in val_pick:
            val_rows.append(
                {
                    "cluster": j,
                    "cluster_name": cname,
                    "paperId": str(scores_df["paperId"].iloc[i]),
                    "year": None if np.isnan(year[i]) else int(year[i]),
                    "venue": str(scores_df["venue"].iloc[i]),
                    "title": str(scores_df["title"].iloc[i]),
                    "is_match_0_1": "",
                }
            )

    with open(os.path.join(out_dir, "cluster_naming_packet.json"), "w", encoding="utf-8") as f:
        json.dump(packet, f, indent=2)
    with open(os.path.join(out_dir, "cluster_naming_packet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    pd.DataFrame(val_rows).to_csv(os.path.join(out_dir, "cluster_naming_validation.csv"), index=False)


def score_naming_validation(csv_path):
    df = pd.read_csv(csv_path)
    vals = pd.to_numeric(df["is_match_0_1"], errors="coerce")
    valid = df[vals.isin([0, 1])].copy()
    valid["match"] = vals[vals.isin([0, 1])].astype(int)
    per_cluster = (
        valid.groupby(["cluster", "cluster_name"])["match"]
        .agg(n="count", n_match="sum", accuracy="mean")
        .reset_index()
    )
    overall = float(valid["match"].mean()) if len(valid) else float("nan")
    return {"n_scored": int(len(valid)), "overall_accuracy": overall, "per_cluster": per_cluster.to_dict(orient="records")}


def recompute_cohort_for_clusters(scores_df, clusters_full, w_auth=0.5, min_cohort=30):
    yr = pd.to_numeric(scores_df["year"], errors="coerce").to_numpy(dtype=float)
    has_yr = ~np.isnan(yr)
    in_corp = scores_df["in_corpus"].fillna(False).astype(bool).to_numpy()
    base = (scores_df["status"].astype(str).to_numpy() == "eligible") & in_corp

    cdf = pd.DataFrame({"y": yr, "c": clusters_full, "b": base.astype(int)})
    csize = np.nan_to_num(cdf.groupby(["y", "c"])["b"].transform("sum").to_numpy(dtype=float))
    ysize = np.nan_to_num(cdf.groupby("y")["b"].transform("sum").to_numpy(dtype=float))
    lvl1 = base & has_yr & (clusters_full >= 0) & (csize >= min_cohort)
    lvl2 = base & has_yr & ~lvl1 & (ysize >= min_cohort)

    auth_cols = [scores_df[c].to_numpy(dtype=float) for c in ("indeg", "pagerank", "hits_auth", "kcore")]
    found_cols = [scores_df[c].to_numpy(dtype=float) for c in ("breadth_disp", "longevity", "desc_core")]

    def _cohort(cols):
        s1 = mean_pct([pct_group(np.where(base, x, np.nan), [yr, clusters_full]) for x in cols])
        s2 = mean_pct([pct_group(np.where(base, x, np.nan), yr) for x in cols])
        return np.where(lvl1, s1, np.where(lvl2, s2, np.nan))

    ac = _cohort(auth_cols)
    fc = _cohort(found_cols)
    s_cohort = w_auth * ac + (1 - w_auth) * fc
    cohort_level = np.where(lvl1, "year_x_cluster", np.where(lvl2, "year_only", np.where(base, "insufficient_cohort", "not_ranked")))
    return s_cohort, cohort_level, lvl1, lvl2, base


def run_k_sensitivity(scores_df, Z, idx, fit_m, in_corp_idx, ks, seed=42, min_cluster=10, gold_dir=None, n_boot=500):
    n = len(scores_df)
    yr = pd.to_numeric(scores_df["year"], errors="coerce").to_numpy(dtype=float)
    rng = np.random.RandomState(seed)
    ssc = rng.choice(in_corp_idx, size=min(len(in_corp_idx), 8000), replace=False)

    t1_pids, t2_pids, t3_df = None, None, None
    if gold_dir and os.path.exists(gold_dir):
        t1 = pd.read_csv(os.path.join(gold_dir, "f3_tot_awards.csv"))
        t2 = pd.read_csv(os.path.join(gold_dir, "f3_best_papers.csv"))
        t3 = pd.read_csv(os.path.join(gold_dir, "f3_oral_vs_poster.csv"))
        t1_pids = set(t1["paper_id"].astype(str))
        t2_pids = set(t2["paper_id"].astype(str)) - t1_pids
        t3_df = t3[t3["tier"].isin({"Oral", "Spotlight", "Highlight", "Poster"})].copy()
        t3_df = t3_df[~t3_df["paper_id"].astype(str).isin(t1_pids | t2_pids)].copy()

    rows = []
    for k_req in ks:
        lab = _fit_kmeans(Z, fit_m, k_req, seed, min_cluster=min_cluster)
        k_final = int(lab.max() + 1)
        sil = float(silhouette_score(Z[ssc], lab[ssc], metric="cosine")) if len(np.unique(lab[ssc])) >= 2 else float("nan")
        db = float(davies_bouldin_score(Z[ssc], lab[ssc])) if len(np.unique(lab[ssc])) >= 2 else float("nan")

        clusters_full = np.full(n, -1, dtype=np.int64)
        clusters_full[idx] = lab
        s_coh, coh_lvl, lvl1, lvl2, base = recompute_cohort_for_clusters(scores_df, clusters_full)
        ok = base & ~np.isnan(s_coh) & ~np.isnan(yr)
        rho_yr = float(spearmanr(yr[ok], s_coh[ok])[0]) if ok.sum() > 3 else float("nan")

        row = {
            "k_requested": int(k_req),
            "k_final": k_final,
            "silhouette_corpus": sil,
            "davies_bouldin_corpus": db,
            "pct_year_x_cluster": float(100.0 * lvl1.sum() / max(int(base.sum()), 1)),
            "n_year_x_cluster": int(lvl1.sum()),
            "n_year_only": int(lvl2.sum()),
            "cohort_rho_year": rho_yr,
        }

        if t1_pids is not None:
            tmp = scores_df.copy()
            tmp["cluster"] = clusters_full
            tmp["S_seminal_cohort"] = s_coh
            tmp["cohort_level"] = coh_lvl
            r1 = eval_tier1(tmp, t1_pids, base, n_boot=n_boot, seed=seed)
            r2 = eval_tier2(tmp, t2_pids, base, n_boot=n_boot, seed=seed)
            r3 = eval_tier3(tmp, t3_df, base, n_boot=n_boot, seed=seed)
            row["t1_cohort_med_pct"] = r1["metrics"]["S_seminal_cohort"]["median_percentile"]
            row["t2_cohort_med_pct"] = r2["metrics"]["S_seminal_cohort"]["median_percentile"]
            row["t3_cohort_pooled_auc"] = r3["metrics"]["S_seminal_cohort"]["pooled_auc"]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Analyze F3 clusters: ARI, naming packet, validation, k-sensitivity")
    ap.add_argument("--scores", default="f3_final/f3_scores.csv")
    ap.add_argument("--cluster_state", default="f3_final/cluster_state.npz")
    ap.add_argument("--papers", default=None, help="optional papers_final.jsonl for exact abs_len >= 50 mask")
    ap.add_argument("--out_dir", default="f3_final/cluster_analysis")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 13, 99, 2025])
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--min_cluster", type=int, default=10)
    ap.add_argument("--gold_dir", default=None)
    ap.add_argument("--score_validation", default=None, help="path to filled cluster_naming_validation.csv")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.score_validation:
        res = score_naming_validation(args.score_validation)
        with open(os.path.join(args.out_dir, "cluster_naming_accuracy.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
        return

    scores_df = pd.read_csv(args.scores)
    with np.load(args.cluster_state, allow_pickle=True) as z:
        clusters = z["cluster"].astype(np.int64)
        E_full = z["E"].astype(np.float32)
        has_emb = z["has_emb"].astype(bool)

    if len(scores_df) != len(clusters):
        raise SystemExit(
            f"f3_scores.csv ({len(scores_df)}) khong khop cluster_state ({len(clusters)}). "
            "Luu y: f3_scores.csv thuong duoc sort theo S_seminal -> script tu dong sap lai theo thu tu paperId!"
        )
    # Align scores_df row order with cluster_assignments.csv if present
    assign_path = os.path.join(os.path.dirname(os.path.abspath(args.cluster_state)), "cluster_assignments.csv")
    if os.path.exists(assign_path):
        assign = pd.read_csv(assign_path)
        scores_df = (
            assign[["paperId"]]
            .merge(scores_df, on="paperId", how="left")
        )

    idx, fit_m, texts = _load_texts_and_fit_mask(scores_df, has_emb, papers_path=args.papers)
    Z = normalize(E_full[idx]).astype(np.float32)
    in_corp_idx = np.where(scores_df["in_corpus"].fillna(False).astype(bool).to_numpy()[idx])[0]

    # 1. Centroid similarity of current clustering
    sim_df = compute_centroid_similarity(Z, clusters[idx])
    sim_df.to_csv(os.path.join(args.out_dir, "cluster_centroid_similarity.csv"), index=False)

    # 2. Naming packet + 20-paper validation sheet
    build_naming_packet_and_validation(scores_df, clusters, E_full, texts, args.out_dir)

    # 3. Multi-seed ARI stability
    k_cur = int(clusters.max() + 1)
    ari = run_ari_stability(Z, fit_m, in_corp_idx, k_cur, args.seeds, min_cluster=args.min_cluster)
    with open(os.path.join(args.out_dir, "cluster_stability_ari.json"), "w", encoding="utf-8") as f:
        json.dump(ari, f, indent=2)

    # 4. k-sensitivity
    sens = run_k_sensitivity(
        scores_df,
        Z,
        idx,
        fit_m,
        in_corp_idx,
        args.ks,
        seed=args.seeds[0],
        min_cluster=args.min_cluster,
        gold_dir=args.gold_dir,
    )
    with open(os.path.join(args.out_dir, "k_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(sens, f, indent=2)
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(os.path.join(args.out_dir, "k_sensitivity.csv"), index=False)
    print("ARI stability (corpus):", f"mean={ari['ari_corpus_mean']:.4f}, min={ari['ari_corpus_min']:.4f}")
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()
