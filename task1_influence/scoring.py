"""Score computation (S_seminal, S_seminal_cohort, S_window), diagnostics, gold smoke eval, and audit export."""

import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from task1_influence.config import log, log_stats, section, short


def pct_global(x, mask=None):
    """Percentile rank in (0, 1] over the selected mask."""
    s = pd.Series(x, dtype=float)
    if mask is not None:
        s = s.where(mask)
    return s.rank(pct=True).values


def pct_group(x, keys):
    """Within-group percentile rank in (0, 1]."""
    return pd.Series(x, dtype=float).groupby(keys).rank(pct=True).values


def mean_pct(cols):
    """Row-wise nanmean across component percentile arrays."""
    arr = np.vstack(cols)
    n = np.isfinite(arr).sum(axis=0)
    return np.divide(np.nansum(arr, axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)


def score_cohorts(yr, cluster, base, authority, foundation, min_cohort=30):
    """Rank eligible papers within year and topic, falling back to year alone."""
    has_year = np.isfinite(yr)
    cdf = pd.DataFrame({"y": yr, "c": cluster, "b": base.astype(int)})
    csize = np.nan_to_num(cdf.groupby(["y", "c"])["b"].transform("sum").values.astype(float))
    ysize = np.nan_to_num(cdf.groupby("y")["b"].transform("sum").values.astype(float))
    valid_c = base & has_year & (cluster >= 0)
    lvl1 = valid_c & (csize >= min_cohort)
    lvl2 = base & has_year & ~lvl1 & (ysize >= min_cohort)
    keys1, keys2 = [yr, cluster], yr

    def cohort_score(cols):
        s1_ = mean_pct([pct_group(np.where(base, x, np.nan), keys1) for x in cols])
        s2_ = mean_pct([pct_group(np.where(base, x, np.nan), keys2) for x in cols])
        return np.where(lvl1, s1_, np.where(lvl2, s2_, np.nan))

    level = np.where(
        lvl1, "year_x_cluster",
        np.where(lvl2, "year_only", np.where(base, "insufficient_cohort", "not_ranked")),
    )
    return cohort_score(authority), cohort_score(foundation), level, csize[valid_c]


def print_top(df, score_col, n, title, extra=()):
    """Print top-n rows sorted by score_col to the F3 log."""
    log.info(f"\n  --- {title} ---")
    d = df.dropna(subset=[score_col]).sort_values(score_col, ascending=False).head(n)
    cols = ["year", score_col] + list(extra)
    for rank, (_, r) in enumerate(d.iterrows(), 1):
        vals = " ".join(
            (
                (f"{r[c]:.3f}" if not pd.isna(r[c]) else " n/a ")
                if isinstance(r[c], (float, np.floating))
                else str(r[c])
            )
            for c in cols[1:]
        )
        log.info(
            f"  {rank:>3}. [{int(r['year']) if not np.isnan(r['year']) else '----'}] {short(r['title'], 58):<58} "
            f"| {vals} | C{int(r['cluster'])} {'' if r['in_corpus'] else '(ngoai corpus)'}"
        )


def compute_scores_and_diagnostics(nodes, metrics, auth, elig_w, cluster, ctab, obs_year, args):
    """Compute F3 scores, log Section 6-9 diagnostics, and return the full output DataFrame."""
    n = len(nodes)
    k = len(ctab)
    yr = nodes.year.values.astype(float)
    has_year = ~np.isnan(yr)
    in_corpus = nodes.in_corpus.values
    indeg = auth["indeg"]
    outdeg = auth["outdeg"]
    pr = auth["pagerank"]
    hub_auth = auth["hits_auth"]
    kcore = auth["kcore"]

    # Status & survey flags
    age = obs_year - yr
    status = np.where(
        ~has_year,
        "no_year",
        np.where(
            age < args.min_age,
            "too_recent",
            np.where(indeg < args.min_citers, "low_evidence", "eligible"),
        ),
    )
    pat = re.compile(
        r"\b(a survey|survey of|a review|review of|comprehensive overview|literature review|taxonomy of|a survey on)\b",
        re.I,
    )
    t_match = np.array([bool(pat.search(t)) for t in nodes.title.values])
    is_survey = t_match & ((outdeg >= 15) | (~in_corpus))

    base = (status == "eligible") & in_corpus
    indeg_w = metrics["indeg_W"].values
    sindeg_w = metrics["strong_indeg_W"].values
    bd_w = metrics["breadth_W"].values
    long_w = metrics["longevity_W"].values
    desc_core_w = metrics["desc_core_W"].values
    base_w = elig_w & (indeg_w >= args.min_citers) & (status != "no_year") & in_corpus

    section("6. THONG KE CAC CHI SO & TUONG QUAN (E1)")
    log.info("  [Tren toan bo node]")
    for col in metrics.columns:
        log_stats(col, metrics[col].values)
    log.info("\n  [Chi tren node corpus eligible (base)]")
    for col in metrics.columns:
        log_stats(col, metrics[col].values[base])

    main_cols = [
        "indeg",
        "pagerank",
        "hits_auth",
        "kcore",
        args.breadth_metric,
        "longevity",
        args.desc_metric,
    ]
    log.info("\n  Spearman giua cac chi so (tren corpus eligible):")
    log.info("\n" + metrics.loc[base, main_cols].corr(method="spearman").round(3).to_string())
    log.info("\n  Tuong quan giua cac bien the descendants / breadth (tren corpus eligible):")
    log.info(
        "\n"
        + metrics.loc[
            base,
            [
                "desc_2hop_all",
                "desc_core",
                "credit_evidence",
                "credit_frac",
                "pagerank",
                "breadth_disp",
                "breadth_entropy",
                "breadth_nclusters",
            ],
        ]
        .corr(method="spearman")
        .round(3)
        .to_string()
    )

    log.info(
        "\n  Trang thai (toan bo): "
        + ", ".join(f"{s}={int((status == s).sum())}" for s in np.unique(status))
        + f" | nghi la survey: {int(is_survey.sum())}"
    )
    log.info(
        "  Trang thai (chi corpus): "
        + ", ".join(f"{s}={int(((status == s) & in_corpus).sum())}" for s in np.unique(status))
        + f" | eligible_global={int(base.sum())} | eligible_window={int(base_w.sum())}"
        + f" | nghi la survey (corpus): {int((is_survey & in_corpus).sum())}"
    )

    section("7. TINH DIEM S_seminal / S_seminal_cohort / S_window")
    log.info(
        f"  CO SO XEP HANG (phan vi): chi {int(base.sum())}/{int(in_corpus.sum())} node corpus 'eligible' "
        f"(tong node={n}; co nam, tuoi >= {args.min_age}, >= {args.min_citers} citer). "
        "Node khac (bao gom outside): diem = NaN"
    )
    bmain = metrics[args.breadth_metric].values
    dmain = metrics[args.desc_metric].values
    log.info(f"  breadth chinh = {args.breadth_metric} | descendants chinh = {args.desc_metric}")
    zf = float((dmain[base] == 0).mean()) if base.any() else 1.0
    log.info(
        f"  ti le bai 'eligible' co descendants = 0: {100 * zf:.1f}%"
        + (
            "  <-- CANH BAO: qua thua, can nhac --desc_metric credit_evidence hoac ha --q_pos"
            if zf > 0.5
            else ""
        )
    )

    comp = {
        "indeg": indeg,
        "pagerank": pr,
        "hits_auth": hub_auth,
        "kcore": kcore,
        "breadth": bmain,
        "longevity": metrics["longevity"].values,
        "descendants": dmain,
    }
    AUTH = ("indeg", "pagerank", "hits_auth", "kcore")
    FOUND = ("breadth", "longevity", "descendants")
    Ag = mean_pct([pct_global(comp[x], base) for x in AUTH])
    Fg = mean_pct([pct_global(comp[x], base) for x in FOUND])
    S_global = np.where(base, args.w_auth * Ag + (1 - args.w_auth) * Fg, np.nan)
    ok_af = base & ~np.isnan(Ag) & ~np.isnan(Fg)
    log.info(
        f"  Spearman(A_authority, F_foundation) tren node eligible = {spearmanr(Ag[ok_af], Fg[ok_af])[0]:.3f} "
        "(thap = hai nhom bo sung cho nhau; cao = Foundation chi lap lai Authority)"
    )

    Ac, Fc, cohort_level, cohort_sizes = score_cohorts(
        yr, cluster, base, [comp[x] for x in AUTH], [comp[x] for x in FOUND], args.min_cohort
    )
    S_cohort = args.w_auth * Ac + (1 - args.w_auth) * Fc
    lvl1, lvl2 = cohort_level == "year_x_cluster", cohort_level == "year_only"
    n_base = max(int(base.sum()), 1)
    log.info(
        f"  cohort (chi dem node eligible): year_x_cluster={int(lvl1.sum())} ({100*lvl1.sum()/n_base:.1f}%), "
        f"year_only={int(lvl2.sum())} (cohort(nam,cum) < {args.min_cohort} bai -> gop theo nam), "
        f"insufficient={int((base & ~lvl1 & ~lvl2).sum())}"
    )
    log_stats("kich thuoc cohort(nam,cum)", cohort_sizes)

    W = args.window
    log.info(
        f"  S_window: {int(base_w.sum())} bai trong corpus du cua so {W} nam va indeg_W >= {args.min_citers}; "
        f"phan vi tinh CHUNG tren cac bai nay (moi bai co dung {W} nam quan sat)"
    )
    Aw = mean_pct([pct_global(indeg_w, base_w), pct_global(sindeg_w, base_w)])
    Fw_ = mean_pct(
        [
            pct_global(bd_w, base_w),
            pct_global(long_w, base_w),
            pct_global(desc_core_w.astype(float), base_w),
        ]
    )
    S_window = np.where(base_w, args.w_auth * Aw + (1 - args.w_auth) * Fw_, np.nan)

    out = nodes[["paperId", "title", "year", "venue", "in_corpus"]].copy()
    out["cluster"] = cluster
    out["cluster_name"] = [
        ctab.display_name.values[x] if x >= 0 else "(khong co van ban)" for x in cluster
    ]
    for col in metrics.columns:
        out[col] = metrics[col].values
    out["A_authority"] = np.where(base, Ag, np.nan)
    out["F_foundation"] = np.where(base, Fg, np.nan)
    out["A_cohort"] = np.where(lvl1 | lvl2, Ac, np.nan)
    out["F_cohort"] = np.where(lvl1 | lvl2, Fc, np.nan)
    out["A_window"] = np.where(base_w, Aw, np.nan)
    out["F_window"] = np.where(base_w, Fw_, np.nan)
    out["S_seminal"] = S_global
    out["S_seminal_cohort"] = S_cohort
    out["S_window"] = S_window
    out["rank_S_seminal"] = pd.Series(S_global).rank(ascending=False).values
    out["rank_S_cohort"] = pd.Series(S_cohort).rank(ascending=False).values
    out["rank_S_window"] = pd.Series(S_window).rank(ascending=False).values

    ckey = np.where(lvl1, 1, np.where(lvl2, 2, 0))
    crp = np.full(n, np.nan)
    for lv, keys in ((1, [yr, cluster]), (2, yr)):
        sel = ckey == lv
        if sel.any():
            r_ = (
                pd.Series(np.where(base, S_cohort, np.nan))
                .groupby(keys)
                .rank(ascending=False, pct=True)
                .values
            )
            crp[sel] = r_[sel]
    out["cohort_rank_pct"] = crp
    out["status"] = np.where(in_corpus, status, "outside")
    out["cohort_level"] = cohort_level
    out["window_eligible"] = base_w
    out["is_survey_suspect"] = is_survey

    hi = 0.9
    q = np.full(n, "n/a", dtype=object)
    okq = ~np.isnan(S_global) & ~np.isnan(S_cohort)
    q[okq] = np.select(
        [
            (S_global[okq] >= hi) & (S_cohort[okq] >= hi),
            (S_global[okq] >= hi),
            (S_cohort[okq] >= hi),
        ],
        ["foundational_both", "classic_by_age", "cohort_star"],
        "regular",
    )
    out["quadrant"] = q
    out["cited_by_in_set_given"] = nodes.cited_by_in_set.values

    # Section 8: Age bias diagnostics
    section("8. KIEM TRA THIEN KIEN TUOI (Spearman(nam xuat ban, chi so); gan 0 = it phu thuoc tuoi)")
    mk = base

    def sr(x):
        a_, b_ = yr[mk], np.asarray(x, float)[mk]
        g = ~np.isnan(b_)
        return spearmanr(a_[g], b_[g])[0] if g.sum() > 3 else np.nan

    log.info(f"  (tren {int(mk.sum())} node corpus eligible)")
    for nm, x in (
        ("in-degree", indeg),
        ("pagerank", pr),
        ("hits_auth", hub_auth),
        ("k-core", kcore),
        (f"breadth ({args.breadth_metric})", bmain),
        ("breadth_disp", metrics["breadth_disp"].values),
        ("breadth_entropy", metrics["breadth_entropy"].values),
        ("breadth_nclusters", metrics["breadth_nclusters"].values),
        ("longevity (cong don)", metrics["longevity"].values),
        (f"descendants ({args.desc_metric})", dmain),
        ("A_authority", out["A_authority"].values),
        ("F_foundation", out["F_foundation"].values),
        ("S_seminal (toan corpus)", S_global),
        ("S_seminal_cohort", S_cohort),
    ):
        log.info(f"  {nm:<30} rho(year) = {sr(x):+.3f}")
    gw = ~np.isnan(S_window)
    if gw.sum() > 3:
        log.info(
            f"  {'S_window (W nam dau doi)':<30} rho(year) = {spearmanr(yr[gw], S_window[gw])[0]:+.3f}  "
            f"(tren {int(gw.sum())} bai du cua so)"
        )
    el = out[(out.status == "eligible") & out.in_corpus]
    log.info(
        f"\n  Nam trung vi cua TOP-100 (nam trung vi cua node corpus eligible = {el.year.median():.0f}):"
    )
    for col in ("S_seminal", "S_seminal_cohort", "S_window"):
        t = out.dropna(subset=[col]).sort_values(col, ascending=False).head(100)
        log.info(
            f"    top-100 theo {col:<17}: nam trung vi = {t.year.median():.0f}, "
            f"ti le bai cu hon {obs_year - 10} = {100 * (t.year < obs_year - 10).mean():.0f}%"
        )

    # Section 9: Top lists
    section(f"9. TOP-{args.top_n} (khong gom survey nghi ngo; chi node corpus 'eligible')")
    pool = out[(out.status == "eligible") & (~out.is_survey_suspect)]
    pin = pool
    log.info(
        "  [cot cuoi cua moi dong: cac diem phu; C<k> = cum; '(ngoai corpus)' = bai nen tang ngoai chu de]"
    )
    print_top(
        pin,
        "S_seminal",
        args.top_n,
        "BAI TRONG CORPUS - theo S_seminal (toan corpus, con thien kiem tuoi)",
        ("S_seminal_cohort", "S_window"),
    )
    print_top(
        pin,
        "S_seminal_cohort",
        args.top_n,
        "BAI TRONG CORPUS - theo S_seminal_cohort (cung nam & cung cum)",
        ("S_seminal", "S_window"),
    )
    print_top(
        pin,
        "S_window",
        args.top_n,
        f"BAI TRONG CORPUS - theo S_window (chi {W} nam dau doi - cong bang tuoi)",
        ("S_seminal", "S_seminal_cohort"),
    )
    sv = out[(out.status != "no_year") & out.is_survey_suspect & out.S_seminal.notna()]
    if len(sv):
        print_top(sv, "S_seminal", min(10, len(sv)), "SURVEY nghi ngo (tach rieng)", ())
    log.info("\n  --- Phan bo goc phan tu (quadrant, tren corpus eligible) ---")
    log.info("  " + str(el.quadrant.value_counts().to_dict()))
    log.info("\n  --- Top 3 moi cum theo S_seminal_cohort ---")
    for j in range(k):
        sub = pin[pin.cluster == j].sort_values("S_seminal_cohort", ascending=False).head(3)
        log.info(f"  C{j} [{ctab.display_name.values[j]}]")
        for _, r in sub.iterrows():
            log.info(f"      - [{int(r.year)}] {short(r.title, 75)} (S_cohort={r.S_seminal_cohort:.3f})")

    return out


def eval_gold_titles_smoke(out, gold_titles_path):
    """Section 10 quick smoke evaluation against a plain-text list of gold titles."""
    if not gold_titles_path or not os.path.exists(gold_titles_path):
        return
    section("10. DOI CHIEU BAI GOLD (E1 smoke test)")
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
    with open(gold_titles_path, encoding="utf-8") as f:
        gold = [norm(x) for x in f.read().splitlines() if x.strip()]
    tn = out.title.map(norm)
    hit = out[tn.isin(set(gold))]
    hit_corp = hit[hit.in_corpus]
    log.info(
        f"  gold: {len(gold)} tieu de | khop trong du lieu: {len(hit)} "
        f"(trong corpus: {len(hit_corp)}, outside: {len(hit) - len(hit_corp)})"
    )
    elg = out[(out.status == "eligible") & out.in_corpus]
    for col in ("indeg", "pagerank", "A_authority", "F_foundation", "S_seminal", "S_seminal_cohort", "S_window"):
        rk = elg[col].rank(ascending=False, pct=True)
        g = rk[elg.index.isin(hit.index)].dropna()
        if len(g):
            log.info(
                f"  {col:<18}: n={len(g):<3d} | phan vi hang trung vi = {g.median():.3f} (cang nho cang tot) | "
                f"trong top-5%: {int((g <= 0.05).sum())}/{len(g)}"
            )
    gc = hit_corp.cohort_rank_pct.dropna()
    if len(gc):
        log.info(
            f"  {'cohort_rank_pct':<18}: n={len(gc):<3d} | phan vi hang TRONG COHORT trung vi = {gc.median():.3f} "
            f"| dau cohort (<=10%): {int((gc <= 0.10).sum())}/{len(gc)}  <- cach danh gia dung cho S_seminal_cohort"
        )
    for _, r in hit_corp.iterrows():
        log.info(
            f"    {short(r.title, 70)} | rank_S={r.rank_S_seminal:.0f} rank_cohort={r.rank_S_cohort:.0f} "
            f"cohort_pct={r.cohort_rank_pct:.2f}"
        )


def save_outputs_and_audit(out, ctab, nodes, cf, df_, ev, out_dir, args):
    """Section 11: Save f3_scores.csv, f3_clusters.csv, and stratified edge audit sample/key."""
    section("11. LUU KET QUA")
    os.makedirs(out_dir, exist_ok=True)
    k = len(ctab)
    out.sort_values(["S_seminal", "paperId"], ascending=[False, True]).to_csv(
        os.path.join(out_dir, "f3_scores.csv"), index=False
    )
    ctab = ctab.copy()
    ctab["mean_S_seminal"] = [
        out[(out.cluster == j) & (out.status == "eligible") & out.in_corpus].S_seminal.mean()
        for j in range(k)
    ]
    ctab.to_csv(os.path.join(out_dir, "f3_clusters.csv"), index=False)

    sample_path = os.path.join(out_dir, "edge_audit_sample.csv")
    key_path = os.path.join(out_dir, "edge_audit_key.csv")
    if getattr(args, "keep_existing_audit", False) and os.path.exists(sample_path) and os.path.exists(key_path):
        log.info(
            "  GIU NGUYEN edge_audit_sample.csv va edge_audit_key.csv hien co (--keep_existing_audit)."
        )
    else:
        rng = np.random.RandomState(args.seed)
        strong = ev["strong"]
        judge = (
            (nodes.abstract.str.len().values[cf] > 200)
            & (nodes.abstract.str.len().values[df_] > 200)
            & (ev["avail"] >= 2)
        )
        tiers = {
            "strong": judge & strong,
            "mid": judge & ~strong & (ev["npos"] == 1),
            "weak": judge & (ev["npos"] == 0),
        }
        log.info(
            f"  audit pool (abs_both>200 & avail>=2): strong={int(tiers['strong'].sum())}, "
            f"mid={int(tiers['mid'].sum())}, weak={int(tiers['weak'].sum())}"
        )
        rows, keyrows = [], []
        for tname, msk in tiers.items():
            idx = np.where(msk)[0]
            pick = rng.choice(idx, size=min(len(idx), args.audit_n // 3), replace=False) if len(idx) else []
            for e in pick:
                eid = len(rows)
                rows.append(
                    {
                        "edge_id": eid,
                        "cited_title": nodes.title.values[df_[e]],
                        "cited_abstract": nodes.abstract.values[df_[e]][:700],
                        "citing_title": nodes.title.values[cf[e]],
                        "citing_abstract": nodes.abstract.values[cf[e]][:700],
                        "label_uses_extends_background_compare_unsure": "",
                    }
                )
                keyrows.append(
                    {
                        "edge_id": eid,
                        "tier": tname,
                        "s1": ev["s1"][e],
                        "s2": ev["s2"][e],
                        "s3": ev["s3"][e],
                    }
                )
        if rows:
            # Do not encode the stratum in the identifier supplied to a judge.
            for idx, edge_id in enumerate(rng.permutation(len(rows))):
                rows[idx]["edge_id"] = keyrows[idx]["edge_id"] = int(edge_id)
            perm = rng.permutation(len(rows))
            pd.DataFrame(rows).iloc[perm].to_csv(sample_path, index=False)
            pd.DataFrame(keyrows).to_csv(key_path, index=False)
            log.info(
                f"  edge_audit_sample.csv ({len(rows)} canh, da tron, KHONG co diem) + edge_audit_key.csv (khoa tang)"
            )
            log.info(
                "  LUU Y: hay sao chep va dong bang 2 file audit nay sau lan chay cuoi truoc khi cham tay!"
            )

    log.info(f"  f3_scores.csv ({len(out)} dong), f3_clusters.csv ({k} cum), f3_run.log -> {out_dir}/")
    log.info("\nHOAN TAT.")
