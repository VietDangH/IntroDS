"""Graph authority metrics, 3-signal edge inheritance evidence, and foundation metrics."""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

from task1_influence.config import TOK, GENERIC_UNI, log, log_stats, section, timer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def pagerank(A, alpha=0.85, tol=1e-10, max_iter=300):
    """Directed PageRank on G_cite (citing -> cited)."""
    n = A.shape[0]
    out = np.asarray(A.sum(1)).ravel()
    dang = out == 0
    inv = np.where(out > 0, 1.0 / np.maximum(out, 1), 0.0)
    At = A.T.tocsr()
    r = np.full(n, 1.0 / n)
    err = 0.0
    it = 0
    for it in range(1, max_iter + 1):
        rn = alpha * (At @ (r * inv)) + alpha * r[dang].sum() / n + (1 - alpha) / n
        err = np.abs(rn - r).sum()
        r = rn
        if err < tol:
            break
    log.info(f"  PageRank: alpha={alpha}, {it} vong lap, sai so L1 cuoi = {err:.2e}")
    return r / r.sum()


def hits(A, tol=1e-10, max_iter=500):
    """HITS authority and hub scores on G_cite."""
    n = A.shape[0]
    h = np.ones(n) / np.sqrt(n)
    a = np.zeros(n)
    At = A.T.tocsr()
    err = 0.0
    it = 0
    for it in range(1, max_iter + 1):
        a_new = At @ h
        nrm = np.linalg.norm(a_new)
        a_new = a_new / nrm if nrm > 0 else a_new
        h = A @ a_new
        nrm = np.linalg.norm(h)
        h = h / nrm if nrm > 0 else h
        err = np.abs(a_new - a).sum()
        a = a_new
        if err < tol:
            break
    log.info(
        f"  HITS: {it} vong lap, sai so L1 cuoi = {err:.2e}"
        + ("  (CHUA hoi tu!)" if err >= tol else "")
    )
    return a, h


def core_numbers(U):
    """Batagelj-Zaversnik O(m) k-core decomposition on symmetric binary CSR U."""
    n = U.shape[0]
    indptr, indices = U.indptr.tolist(), U.indices.tolist()
    deg = np.diff(U.indptr).astype(np.int64)
    md = int(deg.max()) if n else 0
    order = np.argsort(deg, kind="stable")
    vert = order.tolist()
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    pos = pos.tolist()
    cnt = np.bincount(deg, minlength=md + 1)
    bin_start = np.concatenate([[0], np.cumsum(cnt)[:-1]]).tolist()
    deg = deg.tolist()
    for i in range(n):
        v = vert[i]
        dv = deg[v]
        for u in indices[indptr[v] : indptr[v + 1]]:
            du = deg[u]
            if du > dv:
                pu, pw = pos[u], bin_start[du]
                w = vert[pw]
                if u != w:
                    pos[u], pos[w] = pw, pu
                    vert[pu], vert[pw] = w, u
                bin_start[du] += 1
                deg[u] = du - 1
    return np.asarray(deg)


def ngrams_of_title(title):
    """Extract candidate 1/2/3-gram coined terms from a paper title."""
    toks = TOK.findall(title.lower())
    out = set()
    for n in (1, 2, 3):
        for i in range(len(toks) - n + 1):
            g = toks[i : i + n]
            if g[0] in ENGLISH_STOP_WORDS or g[-1] in ENGLISH_STOP_WORDS:
                continue
            if all(t in GENERIC_UNI for t in g) or any(t.isdigit() for t in g):
                continue
            if n == 1 and len(g[0]) < 6:
                continue
            out.add(" ".join(g))
    return out


def find_coined_terms(nodes, args):
    """Identify title n-grams appearing for the first time in each paper's publication year."""
    yr = nodes.year.values
    titles = nodes.title.values
    n = len(nodes)
    grams = [ngrams_of_title(t) if (t and not np.isnan(yr[i])) else set() for i, t in enumerate(titles)]
    first, df = {}, {}
    for i, gs in enumerate(grams):
        y = yr[i]
        for g in gs:
            df[g] = df.get(g, 0) + 1
            if g not in first or y < first[g]:
                first[g] = y
    years_sorted = np.sort(yr[~np.isnan(yr)])
    max_df = max(10, int(args.max_df_term * n))
    coined = [[] for _ in range(n)]
    n_with = 0
    for i, gs in enumerate(grams):
        if not gs:
            continue
        prior = int(np.searchsorted(years_sorted, yr[i], side="left"))
        if prior < args.min_prior_docs:
            continue
        cand = [g for g in gs if first[g] == yr[i] and df[g] <= max_df]
        if cand:
            cand.sort(key=lambda g: (-len(g.split()), -df[g], g))
            coined[i] = cand[: args.max_terms]
            n_with += 1
    log.info(
        f"  ung vien thuat ngu dat ra: {n_with} bai co >=1 ung vien (title-df <= {max_df}, "
        f"min_prior_docs={args.min_prior_docs}); chi co hieu luc neu >= {args.min_adopt} bai trich dan dung no"
    )
    return coined


def norm_text(s):
    """Normalize text for exact n-gram boundary matching."""
    return " " + " ".join(TOK.findall(s.lower())) + " "


def edge_evidence(nodes, c, d, A_bin, E, has_emb, outdeg, args):
    """Triangulate 3 inheritance signals (s1 semantic, s2 bibliographic coupling, s3 lexical adoption)."""
    n_nodes = len(nodes)
    section("4. BANG CHUNG KE THUA TRI THUC TREN TUNG CANH (tam giac hoa 3 tin hieu)")
    m = len(c)

    # s1: semantic - relative rank within citing paper's reference list
    cos = np.full(m, np.nan, dtype=np.float32)
    ok = has_emb[c] & has_emb[d]
    for s in range(0, m, 50000):
        sl = slice(s, s + 50000)
        cos[sl] = np.einsum("ij,ij->i", E[c[sl]], E[d[sl]])
    cos[~ok] = np.nan
    df = pd.DataFrame({"c": c, "cos": cos})
    g = df.groupby("c")["cos"]
    s1 = np.array(g.rank(pct=True).values, dtype=float, copy=True)
    s1[np.array(g.transform("count").values) < 3] = np.nan

    # s2: structure - Jaccard shared references
    shared = np.zeros(m)
    for s in range(0, m, 100000):
        sl = slice(s, s + 100000)
        X, Y = A_bin[c[sl]], A_bin[d[sl]]
        shared[sl] = np.asarray(X.multiply(Y).sum(1)).ravel()
    union = outdeg[c] + outdeg[d] - shared
    jac = np.where(union > 0, shared / np.maximum(union, 1), 0.0)
    ok2 = (outdeg[c] > 0) & (outdeg[d] > 0)
    s2 = np.full(m, np.nan)
    if ok2.any():
        s2[ok2] = rankdata(jac[ok2]) / ok2.sum()

    # s3: lexical - term adoption
    coined = find_coined_terms(nodes, args)
    hit_mask = np.zeros(m, dtype=np.int64)
    adopt = {}
    order = np.argsort(c, kind="stable")
    cs = c[order]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [m]])
    title, abst = nodes.title.values, nodes.abstract.values
    for st, en in zip(starts, ends):
        if st == en:
            continue
        eidx = order[st:en]
        v = c[eidx[0]]
        txt = None
        for e in eidx:
            terms = coined[d[e]]
            if not terms:
                continue
            if txt is None:
                txt = norm_text(title[v] + " " + abst[v])
            for j, t in enumerate(terms):
                if (" " + t + " ") in txt:
                    hit_mask[e] |= 1 << j
                    key = (int(d[e]), j)
                    adopt[key] = adopt.get(key, 0) + 1

    valid_mask = np.zeros(n_nodes, dtype=np.int64)
    for (u, j), cnt_ in adopt.items():
        if cnt_ >= args.min_adopt:
            valid_mask[u] |= 1 << j
    n_valid_nodes = int((valid_mask > 0).sum())
    log.info(f"  bai co >=1 thuat ngu duoc lan truyen (>= {args.min_adopt} citer dung): {n_valid_nodes}")
    vm = valid_mask[d]
    s3 = np.where(vm > 0, ((hit_mask & vm) > 0).astype(float), np.nan)

    p1 = s1 >= args.q_pos
    p2 = (s2 >= args.q_pos) & (shared >= 1)
    p3 = s3 == 1.0
    avail = (~np.isnan(s1)).astype(int) + (~np.isnan(s2)).astype(int) + (~np.isnan(s3)).astype(int)
    npos = np.nan_to_num(p1.astype(float)) + p2.astype(float) + p3.astype(float)
    strong = (avail >= 2) & (npos >= 2)
    mid_tier = (avail >= 2) & (~strong) & (npos == 1)
    weak_tier = (avail >= 2) & (npos == 0)
    insuff_tier = avail < 2

    sig = np.vstack([s1, s2, s3])
    score = np.divide(np.nansum(sig, axis=0), avail, out=np.full(m, 0.5), where=avail > 0)

    log.info(f"  so canh danh gia: {m}")
    for nm, s, p in (
        ("s1 semantic (rank trong ref-list)", s1, p1),
        ("s2 structure (Jaccard ref chung)", s2, p2),
        ("s3 lexical (term adoption)", s3, p3),
    ):
        a = ~np.isnan(s)
        n_avail = int(a.sum())
        n_pos = int(np.nansum(p & a))
        log.info(
            f"  {nm:<36} co du lieu: {n_avail}/{m} ({100 * n_avail / max(m, 1):5.1f}%) "
            f"| duong tinh: {n_pos}/{n_avail} ({100 * n_pos / max(n_avail, 1):5.1f}% trong so co du lieu)"
        )
    log.info(f"  phan bo so tin hieu co san (0/1/2/3): {np.bincount(avail, minlength=4).tolist()}")
    log.info(f"  phan bo so tin hieu duong tinh (0/1/2/3): {np.bincount(npos.astype(int), minlength=4).tolist()}")
    log.info(
        f"  phan tang canh tren G_flow (avail>=2={int((avail >= 2).sum())}): "
        f"strong={int(strong.sum())} ({100 * strong.sum() / max(m, 1):.2f}%) | "
        f"mid={int(mid_tier.sum())} ({100 * mid_tier.sum() / max(m, 1):.2f}%) | "
        f"weak={int(weak_tier.sum())} ({100 * weak_tier.sum() / max(m, 1):.2f}%) | "
        f"thieu_tin_hieu(<2)={int(insuff_tier.sum())} ({100 * insuff_tier.sum() / max(m, 1):.2f}%)"
    )
    log.info(
        f"  CANH STRONG (>=2 tin hieu duong tinh): {int(strong.sum())} = {100 * strong.sum() / max(m, 1):.2f}% tong canh "
        f"| tren canh co >=2 tin hieu: {100 * strong[avail >= 2].mean() if (avail >= 2).any() else 0:.2f}%"
    )
    log.info("  Spearman giua cac tin hieu (kiem tra co doc lap khong):")
    pair_df = pd.DataFrame({"s1_semantic": s1, "s2_structure": s2, "s3_lexical": s3})
    log.info("\n" + pair_df.corr(method="spearman").round(3).to_string())
    return {
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "shared": shared,
        "jac": jac,
        "avail": avail,
        "npos": npos,
        "strong": strong,
        "score": score,
        "cos": cos,
    }


def dispersion(F, E, has_emb, m):
    """Semantic dispersion of citing papers: 1 - average pairwise cosine with shrinkage."""
    he = has_emb.astype(np.float32)
    S = F @ (E * he[:, None])
    ne = np.asarray(F @ he).ravel().astype(np.float64)
    sq = np.einsum("ij,ij->i", S, S).astype(np.float64)
    ok = ne >= 2
    disp = np.full(len(ne), np.nan)
    disp[ok] = 1 - (sq[ok] - ne[ok]) / (ne[ok] * (ne[ok] - 1))
    prior = np.nansum(disp[ok] * ne[ok]) / max(ne[ok].sum(), 1)
    w = np.where(ok, ne, 0.0)
    shrunk = (w * np.nan_to_num(disp, nan=prior) + m * prior) / (w + m)
    return shrunk, disp, ne, prior


def reach_counts(F, hops, years, W=None, chunk=20000):
    """Unique descendants within `hops` steps (F[u,v]=1 if v cites u), optionally within (0, W] years."""
    n = F.shape[0]
    Fb = F.tocsr().astype(np.float32)
    Fb.data[:] = 1
    cnt = np.zeros(n, dtype=np.int64)
    cnt_w = np.zeros(n, dtype=np.int64)
    for s in range(0, n, chunk):
        R = Fb[s : s + chunk].tocsr()
        cur, reach = R, R.copy()
        for _ in range(2, hops + 1):
            cur = cur @ Fb
            if cur.nnz == 0:
                break
            cur.data[:] = 1
            reach = reach + cur
            reach.data[:] = 1
        cnt[s : s + chunk] = np.diff(reach.indptr)
        if W is not None:
            coo = reach.tocoo()
            u, z = coo.row + s, coo.col
            diff = years[z] - years[u]
            msk = (diff >= 1) & (diff <= W)
            cnt_w[s : s + len(R.indptr) - 1] = np.bincount(coo.row[msk], minlength=R.shape[0])
    return cnt, cnt_w


def credit_flow(n, cited, citing, w, gamma, tol=1e-9, max_iter=200):
    """Iterative credit-flow score along DAG edges."""
    M = sp.csr_matrix((w, (cited, citing)), shape=(n, n))
    f = np.zeros(n)
    err = 0.0
    it = 0
    for it in range(1, max_iter + 1):
        fn = M @ (1.0 + gamma * f)
        err = np.abs(fn - f).max()
        f = fn
        if err < tol:
            break
    log.info(f"    credit-flow gamma={gamma}: {it} vong lap, sai so max = {err:.2e}")
    return f


def per_citing_normalize(citing, e, floor=1e-3):
    """Normalize edge weights so each citing paper distributes unit total credit."""
    e = np.maximum(e, floor)
    tot = np.bincount(citing, weights=e)
    return e / tot[citing]


def compute_authority_metrics(c, d, n):
    """Compute Section 3 authority metrics on G_cite."""
    section("3. CHI SO AUTHORITY TREN G_cite")
    A = sp.csr_matrix((np.ones(len(c), dtype=np.float32), (c, d)), shape=(n, n))
    indeg = np.asarray(A.sum(0)).ravel()
    outdeg = np.asarray(A.sum(1)).ravel()
    log.info(f"  G_cite: {n} node, {A.nnz} canh")
    with timer("pagerank"):
        pr = pagerank(A)
    with timer("hits"):
        hub_auth, hub_hub = hits(A)
    with timer("k-core"):
        U = ((A + A.T) > 0).astype(np.int8).tocsr()
        U.setdiag(0)
        U.eliminate_zeros()
        kcore = core_numbers(U).astype(float)
    log.info(f"  k-core (do thi vo huong, {U.nnz // 2} canh): max core = {int(kcore.max())}")
    for nm, x in (
        ("in-degree", indeg),
        ("out-degree", outdeg),
        ("pagerank", pr),
        ("hits_authority", hub_auth),
        ("hits_hub", hub_hub),
        ("k-core", kcore),
    ):
        log_stats(nm, x)
    return A, {
        "indeg": indeg,
        "outdeg": outdeg,
        "pagerank": pr,
        "hits_auth": hub_auth,
        "hits_hub": hub_hub,
        "kcore": kcore,
    }


def compute_foundation_and_window_metrics(
    nodes, auth, cf, df_, ev, cluster, E, has_emb, k, obs_year, args
):
    """Compute Section 5 Foundation metrics (with strictly post-publication longevity) and Window metrics."""
    section("5. CHI SO FOUNDATION (breadth, longevity, descendants) + BIEN THE")
    n = len(nodes)
    yr = nodes.year.values.astype(float)
    has_year = ~np.isnan(yr)
    in_corpus = nodes.in_corpus.values
    m = len(cf)
    strong = ev["strong"]

    F = sp.csr_matrix((np.ones(m, dtype=np.float32), (df_, cf)), shape=(n, n))
    log.info("  [breadth]")
    bd_shrunk, _, _, prior = dispersion(F, E, has_emb, args.shrink_m)
    log.info(f"    do phan tan ngu nghia trung binh (prior) = {prior:.4f}; shrinkage m={args.shrink_m}")

    oh = sp.csr_matrix(
        (np.ones((cluster >= 0).sum()), (np.where(cluster >= 0)[0], cluster[cluster >= 0])),
        shape=(n, k),
    )
    cnt = (F @ oh).toarray()
    tot = cnt.sum(1)
    pcl = cnt / np.maximum(tot[:, None], 1)
    with np.errstate(all="ignore"):
        ent = -(np.where(pcl > 0, pcl * np.log(pcl), 0)).sum(1) / np.log(max(k, 2))
    ent = np.where(tot >= 2, ent, np.nan)
    ncl = (cnt > 0).sum(1).astype(float)

    log.info("  [longevity] so nam khac nhau co it nhat 1 trich dan (bo trich dan cung nam: yr[cf] > yr[df_])")
    is_after = yr[cf] > yr[df_]
    long_df = pd.DataFrame({"u": df_[is_after], "y": yr[cf][is_after]}).drop_duplicates()
    longevity = np.bincount(long_df.u.values, minlength=n).astype(float)
    log.info(
        f"    longevity max (toan bo) = {int(longevity.max()) if n else 0} | "
        f"max (corpus) = {int(longevity[in_corpus].max()) if in_corpus.any() else 0}"
    )

    log.info("  [descendants] cac bien the:")
    Fcore = sp.csr_matrix(
        (np.ones(int(strong.sum()), dtype=np.float32), (df_[strong], cf[strong])),
        shape=(n, n),
    )
    W = args.window
    with timer("reach 2-hop (moi canh)"):
        desc2, _ = reach_counts(F, 2, yr)
    with timer(f"reach {args.core_hops}-hop (canh strong)"):
        desc_core, desc_core_w = reach_counts(Fcore, args.core_hops, yr, W=W)

    w_ev = per_citing_normalize(cf, ev["score"])
    w_fr = per_citing_normalize(cf, np.ones(m))
    cr_ev = credit_flow(n, df_, cf, w_ev, args.gamma)
    cr_fr = credit_flow(n, df_, cf, w_fr, args.gamma)

    ys = np.sort(yr[has_year])
    later_papers = np.zeros(n, dtype=np.int64)
    later_papers[has_year] = len(ys) - np.searchsorted(ys, yr[has_year], side="right")
    sat = np.where(has_year, desc2.astype(float) / np.maximum(later_papers, 1), np.nan)
    sat_core = np.where(has_year, desc_core.astype(float) / np.maximum(later_papers, 1), np.nan)
    log.info("    KIEM TRA BAO HOA (descendants / so bai xuat ban sau no): ")
    log_stats("desc_2hop_all / later", sat)
    log_stats("desc_core / later", sat_core)
    log.info(
        f"    ti le bai co desc_2hop_all > 50% so bai sau: {100 * np.nanmean(sat > 0.5):.2f}% "
        f"| desc_core: {100 * np.nanmean(sat_core > 0.5):.2f}%  (cao => chi so chi do tuoi)"
    )

    log.info(f"  [cua so thoi gian W={W} nam: chi tinh trich dan trong (nam bai, nam bai+W]]")
    off = yr[cf] - yr[df_]
    inw = (off >= 1) & (off <= W)
    indeg_w = np.bincount(df_[inw], minlength=n).astype(float)
    sindeg_w = np.bincount(df_[inw & strong], minlength=n).astype(float)
    lw_df = pd.DataFrame({"u": df_[inw], "o": off[inw]}).drop_duplicates()
    long_w = np.bincount(lw_df.u.values, minlength=n) / W
    Fw = sp.csr_matrix((np.ones(int(inw.sum()), dtype=np.float32), (df_[inw], cf[inw])), shape=(n, n))
    bd_w, _, _, _ = dispersion(Fw, E, has_emb, args.shrink_m)
    elig_w = has_year & (yr + W <= obs_year)
    log.info(
        f"    bai du cua so quan sat (nam + W <= {obs_year}): toan bo={int(elig_w.sum())}/{n} "
        f"| trong corpus={int((elig_w & in_corpus).sum())}/{int(in_corpus.sum())}"
    )

    metrics = pd.DataFrame(
        {
            "indeg": auth["indeg"],
            "pagerank": auth["pagerank"],
            "hits_auth": auth["hits_auth"],
            "kcore": auth["kcore"],
            "breadth_disp": bd_shrunk,
            "breadth_entropy": ent,
            "breadth_nclusters": ncl,
            "longevity": longevity,
            "desc_2hop_all": desc2.astype(float),
            "desc_core": desc_core.astype(float),
            "credit_evidence": cr_ev,
            "credit_frac": cr_fr,
            "indeg_W": indeg_w,
            "strong_indeg_W": sindeg_w,
            "longevity_W": long_w,
            "breadth_W": bd_w,
            "desc_core_W": desc_core_w.astype(float),
        }
    )
    return metrics, elig_w
