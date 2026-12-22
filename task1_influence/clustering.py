"""Embedding computation, corpus-only KMeans clustering, cluster state I/O, and c-TF-IDF naming."""

import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

from task1_influence.config import NAME_STOP, log, section, short, timer


def compute_embeddings(texts, ids, args, out_dir):
    """Compute or load cached embeddings; preserves SPECTER cache across auto->st switch."""
    digest = hashlib.sha256()
    for pid, text in zip(ids, texts):
        digest.update((pid + "\0" + text + "\0").encode())
    id_hash = digest.hexdigest()
    key_src = f"{args.embed_backend}|{args.st_model}|{args.seed}|{len(ids)}|{id_hash}"
    default_cache = os.path.join(out_dir, "emb_cache.npz")
    cache_in = getattr(args, "emb_cache", None) or default_cache

    if os.path.exists(cache_in) and not args.no_cache:
        with np.load(cache_in, allow_pickle=False) as z:
            z_key = str(z["key"])
            z_name = str(z["name"])
            exact_hit = z_key == key_src
            st_compat_hit = (
                args.embed_backend in ("auto", "st")
                and z_name == f"sentence-transformers:{args.st_model}"
                and z_key.endswith(f"|{len(ids)}|{id_hash}")
            )
            if exact_hit or st_compat_hit:
                log.info(f"  dung lai embedding cache: {cache_in} ({z_name})")
                return z["E"], z_name

    E, name = None, None
    if args.embed_backend in ("auto", "st"):
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(args.st_model)
            model.max_seq_length = 256
            E = model.encode(
                texts,
                batch_size=args.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            ).astype(np.float32)
            name = f"sentence-transformers:{args.st_model}"
        except Exception as e:
            if args.embed_backend == "st":
                raise
            log.warning(
                f"  KHONG load duoc sentence-transformers ({type(e).__name__}: {str(e)[:80]}) "
                "-> chuyen sang TF-IDF+SVD (chat luong thap hon!)"
            )
    if E is None:
        tf = TfidfVectorizer(
            max_features=60000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.5,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        X = tf.fit_transform(texts)
        nc = max(2, min(256, X.shape[1] - 1, X.shape[0] - 1))
        E = normalize(TruncatedSVD(nc, random_state=args.seed).fit_transform(X)).astype(np.float32)
        name = f"tfidf-svd{nc}"

    os.makedirs(out_dir, exist_ok=True)
    if not args.no_cache:
        np.savez_compressed(default_cache, E=E, key=key_src, name=name)
    return E, name


def choose_k(X, args):
    """Select number of clusters k via cosine silhouette with parsimony tolerance."""
    n = len(X)
    k_max = min(args.k_max, max(args.k_min + 1, n // 15))
    ks = list(range(args.k_min, k_max + 1, args.k_step))
    rng = np.random.RandomState(args.seed)
    sidx = rng.choice(n, size=min(n, 8000), replace=False)
    res = []
    for k in ks:
        km = (MiniBatchKMeans if n > 150000 else KMeans)(
            n_clusters=k, n_init=3, random_state=args.seed
        )
        lab = km.fit_predict(X)
        ls = lab[sidx]
        if len(np.unique(ls)) < 2:
            continue
        sil = silhouette_score(X[sidx], ls, metric="cosine")
        db = davies_bouldin_score(X[sidx], ls)
        sizes = np.bincount(lab, minlength=k)
        res.append((k, sil, db, sizes.min(), sizes.max()))
        log.info(
            f"    k={k:<3d} silhouette(cos)={sil:7.4f}  davies-bouldin={db:6.3f}  "
            f"cum nho nhat={sizes.min():<6d} cum lon nhat={sizes.max()}"
        )
    best = max(res, key=lambda r: r[1])
    k_pick = min(r[0] for r in res if r[1] >= best[1] - args.k_tol)
    if best[0] == ks[-1]:
        log.info(
            f"  CANH BAO: silhouette tot nhat o bien k_max={ks[-1]} -> khong co k 'tu nhien' ro rang "
            "(corpus nhieu chu de). Co the tang --k_max hoac dat --k theo y nghia."
        )
    log.info(
        f"  silhouette cao nhat = {best[1]:.4f} tai k={best[0]}; "
        f"chon k nho nhat trong nguong {args.k_tol} -> k={k_pick}"
    )
    return k_pick


def nodes_fingerprint(nodes):
    """Deterministic fingerprint of node ID order used to validate cached cluster_state.npz."""
    return hashlib.md5("|".join(nodes.paperId.values).encode()).hexdigest()


def _log_closest_centroids(Z, lab, k, top_pairs=10):
    cent = normalize(
        np.vstack(
            [Z[lab == j].mean(0) if np.any(lab == j) else np.zeros(Z.shape[1]) for j in range(k)]
        )
    )
    sim = cent @ cent.T
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            pairs.append((float(sim[i, j]), i, j))
    pairs.sort(reverse=True)
    if pairs:
        top_str = ", ".join(f"C{i}-C{j}:{s:.3f}" for s, i, j in pairs[:top_pairs])
        log.info(f"  cap tam cum gan nhau nhat (cosine): {top_str}")


def fit_topic_groups(Z, fit_mask, k, seed, min_cluster=10):
    """Fit centers on core abstracts, assign all vectors and merge small groups."""
    Zf = Z[fit_mask]
    km = (
        MiniBatchKMeans(k, n_init=5, batch_size=8192, random_state=seed)
        if len(Zf) > 150000
        else KMeans(k, n_init=10, random_state=seed)
    )
    km.fit(Zf)
    lab = km.predict(Z)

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
        log.info(f"  gop {len(tiny)} cum qua nho -> con {lab.max() + 1} cum")
    return lab


def cluster_nodes(nodes, args, out_dir):
    """Embed (or load PCA embeddings via --recluster_from) and fit KMeans on corpus papers only."""
    section("2. EMBEDDING + KMEANS (phan cum de lam cohort & do breadth)")
    n = len(nodes)
    title = nodes.title.values
    abst = nodes.abstract.values
    sep = ". "
    texts_all = np.array([(t + sep + a).strip() for t, a in zip(title, abst)], dtype=object)

    recluster_from = getattr(args, "recluster_from", None)
    if recluster_from:
        with np.load(recluster_from, allow_pickle=False) as z:
            if str(z["fp"]) != nodes_fingerprint(nodes) or int(z["n"]) != n:
                raise SystemExit(
                    f"recluster_from ({recluster_from}) khong khop danh sach node hien tai "
                    "(fp hoac so luong node da doi)."
                )
            has_emb = z["has_emb"].astype(bool)
            E_full = z["E"].astype(np.float32)
        idx = np.where(has_emb)[0]
        Z = normalize(E_full[idx]).astype(np.float32)
        log.info(
            f"  TAI SU DUNG embedding da giam chieu (dim={Z.shape[1]}) tu {recluster_from}: "
            f"{len(idx)}/{n} node co embedding (bo qua buoc tinh embedding + PCA)"
        )
    else:
        has_emb = np.array([len(t) >= 10 for t in texts_all])
        idx = np.where(has_emb)[0]
        log.info(f"  node co van ban de embedding: {len(idx)}/{n}")
        with timer("embedding"):
            E0, ename = compute_embeddings(
                list(texts_all[idx]), list(nodes.paperId.values[idx]), args, out_dir
            )
        log.info(f"  embedding backend: {ename} | dim goc = {E0.shape[1]}")
        nc = max(2, min(args.pca_dim, E0.shape[1], len(idx) - 1))
        Z = normalize(PCA(nc, random_state=args.seed).fit_transform(E0)).astype(np.float32)
        log.info(f"  PCA -> {nc} chieu, chuan hoa L2 (KMeans tren cosine)")

    abs_len = np.array([len(a) for a in nodes.abstract.values[idx]])
    in_corp_idx = nodes.in_corpus.values[idx]
    fit_m = (abs_len >= 50) & in_corp_idx
    if fit_m.sum() < (args.k or args.k_min):
        raise ValueError("Too few core abstracts with 50 characters for the requested clusters. Reduce --k.")
    log.info(
        f"  fit KMeans tren {int(fit_m.sum())} node TRONG CORPUS co abstract >= 50 ky tu; "
        f"{int((~fit_m).sum())} node con lai (title-only + outside) duoc GAN vao tam cum gan nhat"
    )
    if args.k:
        k = args.k
        log.info(f"  dung k co dinh = {k}")
    else:
        log.info(f"  chon k bang silhouette (k tu {args.k_min}, buoc {args.k_step}):")
        k = choose_k(Z[fit_m], args)
        log.info(f"  => chon k = {k}")

    lab = fit_topic_groups(Z, fit_m, k, args.seed, args.min_cluster)
    k = int(lab.max() + 1)

    rng = np.random.RandomState(args.seed)
    ss = rng.choice(len(Z), size=min(len(Z), 8000), replace=False)
    sil_all = silhouette_score(Z[ss], lab[ss], metric="cosine") if 2 <= len(np.unique(lab[ss])) < len(ss) else np.nan
    db_all = davies_bouldin_score(Z[ss], lab[ss]) if 2 <= len(np.unique(lab[ss])) < len(ss) else np.nan

    corp_pos = np.where(in_corp_idx)[0]
    sil_corp, db_corp = np.nan, np.nan
    if len(corp_pos) > 10:
        ssc = rng.choice(corp_pos, size=min(len(corp_pos), 8000), replace=False)
        if 2 <= len(np.unique(lab[ssc])) < len(ssc):
            sil_corp = silhouette_score(Z[ssc], lab[ssc], metric="cosine")
            db_corp = davies_bouldin_score(Z[ssc], lab[ssc])
    log.info(
        f"  CHAT LUONG CUM cuoi (toan bo): silhouette(cos)={sil_all:.4f} davies-bouldin={db_all:.3f} | "
        f"(corpus-only): silhouette(cos)={sil_corp:.4f} davies-bouldin={db_corp:.3f} | k={k}"
    )
    _log_closest_centroids(Z, lab, k)

    cluster = np.full(n, -1, dtype=np.int64)
    cluster[idx] = lab
    E = np.zeros((n, Z.shape[1]), dtype=np.float32)
    E[idx] = Z
    return cluster, E, has_emb, texts_all


def name_clusters(nodes, cluster, E, has_emb, texts_all, top_terms=15):
    """Generate c-TF-IDF topic keywords (corpus-focused) and centroid representatives per cluster."""
    k = int(cluster.max() + 1)
    in_corpus = nodes.in_corpus.values
    year = nodes.year.values

    docs = []
    for j in range(k):
        mc = (cluster == j) & in_corpus
        if not np.any(mc):
            mc = cluster == j
        docs.append(" ".join(texts_all[mc]).lower())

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

    rows = []
    for j in range(k):
        r = score.getrow(j)
        order = np.argsort(-r.data)
        terms = []
        for t in vocab[r.indices[order]]:
            if any(t in s or s in t for s in terms):
                continue
            terms.append(t)
            if len(terms) == top_terms:
                break
        m = np.where(cluster == j)[0]
        mc = m[in_corpus[m]]
        rep_pool = mc if len(mc) else m
        cen = E[rep_pool].mean(0)
        cen /= np.linalg.norm(cen) + 1e-12
        top = rep_pool[np.argsort(-(E[rep_pool] @ cen))[:3]]
        rows.append(
            {
                "cluster": j,
                "size": len(m),
                "n_corpus": int(len(mc)),
                "year_median": float(np.nanmedian(year[m])) if np.isfinite(year[m]).any() else np.nan,
                "year_median_corpus": (
                    float(np.nanmedian(year[mc])) if len(mc) and np.isfinite(year[mc]).any() else np.nan
                ),
                "suggested_name": " / ".join(terms[:3]),
                "keywords": ", ".join(terms),
                "representative_titles": " || ".join(short(nodes.title.values[i], 90) for i in top),
            }
        )
    return pd.DataFrame(rows)


def save_cluster_state(out_dir, nodes, cluster, E, has_emb, ctab):
    """Persist cluster_state.npz, f3_clusters.csv, and cluster_assignments.csv."""
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "cluster_state.npz"),
        fp=nodes_fingerprint(nodes),
        n=len(nodes),
        cluster=cluster.astype(np.int32),
        E=E.astype(np.float32),
        has_emb=has_emb,
    )
    ct = ctab.copy()
    if "final_name" not in ct.columns:
        ct["final_name"] = ""
    ct.to_csv(os.path.join(out_dir, "f3_clusters.csv"), index=False)
    pd.DataFrame({"paperId": nodes.paperId.values, "cluster": cluster}).to_csv(
        os.path.join(out_dir, "cluster_assignments.csv"), index=False
    )
    log.info(
        f"  DA LUU phan cum -> {out_dir}/cluster_state.npz, f3_clusters.csv, cluster_assignments.csv"
    )
    log.info(
        f"  Lan sau: them  --cluster_state {os.path.join(out_dir, 'cluster_state.npz')}  "
        "de bo qua embedding + KMeans"
    )


def load_cluster_state(path, names_path, nodes):
    """Reload saved cluster assignments, embeddings, and cluster names table."""
    with np.load(path, allow_pickle=False) as z:
        if str(z["fp"]) != nodes_fingerprint(nodes) or int(z["n"]) != len(nodes):
            raise SystemExit(
                "cluster_state khong khop danh sach node hien tai (du lieu/thu tu node da doi). "
                "Hay chay lai khong co --cluster_state de phan cum moi."
            )
        cluster = z["cluster"].astype(np.int64)
        E = z["E"].astype(np.float32)
        has_emb = z["has_emb"].astype(bool)
    names_path = names_path or os.path.join(os.path.dirname(os.path.abspath(path)), "f3_clusters.csv")
    ctab = pd.read_csv(names_path, dtype={"final_name": str, "suggested_name": str})
    ctab = ctab.sort_values("cluster").reset_index(drop=True)
    if list(ctab.cluster) != list(range(int(cluster.max() + 1))):
        raise SystemExit(
            f"{names_path} co {len(ctab)} cum nhung cluster_state co {int(cluster.max() + 1)} cum."
        )
    log.info(
        f"  NAP LAI phan cum tu {path}: {len(ctab)} cum, {int((cluster >= 0).sum())} node co cum "
        f"(bo qua embedding + KMeans); ten cum doc tu {names_path}"
    )
    return cluster, E, has_emb, ctab


def display_names(ctab):
    """Return final_name where populated, otherwise suggested_name."""
    sug = ctab["suggested_name"].fillna("").astype(str)
    if "final_name" in ctab.columns:
        fin = ctab["final_name"].fillna("").astype(str).str.strip()
        return np.where(fin != "", fin, sug)
    return sug.values
