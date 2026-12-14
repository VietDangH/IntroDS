"""Shared feature and scoring functions for the paper-pair notebook and draft CLI.

Inputs must be contiguous by query. Labels are used only to select evaluation
groups and train the ranker. Draft prediction needs no labels.
"""
import numpy as np
import pandas as pd

RAW_FEATURE_COLS = [
    'c1_bm25_title_abs', 'c2_tfidf_cosine', 'c3_lsa_cosine',
    'c4_dense_cosine', 'c5_problem_method_cosine', 'c6_method_method_cosine',
    'c7_keyphrase_overlap', 'c8_proxy_ref_frequency', 'c9_proxy_adamic_adar',
    'c10_proxy_ppr', 'c11_proxy_cocitation', 'c12_log_citerank',
    'c14_velocity_2y', 'c15_log_age_gap', 'c15_age_gap_squared', 'c16_domain_venue_match'
]

FEATURE_COLS = RAW_FEATURE_COLS + [
    'c13_seminal_proxy',
    'c8_x_c3_interaction',
    'c8_query_norm',
    'c1_query_norm',
    'c8_rank',
    'c8_percentile',
    'c14_log_velocity',
    'c8_x_seminal_proxy'
]

def design(df):
    """Return features and group sizes in stable query order."""
    df = df.copy()
    if df.empty:
        raise ValueError("No pairs to rank")
    if not df["query_id"].is_monotonic_increasing:
        raise ValueError("Sort by query_id before building features")
    GROUP_COL = "query_id"
    for col in RAW_FEATURE_COLS:
        df[col] = df[col].astype(np.float32)
    _, groups = np.unique(df[GROUP_COL].values, return_counts=True)
    group_starts = np.concatenate(([0], np.cumsum(groups)[:-1]))

    c12_clean = df['c12_log_citerank'].fillna(-15.0).astype(np.float32)
    c14_clean = df['c14_velocity_2y'].fillna(0.0).clip(lower=0.0).astype(np.float32)
    z_seminal = 0.65 * ((c12_clean - (-12.0)) / 2.0) + 0.35 * np.log1p(c14_clean)
    df['c13_seminal_proxy'] = (1.0 / (1.0 + np.exp(-z_seminal))).astype(np.float32)

    c8_vals = df['c8_proxy_ref_frequency'].fillna(0.0).values.astype(np.float32)
    c3_vals = df['c3_lsa_cosine'].fillna(0.0).values.astype(np.float32)
    df['c8_x_c3_interaction'] = (c8_vals * c3_vals).astype(np.float32)

    c8_q_max = np.maximum.reduceat(c8_vals, group_starts)
    df['c8_query_norm'] = (c8_vals / np.repeat(c8_q_max + 1e-8, groups)).astype(np.float32)

    c1_vals = df['c1_bm25_title_abs'].fillna(0.0).values.astype(np.float32)
    c1_q_max = np.maximum.reduceat(c1_vals, group_starts)
    c1_q_min = np.minimum.reduceat(c1_vals, group_starts)
    df['c1_query_norm'] = ((c1_vals - np.repeat(c1_q_min, groups)) / np.repeat(c1_q_max - c1_q_min + 1e-8, groups)).astype(np.float32)

    df['c8_rank'] = df.groupby(GROUP_COL)['c8_proxy_ref_frequency'].rank(ascending=False, method='min').astype(np.float32)
    df['c8_percentile'] = df.groupby(GROUP_COL)['c8_proxy_ref_frequency'].rank(pct=True).astype(np.float32)
    df['c14_log_velocity'] = np.log1p(df['c14_velocity_2y'].fillna(0.0).clip(lower=0.0)).astype(np.float32)
    df['c8_x_seminal_proxy'] = (c8_vals * df['c13_seminal_proxy'].values).astype(np.float32)

    X = df[FEATURE_COLS].values.astype(np.float32)
    return X, groups


def combine_query_normalized_scores(lm_s, c8_s, groups, alpha=0.25):
    if len(lm_s) != len(c8_s) or sum(groups) != len(lm_s) or any(n < 1 for n in groups):
        raise ValueError("Score lengths must match complete query groups")
    out = np.empty_like(lm_s, dtype=np.float32)
    s = 0
    for L in groups:
        a = lm_s[s:s+L]
        b = np.log1p(np.maximum(0.0, c8_s[s:s+L]))
        a_norm = (a - a.min()) / (a.max() - a.min() + 1e-8)
        b_norm = (b - b.min()) / (b.max() - b.min() + 1e-8)
        out[s:s+L] = alpha * a_norm + (1.0 - alpha) * b_norm
        s += L
    return out


c4_idx  = FEATURE_COLS.index('c4_dense_cosine')
c7_idx  = FEATURE_COLS.index('c7_keyphrase_overlap')
c8_idx  = FEATURE_COLS.index('c8_proxy_ref_frequency')
c8_pct_idx = FEATURE_COLS.index('c8_percentile')
c12_idx = FEATURE_COLS.index('c12_log_citerank')
c14_idx = FEATURE_COLS.index('c14_velocity_2y')
c15_idx = FEATURE_COLS.index('c15_log_age_gap')

PROFILE_COLS = [c4_idx, c7_idx, c12_idx, c15_idx]

def get_candidate_roles(feat_row):
    """Assign up to four candidate roles from the ranker's features."""
    roles = set()
    if feat_row[c12_idx] > -11.0:
        roles.add(0)
    if feat_row[c15_idx] <= np.log(4.0) + 1e-4 and feat_row[c14_idx] >= 2.0:
        roles.add(1)
    if feat_row[c8_pct_idx] >= 0.80 and feat_row[c7_idx] >= 0.10:
        roles.add(2)
    if not roles:
        roles.add(3)
    return roles

def submodular_diversify_query(q_scores, X_q, K=10, lambda_red=0.20, lambda_cov=0.15):
    L = len(q_scores)
    if L <= 1:
        return q_scores

    s_min, s_max = float(np.min(q_scores)), float(np.max(q_scores))
    norm_scores = (q_scores - s_min) / (s_max - s_min + 1e-8)

    pool_size = min(25, L)
    cand_pool = list(np.argsort(-norm_scores)[:pool_size])

    prof = np.nan_to_num(X_q[:, PROFILE_COLS], nan=0.0)
    prof = (prof - prof.mean(axis=0, keepdims=True)) / (prof.std(axis=0, keepdims=True) + 1e-8)
    prof_unit = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-8)

    cand_roles = {i: get_candidate_roles(X_q[i]) for i in cand_pool}
    selected = []
    covered_roles = set()

    target_k = min(K, len(cand_pool))
    for _ in range(target_k):
        best_val = -1e9
        best_idx = None
        for v in cand_pool:
            rel = norm_scores[v]
            if selected:
                sims = np.dot(prof_unit[selected], prof_unit[v])
                max_sim = float(np.max(np.clip(sims - 0.90, 0.0, 1.0)))
            else:
                max_sim = 0.0
            new_r = len(cand_roles[v] - covered_roles) / 4.0
            val = rel - (lambda_red * 0.15 * max_sim) + (lambda_cov * 0.15 * rel * new_r)
            if val > best_val:
                best_val = val; best_idx = v
        selected.append(best_idx)
        covered_roles |= cand_roles[best_idx]
        cand_pool.remove(best_idx)

    out_scores = norm_scores.copy()
    for rank, idx in enumerate(selected):
        out_scores[idx] = 2.0 + (target_k - rank) * 0.01
    return out_scores


def rank_draft(path, model_path=None, alpha=0.25, limit=10, allow_sparse=False):
    """Apply the fitted 24-feature model or the standalone anchor baseline."""
    if not 0 <= alpha <= 1 or not 1 <= limit <= 10:
        raise ValueError("Expected 0 <= alpha <= 1 and 1 <= limit <= 10")
    df = pd.read_csv(path, dtype={"query_id": str, "candidate_id": str}, keep_default_na=False, na_values=[""])
    if df.empty:
        return []
    if df.query_id.nunique() != 1 or df.candidate_id.duplicated().any():
        raise ValueError("Expected unique candidates for one draft")
    anchor = df["c8_proxy_ref_frequency"].fillna(0).to_numpy()
    if model_path is None:
        scores = anchor
        order = np.argsort(-scores, kind="stable")
        method = "anchor"
    else:
        from lightgbm import Booster
        if not allow_sparse and df[RAW_FEATURE_COLS[3:6]].isna().any().any():
            raise ValueError("Dense features are missing. Enrich candidates or pass --allow-sparse for a diagnostic.")
        model = Booster(model_file=str(model_path))
        X, groups = design(df)
        if model.num_feature() != X.shape[1]:
            raise ValueError("Model does not match the 24-column draft schema")
        scores = combine_query_normalized_scores(model.predict(X), anchor, groups, alpha)
        order = np.argsort(-submodular_diversify_query(scores, X), kind="stable")
        method = "hybrid_diversified"
    return [{"rank": i, "paperId": str(df.iloc[j].candidate_id), "method": method,
             "base_score": float(scores[j])} for i,j in enumerate(order[:limit], 1)]
