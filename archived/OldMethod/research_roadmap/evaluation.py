"""Optional interfaces for external judgments; no model-generated ground truth.

Annotation frames use query, paper_id, relevance (nonnegative graded), and
optional expert_branch, milestone, historical_development columns. Multiple
papers may carry the same milestone to encode acceptable representatives.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _judgments(annotations, query):
    required = {"query", "paper_id", "relevance"}
    if not required <= set(annotations):
        raise ValueError(f"Annotations require {sorted(required)}.")
    data = annotations.loc[annotations["query"] == query].copy()
    data["paper_id"] = data.paper_id.astype(str)
    if data.paper_id.duplicated().any():
        raise ValueError("Resolve multiple annotators' judgments before evaluation; duplicate query/paper rows found.")
    data["relevance"] = pd.to_numeric(data.relevance, errors="raise")
    if data.relevance.isna().any() or (data.relevance < 0).any() or not np.isfinite(data.relevance).all():
        raise ValueError("Relevance judgments must be finite and nonnegative.")
    return data


def evaluate_retrieval(ranking, annotations, query, k=100):
    """Known-positive recall and nDCG; explicitly treat unjudged items as zero.

    These are pooled-judgment retrieval diagnostics, not learning-order metrics.
    Counts expose incomplete judging; absent known positives are not discarded.
    """
    if k < 1:
        raise ValueError("k must be positive.")
    qrels = _judgments(annotations, query)
    ids = ranking.paper_id.astype(str).head(k)
    if ids.duplicated().any():
        raise ValueError("Ranked paper IDs must be unique.")
    lookup = qrels.set_index("paper_id").relevance
    gains = ids.map(lookup).fillna(0).to_numpy(dtype=float)
    discounts = 1 / np.log2(np.arange(len(gains)) + 2)
    ideal = np.sort(qrels.relevance.to_numpy(dtype=float))[::-1][:k]
    dcg = float(np.sum(np.expm1(gains * np.log(2)) * discounts))
    idcg = float(np.sum(np.expm1(ideal * np.log(2)) / np.log2(np.arange(len(ideal)) + 2)))
    positive = set(qrels.loc[qrels.relevance > 0, "paper_id"])
    return {"query": query, "k": k, "returned_count": len(ids),
            "judged_count": int(ids.isin(lookup.index).sum()), "known_positive_count": len(positive),
            "known_positive_recall": len(set(ids) & positive) / len(positive) if positive else np.nan,
            "ndcg": dcg / idcg if idcg else np.nan,
            "unjudged_policy": "zero gain for pooled retrieval diagnostics only"}


def evaluate_selection(selected, annotations, query):
    """Set quality against external judgments; unjudged items are not negatives."""
    qrels = _judgments(annotations, query)
    ids = set(selected.paper_id.astype(str))
    judged = qrels.loc[qrels.paper_id.isin(ids)]
    result = {"query": query, "selected_count": len(ids), "judged_count": len(judged),
              "unjudged_count": len(ids - set(qrels.paper_id)),
              "mean_judged_relevance": float(judged.relevance.mean()) if len(judged) else np.nan}
    positive = qrels.loc[qrels.relevance > 0]
    chosen_positive = positive.loc[positive.paper_id.isin(ids)]
    for column in ("expert_branch", "milestone", "historical_development"):
        if column in qrels:
            available = set(positive[column].dropna().astype(str)) - {""}
            covered = set(chosen_positive[column].dropna().astype(str)) - {""}
            result[column + "_coverage"] = len(covered) / len(available) if available else np.nan
            result[column + "_count"] = len(covered)
    return result


def evaluate_order(ordered_ids, preferences, query):
    """Evaluate explicit precedence pairs only when BOTH papers were selected."""
    required = {"query", "before_id", "after_id"}
    if not required <= set(preferences):
        raise ValueError(f"Preferences require {sorted(required)}.")
    ids = [str(x) for x in ordered_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Ordered paper IDs must be unique.")
    positions = {pid: i for i, pid in enumerate(ids)}
    subset = preferences.loc[preferences["query"] == query]
    assessed, satisfied = 0, 0
    for before, after in zip(subset.before_id.astype(str), subset.after_id.astype(str)):
        if before == after:
            raise ValueError("A precedence pair must contain distinct papers.")
        if before in positions and after in positions:
            assessed += 1
            satisfied += positions[before] < positions[after]
    return {"assessed_pairs": assessed, "total_pairs": len(subset),
            "precedence_accuracy": satisfied / assessed if assessed else np.nan}
