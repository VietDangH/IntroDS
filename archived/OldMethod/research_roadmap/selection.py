"""Six deterministic selectors operating on one fixed candidate pool.

No function computes similarities outside the supplied candidates. For n candidate
papers, d embedding dimensions, a facets and k selections: E1/E2 take O(n log n),
E3 takes O(nd + knd), E4 takes O(n^2 d + kn^2) with O(n^2) storage, and E5/E6 take
O(kna) with O(na) storage. The ordinary candidate budget is 100--500 papers.

Nonnegative modular scores, coverage strengths, facet weights and coefficients
make E4/E5/E6 normalized, monotone submodular set objectives. Cardinality-only
greedy therefore has the standard 1-1/e guarantee for these *specified objectives*,
not for scientific reading-list quality. MMR is not covered by this guarantee.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from .configuration import SelectionConfig
from .configuration.legacy import component_config


def normalize_nonnegative(values: Sequence[float]) -> np.ndarray:
    """Min-max scale finite values to [0, 1], leaving missing values at zero.

    A constant positive feature becomes one; a constant nonpositive feature is
    zero. Normalize graph values over observed entries only, before imputation.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("Feature values must be a one-dimensional array")
    result = np.zeros_like(x)
    finite = np.isfinite(x)
    if finite.any():
        low, high = x[finite].min(), x[finite].max()
        if high > low:
            result[finite] = (x[finite] - low) / (high - low)
        elif high > 0:
            result[finite] = 1.0
    return result


def normalized_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Return finite, unit-length rows; a zero vector stays zero."""
    x = np.asarray(embeddings, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Embeddings must be a finite two-dimensional matrix")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def pairwise_cosine(embeddings: np.ndarray, nonnegative: bool = False) -> np.ndarray:
    """Candidate-only cosine matrix, optionally clipped below at zero."""
    x = normalized_embeddings(embeddings)
    sim = np.clip(x @ x.T, -1.0, 1.0)
    return np.maximum(sim, 0.0) if nonnegative else sim


def _nonnegative(values, name: str, ndim: int) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != ndim or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError(f"{name} must be finite, nonnegative, and {ndim}-dimensional")
    return result


def _coefficient(value, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _coverage_inputs(modular, coverage, facet_weights, gamma):
    modular = _nonnegative(modular, "modular scores", 1)
    coverage = _nonnegative(coverage, "coverage", 2)
    weights = _nonnegative(facet_weights, "facet weights", 1)
    if coverage.shape != (len(modular), len(weights)):
        raise ValueError("Coverage shape must be (number of papers, number of facets)")
    return modular, coverage, weights, _coefficient(gamma, "gamma")


def _subset(selected: Iterable[int], n: int) -> np.ndarray:
    result = np.asarray(list(selected), dtype=int)
    if result.size and ((result < 0).any() or (result >= n).any()):
        raise IndexError("Selected index outside candidate pool")
    if len(np.unique(result)) != len(result):
        raise ValueError("A selected set cannot contain duplicate indices")
    return result


def coverage_objective(selected: Iterable[int], modular: np.ndarray,
                       coverage: np.ndarray, facet_weights: np.ndarray,
                       gamma: float = 1.0) -> float:
    """Evaluate sum(modular[S]) + gamma * sum(w * min(1, sum(c[S])))."""
    modular, coverage, weights, gamma = _coverage_inputs(
        modular, coverage, facet_weights, gamma)
    indices = _subset(selected, len(modular))
    if not len(indices):
        return 0.0
    return float(modular[indices].sum() + gamma *
                 np.dot(weights, np.minimum(1.0, coverage[indices].sum(axis=0))))


def facility_location_objective(selected: Iterable[int], similarity: np.ndarray,
                                weights: np.ndarray | None = None) -> float:
    """Evaluate candidate-weighted facility location; empty-set value is zero."""
    sim = _nonnegative(similarity, "similarity", 2)
    if sim.shape[0] != sim.shape[1]:
        raise ValueError("Similarity must be square")
    w = np.ones(len(sim)) if weights is None else _nonnegative(weights, "weights", 1)
    if len(w) != len(sim):
        raise ValueError("Facility weights must match candidate count")
    indices = _subset(selected, len(sim))
    return float(w @ sim[:, indices].max(axis=1)) if len(indices) else 0.0


def _selection_size(k, n: int) -> int:
    if isinstance(k, bool) or int(k) != k or k < 0:
        raise ValueError("k must be a nonnegative integer")
    return min(int(k), n)


def _tie_order(ids, n: int) -> np.ndarray:
    identifiers = list(map(str, range(n) if ids is None else ids))
    if len(identifiers) != n or len(set(identifiers)) != n:
        raise ValueError("Paper IDs must be unique and match the candidate count")
    return np.asarray(sorted(range(n), key=lambda i: identifiers[i]), dtype=int)


def _argmax(scores, selected_mask, tie_order):
    eligible = tie_order[~selected_mask[tie_order]]
    # argmax returns the first maximum: exact ties resolve by paper ID.
    return int(eligible[np.argmax(scores[eligible])])


def greedy_coverage(modular: np.ndarray, coverage: np.ndarray,
                    facet_weights: np.ndarray, k: int, ids=None,
                    gamma: float = 1.0) -> tuple[list[int], list[float]]:
    """Exact greedy marginal maximization, O(kna) time and O(na) storage."""
    modular, cov, weights, gamma = _coverage_inputs(modular, coverage, facet_weights, gamma)
    n = len(modular)
    tie_order = _tie_order(ids, n)
    selected_mask, covered = np.zeros(n, dtype=bool), np.zeros(cov.shape[1])
    selected, gains = [], []
    for _ in range(_selection_size(k, n)):
        marginal = modular + gamma * (np.minimum(cov, 1.0 - covered) @ weights)
        index = _argmax(marginal, selected_mask, tie_order)
        selected.append(index)
        gains.append(float(marginal[index]))
        selected_mask[index] = True
        covered = np.minimum(1.0, covered + cov[index])
    return selected, gains


def greedy_facility_location(similarity: np.ndarray, k: int, weights=None,
                             ids=None) -> tuple[list[int], list[float]]:
    """Exact candidate-only facility-location greedy, O(kn^2) time."""
    sim = _nonnegative(similarity, "similarity", 2)
    if sim.shape[0] != sim.shape[1]:
        raise ValueError("Similarity must be square")
    n = len(sim)
    w = np.ones(n) if weights is None else _nonnegative(weights, "weights", 1)
    if len(w) != n:
        raise ValueError("Facility weights must match candidate count")
    tie_order, selected_mask = _tie_order(ids, n), np.zeros(n, dtype=bool)
    best = np.zeros(n)
    selected, gains = [], []
    for _ in range(_selection_size(k, n)):
        marginal = w @ np.maximum(sim - best[:, None], 0.0)
        index = _argmax(marginal, selected_mask, tie_order)
        selected.append(index)
        gains.append(float(marginal[index]))
        selected_mask[index] = True
        best = np.maximum(best, sim[:, index])
    return selected, gains


def _availability(values: pd.Series) -> np.ndarray:
    def parse(value):
        if pd.isna(value):
            return False
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)
    return values.map(parse).to_numpy(dtype=bool)


def select_papers(candidates: pd.DataFrame, embeddings: np.ndarray, method: str,
                  k: int, coverage=None, facet_weights=None,
                  config: Mapping | None = None) -> pd.DataFrame:
    """Select exactly min(k, n) unique papers, preserving greedy selection order.

    Inputs must already form a deduplicated eligible candidate pool; duplicates
    raise rather than silently changing the common experimental pool. ``relevance``
    is the common (normally hybrid) retrieval feature. ``graph_importance`` is a
    caller-computed citation feature or ablation composite; ``graph_available``
    determines which values can be normalized as observed evidence.

    E2 uses content relevance as a missing-graph surrogate under
    ``graph_missing_fallback='content'`` (or zero under ``'zero'``). E6 always gives
    unavailable graph features zero graph bonus, retaining their original E5
    content and coverage terms. Coefficients stay global and fixed. When every
    graph value is unavailable, default E2 equals E1 and E6 exactly equals E5,
    including marginal gains. Raw graph scores are retained; the actual effective
    graph feature is exposed as ``selector_importance``. Missing graph data never
    excludes a candidate or introduces a negative penalty.

    Config: alpha=1, beta=1, gamma=1, mmr_lambda=.7,
    e2_relevance_weight=.7, e2_importance_weight=.3,
    facility_query_weighted=True, graph_missing_fallback='content'.
    """
    cfg = component_config(SelectionConfig, config, name="selection")
    name = str(method).upper()
    if name not in {f"E{i}" for i in range(1, 7)}:
        raise ValueError(f"Unknown selection method: {method}")
    frame = candidates.copy().reset_index(drop=True)
    n = len(frame)
    if "paper_id" not in frame or frame["paper_id"].isna().any():
        raise ValueError("Every candidate requires a paper_id")
    ids = frame["paper_id"].astype(str).tolist()
    tie_order = _tie_order(ids, n)
    count = _selection_size(k, n)
    x = normalized_embeddings(embeddings)
    if len(x) != n:
        raise ValueError("Embedding rows must align with candidate rows")
    if "relevance" not in frame:
        raise ValueError("Candidates require the common relevance feature")
    rel = normalize_nonnegative(pd.to_numeric(frame["relevance"], errors="coerce"))
    raw = pd.to_numeric(frame.get("graph_importance", pd.Series(np.nan, index=frame.index)),
                        errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    available = np.isfinite(raw)
    if "graph_available" in frame:
        available &= _availability(frame["graph_available"])
    observed = normalize_nonnegative(np.where(available, raw, np.nan))
    fallback = cfg.graph_missing_fallback
    if fallback not in {"content", "zero"}:
        raise ValueError("graph_missing_fallback must be 'content' or 'zero'")
    importance = np.where(available, observed, rel if fallback == "content" else 0.0)
    if name == "E6":
        importance = observed
    frame["selector_relevance"] = rel
    frame["selector_importance"] = importance
    frame["graph_available"] = available
    frame["graph_fallback_used"] = ~available & (
        (name == "E6") or (name == "E2" and fallback == "content"))
    selected, gains = [], []
    if name in {"E1", "E2"}:
        score = rel
        if name == "E2":
            wr = _coefficient(cfg.e2_relevance_weight, "e2_relevance_weight")
            wi = _coefficient(cfg.e2_importance_weight, "e2_importance_weight")
            if wr + wi == 0:
                raise ValueError("E2 requires at least one positive feature weight")
            score = (wr * rel + wi * importance) / (wr + wi)
        selected = sorted(tie_order.tolist(), key=lambda i: (-score[i], ids[i]))[:count]
        gains = [float(score[i]) for i in selected]
    elif name == "E3":
        lam = float(cfg.mmr_lambda)
        if not np.isfinite(lam) or not 0 <= lam <= 1:
            raise ValueError("mmr_lambda must be in [0, 1]")
        mask, max_sim = np.zeros(n, dtype=bool), np.full(n, -np.inf)
        for step in range(count):
            redundancy = np.zeros(n) if step == 0 else max_sim
            score = lam * rel - (1 - lam) * redundancy
            index = _argmax(score, mask, tie_order)
            selected.append(index)
            gains.append(float(score[index]))
            mask[index] = True
            max_sim = np.maximum(max_sim, np.clip(x @ x[index], -1.0, 1.0))
    elif name == "E4":
        sim = np.maximum(np.clip(x @ x.T, -1.0, 1.0), 0.0)
        w = rel if cfg.facility_query_weighted else np.ones(n)
        selected, gains = greedy_facility_location(sim, count, weights=w, ids=ids)
    else:
        if coverage is None or facet_weights is None:
            raise ValueError("E5/E6 require the shared coverage matrix and facet weights")
        alpha = _coefficient(cfg.alpha, "alpha")
        gamma = _coefficient(cfg.gamma, "gamma")
        modular = alpha * rel
        if name == "E6":
            beta = _coefficient(cfg.beta, "beta")
            modular = modular + beta * importance
        selected, gains = greedy_coverage(modular, coverage, facet_weights,
                                          count, ids=ids, gamma=gamma)
    result = frame.iloc[selected].copy()
    result["selection_step"] = np.arange(1, len(result) + 1)
    result["selection_score"] = np.asarray(gains, dtype=float)
    # MMR scores are not marginal gains of a monotone set objective.
    result["marginal_gain"] = np.nan if name == "E3" else np.asarray(gains, dtype=float)
    return result.reset_index(drop=True)
