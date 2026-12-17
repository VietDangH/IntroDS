"""Sparse citation features on the entire observed citing -> cited graph.

No absent edge is imputed. Feature availability is a conservative operational
policy, not an estimate of graph completeness or a scientific confidence score.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from .utils import array_hash, normalize_feature, stable_hash, write_json
from .configuration import ImportanceConfig
from .configuration.legacy import component_config


def personalized_pagerank(adjacency, seeds, follow_probability=0.85,
                         tolerance=1e-8, max_iterations=200):
    """Power iteration, O(iterations * (nodes + edges)), O(nodes) work memory.

    Rows cite columns. Teleportation and dangling mass both follow the same
    normalized seed vector. Convergence uses absolute L1 change (not n*tol).
    Returns (probabilities, diagnostics); nonconvergence is explicitly reported.
    """
    if not 0 <= follow_probability < 1:
        raise ValueError("follow_probability must lie in [0, 1).")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Use positive tolerance and max_iterations.")
    a = sparse.csr_matrix(adjacency)
    if a.shape[0] != a.shape[1]:
        raise ValueError("The citation matrix must be square.")
    if a.data.size and (np.any(a.data < 0) or not np.isfinite(a.data).all()):
        raise ValueError("Edge weights must be finite and nonnegative.")
    v = np.asarray(seeds, dtype=np.float64)
    if v.shape != (a.shape[0],) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Seeds must be a finite, nonnegative node vector.")
    if v.sum() <= 0:
        raise ValueError("At least one seed must have positive weight.")
    v = v / v.sum()
    degree = np.asarray(a.sum(axis=1)).ravel()
    dangling = degree == 0
    inv = np.divide(1.0, degree, out=np.zeros_like(degree, dtype=float), where=degree > 0)
    p = v.copy()
    transposed = a.T  # sparse transpose view, not a dense or normalized copy
    for iteration in range(1, max_iterations + 1):
        nxt = follow_probability * (transposed @ (p * inv) + p[dangling].sum() * v)
        nxt += (1.0 - follow_probability) * v
        error = float(np.abs(nxt - p).sum())
        p = nxt
        if error <= tolerance:
            break
    return p / p.sum(), {"converged": error <= tolerance, "iterations": iteration,
                        "l1_change": error, "follow_probability": follow_probability,
                        "teleport_probability": 1.0 - follow_probability,
                        "tolerance": tolerance, "max_iterations": max_iterations,
                        "dangling_policy": "redistribute to seed distribution",
                        "edge_direction": "citing -> cited"}


def year_cohort_percentiles(years, counts, min_cohort_size=20, max_year_window=5):
    """Percentiles of log1p counts, expanding symmetric year windows if needed.

    A remaining small cohort falls back to all known-year papers; if the entire
    collection is tiny, its empirical percentile is marked global_small_sample.
    Missing year/count remains unavailable. Zero counts participate in cohorts.
    """
    if min_cohort_size < 2 or max_year_window < 0:
        raise ValueError("min_cohort_size >= 2 and max_year_window >= 0 required.")
    y = pd.to_numeric(pd.Series(years), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    c = pd.to_numeric(pd.Series(counts), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(y) & np.isfinite(c) & (c >= 0)
    result = np.full(len(y), np.nan)
    sizes = np.zeros(len(y), dtype=int)
    labels = np.full(len(y), "unavailable", dtype=object)
    log_counts = np.log1p(np.maximum(c, 0))
    for year in np.unique(y[valid]):
        target = valid & (y == year)
        radius = 0
        cohort = target.copy()
        while cohort.sum() < min_cohort_size and radius < max_year_window:
            radius += 1
            cohort = valid & (np.abs(y - year) <= radius)
        label = f"year_window_{radius}"
        if cohort.sum() < min_cohort_size:
            cohort = valid.copy()
            label = "global" if cohort.sum() >= min_cohort_size else "global_small_sample"
        sorted_counts = np.sort(log_counts[cohort])
        if len(sorted_counts) == 1:
            percentiles = np.full(target.sum(), 0.5)
        else:
            values = log_counts[target]
            left = np.searchsorted(sorted_counts, values, side="left")
            right = np.searchsorted(sorted_counts, values, side="right")
            percentiles = (left + (right - left - 1) / 2) / (len(sorted_counts) - 1)
        result[target] = percentiles
        sizes[target] = cohort.sum()
        labels[target] = label
    return result, sizes, labels


class GraphFeatures:
    """Reusable graph features and query caches with explicit observation scope."""

    DEFAULTS = ImportanceConfig().to_dict()

    @property
    def config(self):
        return self.settings.to_dict()

    def __init__(self, dataset, cache_dir=None, *, config=None, force_rebuild=False, **legacy):
        self.settings = component_config(ImportanceConfig, config, legacy, name="graph.importance")
        self._settings_snapshot = self.settings.to_dict()
        self.force_rebuild = force_rebuild
        self.dataset = dataset
        self.adjacency = sparse.csr_matrix(dataset.adjacency)
        self.node_ids = np.asarray(dataset.node_ids, dtype=str)
        self.positions = pd.Index(self.node_ids)
        self.indegree = np.asarray(self.adjacency.sum(axis=0)).ravel().astype(float)
        self.outdegree = np.asarray(self.adjacency.sum(axis=1)).ravel().astype(float)
        self.cache_dir = Path(cache_dir) / "features" if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        papers = dataset.papers
        self.paper_nodes = self.positions.get_indexer(papers.paper_id.astype(str))
        if np.any(self.paper_nodes < 0):
            raise ValueError("Every metadata paper must be present in the graph node universe.")
        source = self.settings.citation_count_source
        if source == "observed_indegree":
            counts = self.indegree[self.paper_nodes]
        elif source == "metadata":
            counts = pd.to_numeric(papers.citation_count, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        else:
            raise ValueError("citation_count_source must be observed_indegree or metadata.")
        self.cohort, self.cohort_sizes, self.cohort_labels = year_cohort_percentiles(
            papers.year, counts, self.settings.min_cohort_size, self.settings.max_year_window)
        self.cohort_counts = counts

    def assert_configuration(self):
        if self.settings.to_dict() != self._settings_snapshot:
            from .configuration import ConfigurationError
            raise ConfigurationError("Importance settings changed; create a new ResearchFramework or GraphFeatures")

    def compute(self, candidates, retrieval, query):
        """Compute r(q,u) for ALL text-eligible metadata papers, not just candidates.

        r is the retrieval module's declared nonnegative dense query relevance.
        Unknown/textless citing nodes are explicitly outside this feature's scope;
        the report records their edge counts. Cached query features include hashes
        of all computed relevance values, seed IDs, and graph configuration.
        """
        self.assert_configuration()
        out = candidates.copy().reset_index(drop=True)
        if out.empty:
            return out, {"empty_candidates": True, "config": self.config}
        node_indices = self.positions.get_indexer(out.paper_id.astype(str))
        paper_indices = pd.Index(self.dataset.papers.paper_id.astype(str)).get_indexer(out.paper_id.astype(str))
        if np.any(node_indices < 0) or np.any(paper_indices < 0):
            raise ValueError("Candidates must have metadata and graph node identifiers.")
        out["observed_indegree"] = self.indegree[node_indices]
        out["observed_outdegree"] = self.outdegree[node_indices]
        statuses = self.dataset.bibliography_status
        out["bibliography_status"] = out.paper_id.map(statuses).fillna("unobserved")
        out["year_citation_count"] = self.cohort_counts[paper_indices]
        out["year_importance"] = self.cohort[paper_indices]
        out["year_cohort_size"] = self.cohort_sizes[paper_indices]
        out["year_cohort_policy"] = self.cohort_labels[paper_indices]
        out["year_available"] = np.isfinite(out.year_importance)
        report = {"config": self.config, "graph_scope": "all metadata and all observed edge endpoints",
                  "edge_direction": "citing -> cited", "node_count": len(self.node_ids),
                  "edge_count": int(self.adjacency.nnz),
                  "importance_availability_policy": "topic/pagerank require at least one observed incoming edge from a text-eligible metadata citer; zero observations remain unknown",
                  "normalization": "min-max within the fixed candidate pool, available values only"}
        if not self.settings.enabled:
            out["topic_importance"] = np.nan
            out["pagerank"] = np.nan
            out["topic_available"] = False
            out["pagerank_available"] = False
            out["year_available"] = False
            report["graph_features_disabled"] = True
        else:
            eligible_nodes = self.positions.get_indexer(np.asarray(retrieval.paper_ids, dtype=str))
            if np.any(eligible_nodes < 0):
                raise ValueError("Retrieval and graph paper identifiers do not align.")
            relevance = np.asarray(retrieval.query_relevance(query), dtype=float)
            if relevance.shape != (len(eligible_nodes),) or not np.isfinite(relevance).all() or np.any(relevance < 0):
                raise ValueError("query_relevance must compute finite nonnegative scores for every eligible paper.")
            scored = np.zeros(len(self.node_ids), dtype=bool)
            scored[eligible_nodes] = True
            report.update({"topic_relevance_scope": "ALL papers admitted by the retrieval index's documented eligibility policy; no top-N truncation. Candidate-only ablations do not change this scope.",
                           "topic_relevance_definition": "max(0, cosine(query embedding, document embedding))",
                           "scored_citing_nodes": int(scored.sum()),
                           "unscored_citing_nodes_with_edges": int(((~scored) & (self.outdegree > 0)).sum()),
                           "edges_from_unscored_citers": int(self.outdegree[~scored].sum()),
                           "outdegree_denominator": "all observed outgoing references, including targets without metadata"})
            seeds = np.zeros(len(self.node_ids), dtype=float)
            seed_values = np.maximum(out.relevance.to_numpy(dtype=float), 0)
            if seed_values.sum() == 0:
                seed_values[:] = 1
            seeds[node_indices] = seed_values
            key = stable_hash({"version": 1, "dataset": self.dataset.fingerprint,
                               "config": self.config, "query": query,
                               "relevance": array_hash(relevance), "eligible_ids": array_hash(retrieval.paper_ids),
                               "seeds": array_hash(seeds)})
            cache = self.cache_dir / f"query-{key}.npz" if self.cache_dir else None
            if cache and not self.force_rebuild and cache.exists() and cache.with_suffix(".json").exists():
                with np.load(cache, allow_pickle=False) as saved:
                    topic = saved["topic"]
                    pr = saved["pagerank"]
                    incoming_scored = saved["incoming_scored"]
                import json
                pr_report = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
                report["query_cache_hit"] = True
            else:
                mass = np.zeros(len(self.node_ids), dtype=float)
                mass[eligible_nodes] = relevance / np.maximum(1, self.outdegree[eligible_nodes])
                topic = np.asarray(self.adjacency.T @ mass).ravel()
                incoming_scored = np.asarray(self.adjacency.T @ scored.astype(float)).ravel()
                pr = np.full(len(self.node_ids), np.nan)
                pr_report = {"computed": False}
                if self.settings.compute_pagerank:
                    pr, pr_report = personalized_pagerank(
                        self.adjacency, seeds, self.settings.follow_probability,
                        self.settings.tolerance, self.settings.max_iterations)
                    if not pr_report["converged"]:
                        warnings.warn("Personalized PageRank did not converge; its feature is unavailable.")
                if cache:
                    np.savez_compressed(cache, topic=topic, pagerank=pr, incoming_scored=incoming_scored)
                    write_json(cache.with_suffix(".json"), pr_report)
                report["query_cache_hit"] = False
            out["topic_importance"] = topic[node_indices]
            out["topic_available"] = incoming_scored[node_indices] > 0
            out.loc[~out.topic_available, "topic_importance"] = np.nan
            out["pagerank"] = pr[node_indices]
            out["pagerank_available"] = out.topic_available & np.isfinite(out.pagerank) & bool(pr_report.get("converged", False))
            out.loc[~out.pagerank_available, "pagerank"] = np.nan
            # In-degree zero is an observed-network zero, not proof of low global influence.
            if self.settings.citation_count_source == "observed_indegree":
                out["year_available"] &= out.observed_indegree > 0
            report["pagerank"] = pr_report
            report["pagerank_seed_ids"] = out.paper_id.tolist()
            report["pagerank_seed_weights"] = (seed_values / seed_values.sum()).tolist()
        columns = {"topic": "topic_importance", "pagerank": "pagerank", "year": "year_importance"}
        weights = self.settings.importance_weights
        if set(weights) - set(columns) or any(not np.isfinite(w) or w < 0 for w in weights.values()):
            raise ValueError("Importance weights must be nonnegative finite topic/pagerank/year weights.")
        numerator = np.zeros(len(out))
        denominator = np.zeros(len(out))
        for name, column in columns.items():
            available = out[f"{name}_available"].to_numpy(dtype=bool)
            normalized = normalize_feature(out[column], available)
            out[f"{name}_normalized"] = normalized
            weight = weights.get(name, 0.0)
            numerator += np.nan_to_num(normalized, nan=0) * weight
            denominator += available * weight
        out["graph_importance"] = np.divide(numerator, denominator, out=np.full(len(out), np.nan), where=denominator > 0)
        out["graph_available"] = denominator > 0
        report["missing_graph_feature_rate"] = float((~out.graph_available).mean())
        return out, report
