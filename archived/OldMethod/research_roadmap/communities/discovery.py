"""Explicitly scoped embedding clusters and citation/hybrid communities."""
from dataclasses import dataclass, asdict
import importlib.metadata
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from ..utils import array_hash, stable_hash


@dataclass
class CommunityResult:
    assignments: pd.Series
    column: str
    diagnostics: dict


def discover_communities(method, graph, repository, candidate_ids, config, seed=42, cache=None):
    if method not in {"kmeans", "citation", "hybrid", "none"}:
        raise ValueError("Unknown community method")
    if config.scope not in {"candidate", "corpus"}:
        raise ValueError("Community scope must be candidate or corpus")
    if method == "kmeans":
        ids = list(repository.eligible) if config.scope == "corpus" else list(map(str, candidate_ids))
    else:
        ids = graph.node_ids.tolist() if config.scope == "corpus" else list(map(str, candidate_ids))
    ids = np.asarray(sorted(set(ids)), dtype=str)
    column = {"kmeans": "embedding_cluster", "citation": "citation_community", "hybrid": "hybrid_community", "none": "community_unassigned"}[method]
    if method == "none":
        return CommunityResult(pd.Series(None, index=ids, dtype=object), column, {"method": "none", "scope": config.scope})
    if len(ids) > config.max_nodes or config.minimum_community_size < 1 or config.resolution <= 0 or config.threshold <= 0:
        raise ValueError("Invalid community settings or scope exceeds max_nodes")
    if config.small_community_policy not in {"unassigned", "keep"}:
        raise ValueError("small_community_policy must be unassigned or keep")
    deps = {"dataset": repository.dataset.fingerprint, "ids": array_hash(ids), "method": method,
            "config": {k: v for k, v in asdict(config).items() if k != "naming"}, "seed": seed}
    if method == "kmeans":
        positions = repository.eligible.get_indexer(ids)
        if (positions < 0).any():
            raise ValueError("Embedding clusters require text-eligible embeddings")
        x = np.asarray(repository.retrieval.embeddings[positions], dtype=float)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
        deps.update(embeddings=array_hash(x), library=importlib.metadata.version("scikit-learn"))
    else:
        if config.algorithm != "louvain":
            raise ValueError("Supported community algorithm is louvain; no silent substitution")
        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError("Louvain requires requirements-graph.txt (networkx)") from exc
        relations = ("citation",) if method == "citation" else config.relations
        a = graph.project(relations, direction=config.direction, weights=config.layer_weights, node_ids=ids)
        if a.nnz > config.max_edges:
            raise ValueError("Community scope exceeds max_edges; use candidate scope or raise the explicit limit")
        deps.update(graph=graph.identity(relations), library=nx.__version__)
    saved = cache.load("communities", deps) if cache else None
    if saved:
        values, report = saved
        return CommunityResult(pd.Series([v or None for v in values], index=ids, name=column), column, {**report, "cache_hit": True})
    if not len(ids):
        groups = []
    elif method == "kmeans":
        if config.n_clusters < 1 or config.kmeans_n_init < 1:
            raise ValueError("KMeans counts must be positive")
        k = min(config.n_clusters, len(ids), len(np.unique(x, axis=0)))
        raw = KMeans(n_clusters=k, random_state=seed, n_init=config.kmeans_n_init).fit_predict(x) if k > 1 else np.zeros(len(ids), dtype=int)
        groups = [set(np.flatnonzero(raw == label).tolist()) for label in set(raw)]
    else:
        directed = config.direction in {"out", "in"}
        network = nx.from_scipy_sparse_array(a, create_using=nx.DiGraph if directed else nx.Graph)
        groups = nx.community.louvain_communities(network, resolution=config.resolution, threshold=config.threshold,
                                                  seed=seed, weight="weight") if a.nnz else [{i} for i in range(len(ids))]
    groups = sorted(groups, key=lambda group: min(ids[list(group)]))
    values = np.full(len(ids), "", dtype=object)
    prefix = {"kmeans": "EC", "citation": "CC", "hybrid": "HC"}[method]
    legacy_labels = method == "kmeans" and config.kmeans_label_style == "legacy"
    for i, group in enumerate(groups, 1):
        if len(group) >= config.minimum_community_size or config.small_community_policy == "keep":
            values[list(group)] = f"B{i:02d}" if legacy_labels else f"{prefix}{i:04d}"
    report = {"method": method, "algorithm": "kmeans" if method == "kmeans" else config.algorithm,
              "column": column, "scope": config.scope, "scope_id": stable_hash(deps),
              "config": deps["config"], "seed": seed, "cache_hit": False,
              "assigned_count": int(np.count_nonzero(values != "")), "node_count": len(ids)}
    if cache:
        cache.save("communities", deps, np.asarray(values, dtype=str), report)
    return CommunityResult(pd.Series([v or None for v in values], index=ids, name=column), column, report)


def legacy_candidate_kmeans(ids, embeddings, config, seed=42):
    """Original candidate KMeans arithmetic and Bxx order, shared by compatibility calls."""
    from ..selection import normalized_embeddings
    x = normalized_embeddings(embeddings)
    ids = np.asarray(ids, dtype=str)
    if len(ids) != len(x) or len(set(ids)) != len(ids):
        raise ValueError("KMeans requires unique aligned paper IDs and embeddings")
    if config.n_clusters < 1 or config.kmeans_n_init < 1:
        raise ValueError("KMeans counts must be positive")
    if len(ids) > config.max_nodes:
        raise ValueError("Community scope exceeds max_nodes")
    k = min(config.n_clusters, len(ids), len(np.unique(x, axis=0)))
    order = np.asarray(sorted(range(len(ids)), key=lambda i: ids[i]), dtype=int)
    raw = np.zeros(len(ids), dtype=int)
    if k > 1:
        raw[order] = KMeans(n_clusters=k, random_state=int(seed), n_init=config.kmeans_n_init).fit_predict(x[order])
    groups = sorted(set(raw), key=lambda label: min(ids[raw == label]))
    names = {raw_label: f"B{i+1:02d}" for i, raw_label in enumerate(groups)}
    names = {label: name for label, name in names.items()
             if np.count_nonzero(raw == label) >= config.minimum_community_size
             or config.small_community_policy == "keep"}
    assignments = pd.Series([names.get(label) for label in raw], index=ids, dtype=object)
    assignments.attrs["label_order"] = list(names.values())
    return assignments
