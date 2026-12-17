"""Independent bridge measurements and community-connection coverage."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from scipy import sparse
from ..selection import normalize_nonnegative
from ..core.registry import Registry
from ..utils import array_hash


@dataclass
class BridgeResult:
    scores: pd.DataFrame
    connection_coverage: sparse.csr_matrix
    connections: list[str]
    diagnostics: dict


def normalize_scores(values, strategy):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Bridge score values must be finite")
    if strategy == "none":
        return values.copy()
    if strategy == "minmax":
        return normalize_nonnegative(values)
    if strategy == "max":
        return values / values.max() if len(values) and values.max() > 0 else np.zeros_like(values)
    raise ValueError("Normalization must be none, minmax or max")


def bridge_registry():
    return Registry().register("composite", lambda frame, config: (
        config.participation_weight * frame.participation_coefficient.to_numpy() +
        config.cross_community_weight * frame.cross_community_score.to_numpy() +
        config.betweenness_weight * frame.betweenness_score.fillna(0).to_numpy()))


def discover_bridges(graph, assignments, config, candidate_ids=None, seed=42, registry=None, cache=None):
    if config.scope not in {"candidate", "corpus"} or config.degree_normalization not in {"fraction", "none"}:
        raise ValueError("Invalid bridge scope or degree normalization")
    if config.minimum_degree < 0 or config.max_connection_facets < 1:
        raise ValueError("Invalid bridge degree/facet limits")
    if any(not np.isfinite(w) or w < 0 for w in (config.participation_weight, config.cross_community_weight, config.betweenness_weight, *config.community_weights.values())):
        raise ValueError("Bridge weights must be finite and nonnegative")
    ids = graph.node_ids if config.scope == "corpus" else np.asarray(candidate_ids, dtype=str)
    if config.scope == "candidate" and candidate_ids is None:
        raise ValueError("Candidate bridge context requires candidate_ids")
    labels = assignments.reindex(ids).to_numpy(dtype=object)
    a = graph.project(config.graph_type, direction=config.direction_mode, node_ids=ids)
    # Edges to unassigned communities are reported and excluded from community fractions.
    participation, cross_raw, cross_score, degree, unassigned = (np.zeros(len(ids)) for _ in range(5))
    pairs_by_node = []
    directed = config.direction_mode in {"out", "in"}
    for i in range(len(ids)):
        lo, hi = a.indptr[i:i + 2]
        peers, weights = a.indices[lo:hi], a.data[lo:hi]
        degree[i] = len(peers)
        totals = {}
        for j, weight in zip(peers, weights):
            if pd.isna(labels[j]):
                unassigned[i] += weight
                continue
            label = str(labels[j])
            totals[label] = totals.get(label, 0.) + weight * config.community_weights.get(label, 1.)
        total = sum(totals.values())
        pairs = set()
        if pd.notna(labels[i]) and total and degree[i] >= config.minimum_degree:
            own = str(labels[i])
            participation[i] = max(0., 1. - sum((value / total) ** 2 for value in totals.values()))
            cross_raw[i] = total - totals.get(own, 0.)
            cross_score[i] = cross_raw[i] / total if config.degree_normalization == "fraction" else cross_raw[i]
            for label, strength in totals.items():
                if label != own and strength > 0:
                    pair = (own, label) if directed else tuple(sorted((own, label)))
                    pairs.add(pair)
        pairs_by_node.append(pairs)
    betweenness = np.full(len(ids), np.nan)
    centrality_report = {"computed": False}
    if config.betweenness_weight > 0:
        if len(ids) > config.betweenness_max_nodes or a.nnz > config.betweenness_max_edges:
            raise ValueError("Betweenness context exceeds explicit resource limits; use a bounded candidate context")
        if config.betweenness_approximation_budget < 1:
            raise ValueError("Betweenness approximation budget must be positive")
        if config.betweenness_distance not in {"unweighted", "inverse_strength"}:
            raise ValueError("Invalid betweenness distance interpretation")
        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError("Betweenness requires requirements-graph.txt (networkx)") from exc
        deps = {"graph": graph.identity(config.graph_type), "ids": array_hash(ids), "config": asdict(config),
                "seed": seed, "networkx": nx.__version__}
        saved = cache.load("betweenness", deps) if cache else None
        if saved:
            betweenness, centrality_report = saved
            centrality_report = {**centrality_report, "cache_hit": True}
        else:
            network = nx.from_scipy_sparse_array(a, create_using=nx.DiGraph if directed else nx.Graph)
            weight_name = None
            if config.betweenness_distance == "inverse_strength":
                weight_name = "distance"
                for _, _, attrs in network.edges(data=True):
                    attrs[weight_name] = 1. / attrs["weight"]
            budget = min(len(ids), config.betweenness_approximation_budget)
            values = nx.betweenness_centrality(network, k=budget, normalized=True, weight=weight_name, seed=seed) if len(ids) else {}
            betweenness = np.asarray([values[i] for i in range(len(ids))])
            centrality_report = {"computed": True, "sampled_sources": budget, "exact": budget == len(ids), "cache_hit": False}
            if cache:
                cache.save("betweenness", deps, betweenness, centrality_report)
    connections = sorted(set().union(*pairs_by_node)) if pairs_by_node else []
    if len(connections) > config.max_connection_facets:
        raise ValueError("Bridge connection count exceeds max_connection_facets")
    mapping = {pair: i for i, pair in enumerate(connections)}
    ci, cj = [], []
    for i, pairs in enumerate(pairs_by_node):
        for pair in pairs:
            ci.append(i); cj.append(mapping[pair])
    coverage = sparse.csr_matrix((np.ones(len(ci)), (ci, cj)), shape=(len(ids), len(connections)))
    frame = pd.DataFrame({"paper_id": ids, "participation_coefficient": participation,
        "cross_community_weight_raw": cross_raw, "cross_community_score": cross_score,
        "betweenness_score": betweenness, "bridge_degree": degree,
        "unassigned_neighbor_weight": unassigned})
    raw = np.asarray((registry or bridge_registry()).get(config.method)(frame.copy(), config), dtype=float)
    if raw.shape != (len(frame),) or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Bridge scorer must return one finite nonnegative value per paper")
    raw[degree < config.minimum_degree] = 0
    frame["bridge_score_raw"] = raw
    frame["bridge_score_normalized"] = normalize_scores(raw, config.bridge_score_normalization)
    return BridgeResult(frame, coverage, [f"{a}{'->' if directed else '--'}{b}" for a, b in connections],
        {"config": asdict(config), "scope": config.scope, "centrality": centrality_report,
         "assigned_nodes": int(pd.notna(labels).sum()), "connection_count": len(connections),
         "unassigned_policy": "excluded from community totals; measured in unassigned_neighbor_weight"})
