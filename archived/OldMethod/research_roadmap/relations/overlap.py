"""Bounded shared-neighbor joins without materializing A.T@A or A@A.T."""
from array import array
from dataclasses import asdict
import numpy as np
import pandas as pd
from scipy import sparse
from ..utils import array_hash
from .layers import symmetrize


def overlap_layer(dataset, relation, paper_ids, config, cache):
    if relation not in {"co_citation", "bibliographic_coupling"}:
        raise ValueError("Unknown shared-neighbor relation")
    if config.similarity not in {"raw", "jaccard", "cosine", "degree_adjusted"}:
        raise ValueError("Unknown overlap similarity")
    if config.scope not in {"candidate", "corpus"}:
        raise ValueError("Overlap scope must be candidate or corpus")
    if min(config.min_shared_neighbors, config.top_k, config.max_intermediary_degree,
           config.max_features_per_node, config.max_pair_contributions) < 1:
        raise ValueError("Overlap thresholds and bounds must be positive")
    if not np.isfinite(config.min_edge_weight) or config.min_edge_weight < 0:
        raise ValueError("Overlap min_edge_weight must be finite and nonnegative")
    ids = np.asarray(sorted(set(map(str, paper_ids))), dtype=str)
    rows = pd.Index(dataset.node_ids).get_indexer(ids)
    if (rows < 0).any():
        raise ValueError("Unknown overlap paper ID")
    deps = {"dataset": dataset.fingerprint, "ids": array_hash(ids),
            "config": {k: v for k, v in asdict(config).items() if k not in {"enabled", "weight"}}}
    saved = cache.load(relation, deps)
    if saved:
        return saved[0], {**saved[1], "cache_hit": True}
    # Rows are endpoint papers; columns are shared citers (co-citation) or references (coupling).
    full = (dataset.adjacency.T.tocsr() if relation == "co_citation" else dataset.adjacency.tocsr())
    full_degrees = np.diff(full.indptr)
    feature_degree = np.bincount(full.indices, minlength=full.shape[1])
    incidence = full[rows].tocsr()
    inverted = incidence.tocsc()
    source, target, weights = array("I"), array("I"), array("f")
    contributions, skipped_hubs, truncated_rows = 0, 0, 0
    for i in range(len(rows)):
        features = incidence.indices[incidence.indptr[i]:incidence.indptr[i + 1]]
        allowed = features[feature_degree[features] <= config.max_intermediary_degree]
        skipped_hubs += len(features) - len(allowed)
        if len(allowed) > config.max_features_per_node:
            truncated_rows += 1
            allowed = allowed[np.lexsort((dataset.node_ids[allowed], feature_degree[allowed]))[:config.max_features_per_node]]
        counts, adjusted = {}, {}
        for feature in allowed:
            peers = inverted.indices[inverted.indptr[feature]:inverted.indptr[feature + 1]]
            contributions += len(peers)
            if contributions > config.max_pair_contributions:
                raise ValueError(f"{relation} exceeds max_pair_contributions; restrict scope, lower hub/feature caps, or raise the explicit budget")
            contribution = 1. / max(1, int(feature_degree[feature]))
            for j in peers:
                if i != j:
                    counts[j] = counts.get(j, 0) + 1
                    adjusted[j] = adjusted.get(j, 0.) + contribution
        candidates = []
        for j, shared in counts.items():
            if shared < config.min_shared_neighbors:
                continue
            di, dj = full_degrees[rows[i]], full_degrees[rows[j]]
            weight = float(shared)
            if config.similarity == "jaccard":
                weight /= max(1, int(di) + int(dj) - shared)
            elif config.similarity == "cosine":
                weight /= max(1., np.sqrt(float(di) * float(dj)))
            elif config.similarity == "degree_adjusted":
                weight = adjusted[j]
            if weight > 0 and weight >= config.min_edge_weight:
                candidates.append((j, weight))
        candidates.sort(key=lambda item: (-item[1], ids[item[0]]))
        for j, weight in candidates[:config.top_k]:
            source.append(int(rows[i])); target.append(int(rows[j])); weights.append(weight)
    a = sparse.csr_matrix((np.asarray(weights), (np.asarray(source, dtype=int), np.asarray(target, dtype=int))),
                          shape=dataset.adjacency.shape)
    a = symmetrize(a, config.symmetrization)
    report = {"config": deps["config"], "scope": config.scope, "endpoint_count": len(rows),
        "pair_contributions": contributions, "skipped_hub_incidents": skipped_hubs,
        "truncated_endpoint_rows": truncated_rows, "approximate": bool(skipped_hubs or truncated_rows),
        "denominator": "full observed endpoint degrees; numerator uses retained intermediaries",
        "top_k_scope": "outgoing before symmetrization", "cache_hit": False}
    cache.save(relation, deps, a, report)
    return a, report
