"""Query-conditioned graph retrieval is independent of post-retrieval importance."""
from dataclasses import asdict
import numpy as np
import pandas as pd
from ..graph import personalized_pagerank
from ..selection import normalize_nonnegative
from ..utils import array_hash
from .expansion import CandidateEvidence


def propagate(adjacency, seeds, config):
    if config.max_depth is None:
        return personalized_pagerank(adjacency, seeds, config.follow_probability,
                                     config.tolerance, config.max_iterations)
    if config.max_depth < 1 or not 0 <= config.follow_probability < 1:
        raise ValueError("Propagation max_depth must be positive and follow_probability in [0,1)")
    v = np.asarray(seeds, dtype=float)
    if not np.isfinite(v).all() or (v < 0).any() or v.sum() <= 0:
        raise ValueError("Propagation requires finite nonnegative nonempty seeds")
    v = v / v.sum(); p = v.copy()
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.divide(1., degrees, out=np.zeros_like(degrees, dtype=float), where=degrees > 0)
    for _ in range(config.max_depth):
        p = config.follow_probability * (adjacency.T @ (p * inv) + p[degrees == 0].sum() * v) + (1 - config.follow_probability) * v
    return p, {"algorithm": "bounded_restart_walk", "depth": config.max_depth,
               "stationary_solution": False, "converged": None}


def retrieve_from_graph(query, seeds, graph, repository, config, cache=None, query_values=None):
    if config.candidate_budget < 1 or not 0 <= config.min_query_relevance <= 1:
        raise ValueError("Invalid graph retrieval budget/relevance threshold")
    if any(not np.isfinite(w) or w < 0 for w in (config.propagation_weight, config.query_weight)):
        raise ValueError("Graph retrieval weights must be finite and nonnegative")
    qvalues = repository.query_values(query) if query_values is None else query_values
    a = graph.project(config.relations, direction=config.direction)
    v = np.zeros(len(graph.node_ids))
    seed_ids = list(dict.fromkeys(seeds.paper_id.astype(str)))
    indices = repository.positions(seed_ids)
    if not len(indices):
        raise ValueError("Graph retrieval needs at least one query seed")
    values = qvalues.reindex(seed_ids).fillna(0).to_numpy()
    v[indices] = values if values.sum() > 0 else 1.
    deps = {"graph": graph.identity(config.relations), "query": query,
            "seeds": array_hash(v), "config": asdict(config)}
    saved = cache.load("query_propagation", deps) if cache else None
    if saved:
        probabilities, diagnostics = saved
        diagnostics = {**diagnostics, "cache_hit": True}
    else:
        probabilities, diagnostics = propagate(a, v, config)
        diagnostics["cache_hit"] = False
        if cache:
            cache.save("query_propagation", deps, probabilities, diagnostics)
    if diagnostics.get("converged") is False:
        raise RuntimeError("Graph retrieval PPR did not converge; increase max_iterations/tolerance or explicitly choose bounded max_depth")
    rows = repository.positions(repository.eligible)
    frame = pd.DataFrame({"paper_id": repository.eligible, "source": "graph_retrieval",
                          "graph_retrieval_probability": probabilities[rows], "query_relevance": qvalues.to_numpy()})
    frame = frame.loc[(frame.graph_retrieval_probability > 0) & (frame.query_relevance >= config.min_query_relevance)].copy()
    frame["graph_retrieval_normalized"] = normalize_nonnegative(frame.graph_retrieval_probability)
    frame["graph_retrieval_score"] = config.propagation_weight * frame.graph_retrieval_normalized + config.query_weight * frame.query_relevance
    frame = frame.sort_values(["graph_retrieval_score", "paper_id"], ascending=[False, True], kind="stable").head(config.candidate_budget).reset_index(drop=True)
    frame["graph_retrieval_rank"] = np.arange(1, len(frame) + 1)
    diagnostics.update({"config": asdict(config), "seed_ids": seed_ids, "query": query,
        "ineligible_probability_mass": float(probabilities.sum() - probabilities[rows].sum()),
        "scope": "selected layers over all observed nodes; output restricted to eligible metadata",
        "score_semantics": "query-seeded propagation used for candidate generation, not scientific importance"})
    return CandidateEvidence(frame, pd.DataFrame(), diagnostics)

