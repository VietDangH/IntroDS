"""Bounded graph expansion with seed support distinct from global citations."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from ..selection import normalize_nonnegative
from ..relations.layers import LayeredGraph


@dataclass
class CandidateEvidence:
    candidates: pd.DataFrame
    evidence: pd.DataFrame
    diagnostics: dict


def expand_candidates(query, seeds, graph, repository, config, query_values=None):
    if config.direction not in {"out", "in", "both"}:
        raise ValueError("Expansion direction must be out, in or both")
    if min(config.max_depth, config.branching_factor, config.max_visited_nodes,
           config.candidate_budget, config.max_evidence_per_candidate) < 1:
        raise ValueError("Expansion budgets/depth must be positive")
    if config.degree_normalization not in {"none", "source", "target"}:
        raise ValueError("Expansion degree_normalization must be none, source or target")
    if not 0 <= config.depth_decay <= 1 or not 0 <= config.min_query_relevance <= 1:
        raise ValueError("Invalid expansion decay/relevance threshold")
    if any(not np.isfinite(w) or w < 0 for w in (config.support_weight, config.query_weight)):
        raise ValueError("Expansion score weights must be nonnegative")
    if set(config.relations) - set(graph.layers) or not config.relations:
        raise ValueError("Expansion requests an unavailable relationship")
    seed_ids = list(dict.fromkeys(seeds.paper_id.astype(str)))
    if len(seed_ids) > config.max_visited_nodes:
        raise ValueError("Seed count exceeds max_visited_nodes")
    qvalues = repository.query_values(query) if query_values is None else query_values
    # Seed query relevance is independent of corpus citation count and fused RRF.
    seed_weights = {pid: float(qvalues.get(pid, 0.)) for pid in seed_ids}
    if not any(seed_weights.values()):
        seed_weights = dict.fromkeys(seed_ids, 1.)
    frontier = {pid: {pid: weight} for pid, weight in seed_weights.items()}
    visited = set(seed_ids)
    records, evidence_rows, support = {}, [], {}
    actual_edges, truncated = 0, False
    directions = ("out", "in") if config.direction == "both" else (config.direction,)
    projected = LayeredGraph(graph.node_ids)
    for relation in config.relations:
        projected.add_layer(relation, graph.project((relation,), direction="out"))
    # Cached source strengths avoid repeated sparse row sums per frontier edge.
    degrees = {}
    for relation in config.relations:
        a = projected.layers[relation]
        degrees[(relation, "out")] = np.asarray(a.sum(axis=1)).ravel()
        degrees[(relation, "in")] = np.asarray(a.sum(axis=0)).ravel()
    for depth in range(1, config.max_depth + 1):
        following = {}
        for parent in sorted(frontier):
            parent_index = graph.index.get_loc(parent)
            edges = []
            for relation in config.relations:
                for direction in directions:
                    for target, strength in projected.neighbors(parent, relation, direction, config.branching_factor):
                        edges.append((target, strength, relation, direction))
            edges.sort(key=lambda item: (-item[1], item[0], item[2], item[3]))
            for target, strength, relation, direction in edges[:config.branching_factor]:
                if target in seed_weights:
                    continue
                if target not in visited:
                    if len(visited) >= config.max_visited_nodes:
                        truncated = True
                        continue
                    visited.add(target)
                target_index = graph.index.get_loc(target)
                denominator = 1.
                if config.degree_normalization == "source":
                    denominator = max(1., float(degrees[(relation, direction)][parent_index]))
                elif config.degree_normalization == "target":
                    opposite = "in" if direction == "out" else "out"
                    denominator = max(1., float(degrees[(relation, opposite)][target_index]))
                contribution = strength / denominator * (config.depth_decay if depth > 1 else 1.)
                values = {seed: value * contribution for seed, value in frontier[parent].items()}
                per_seed = support.setdefault(target, {})
                for seed, value in values.items():
                    # Strongest bounded shortest-depth path per seed avoids cycle/path multiplicity inflation.
                    per_seed[seed] = max(per_seed.get(seed, 0.), value)
                record = records.setdefault(target, {"paper_id": target, "expansion_depth": depth,
                    "direct_citing_seeds": set(), "supporting_seeds": set(), "evidence_count": 0})
                record["supporting_seeds"].update(values)
                if depth == 1 and relation == "citation" and direction == "out":
                    record["direct_citing_seeds"].add(parent)
                actual_edges += 1
                record["evidence_count"] += 1
                if record["evidence_count"] <= config.max_evidence_per_candidate:
                    raw_weight = float(graph.layers[relation][parent_index, target_index] if direction == "out"
                                       else graph.layers[relation][target_index, parent_index])
                    evidence_rows.append({"paper_id": target, "parent_id": parent,
                        "relation": relation, "traversal_direction": direction, "depth": depth,
                        "edge_weight_raw": raw_weight, "edge_weight_effective": strength, "degree_denominator": denominator,
                        "path_contribution": float(sum(values.values())), "supporting_seed_ids": sorted(values),
                        "citing_id": (parent if direction == "out" else target) if relation == "citation" else None,
                        "cited_id": (target if direction == "out" else parent) if relation == "citation" else None})
                if record["expansion_depth"] == depth:
                    next_values = following.setdefault(target, {})
                    for seed, value in values.items():
                        next_values[seed] = max(next_values.get(seed, 0.), value)
        frontier = following
        if not frontier:
            break
    columns = ["paper_id", "source", "seed_citation_count", "seed_support_count", "expansion_depth",
               "expansion_support_raw", "expansion_support_normalized", "query_relevance",
               "expansion_score", "metadata_available", "text_eligible", "supporting_seed_ids", "evidence_count"]
    rows = []
    for pid, record in records.items():
        rows.append({"paper_id": pid, "source": "citation_expansion",
            "seed_citation_count": len(record["direct_citing_seeds"]),
            "seed_support_count": len(record["supporting_seeds"]),
            "supporting_seed_ids": sorted(record["supporting_seeds"]),
            "expansion_depth": record["expansion_depth"], "expansion_support_raw": sum(support[pid].values()),
            "query_relevance": qvalues.get(pid, np.nan), "metadata_available": pid in repository.metadata.index,
            "text_eligible": pid in repository.eligible, "evidence_count": record["evidence_count"]})
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=columns)
    else:
        frame["expansion_support_normalized"] = normalize_nonnegative(frame.expansion_support_raw)
        frame["expansion_score"] = config.support_weight * frame.expansion_support_normalized + config.query_weight * frame.query_relevance.fillna(0)
        frame = frame.sort_values(["expansion_score", "paper_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    eligible = frame.loc[frame.text_eligible.astype(bool) & (frame.query_relevance >= config.min_query_relevance)].head(config.candidate_budget).copy()
    eligible["expansion_rank"] = np.arange(1, len(eligible) + 1)
    # All discovered outside nodes remain inspectable in diagnostics; no fabricated text eligibility.
    report = {"config": asdict(config), "query": query, "seed_ids": seed_ids,
        "visited_count": len(visited), "traversed_edges": actual_edges, "visited_budget_exhausted": truncated,
        "outside_or_textless_count": int((~frame.text_eligible.astype(bool)).sum()),
        "discovered": frame.to_dict("records"), "score_semantics": "sum of strongest retained path contributions per seed plus query relevance; no global citation count"}
    return CandidateEvidence(eligible.reset_index(drop=True), pd.DataFrame(evidence_rows), report)

