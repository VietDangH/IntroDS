"""Typed component settings; mathematical defaults retained from H1 v2."""
from dataclasses import dataclass, field
from .base import ConfigNode

@dataclass
class ExpansionConfig(ConfigNode):
    enabled: bool = False
    relations: tuple[str, ...] = ("citation",)
    direction: str = "out"  # out=backward refs, in=forward citers, both
    max_depth: int = 1
    branching_factor: int = 500
    max_visited_nodes: int = 20_000
    candidate_budget: int = 300
    depth_decay: float = .5
    degree_normalization: str = "source"  # none, source, target
    min_query_relevance: float = 0.
    support_weight: float = 1.
    query_weight: float = .25
    max_evidence_per_candidate: int = 20

@dataclass
class PropagationConfig(ConfigNode):
    enabled: bool = False
    relations: tuple[str, ...] = ("citation",)
    direction: str = "out"
    follow_probability: float = .85
    tolerance: float = 1e-8
    max_iterations: int = 200
    max_depth: int | None = None  # finite restart propagation, not stationary PPR
    candidate_budget: int = 300
    min_query_relevance: float = 0.
    propagation_weight: float = 1.
    query_weight: float = .25

@dataclass
class FusionConfig(ConfigNode):
    method: str = "rrf"  # rrf, query, weighted
    rrf_k: float = 60.
    source_weights: dict[str, float] = field(default_factory=lambda: {
        "text": 1., "citation_expansion": 1., "graph_retrieval": 1.})
    query_weight: float = .5
    evidence_weight: float = .5
    relevance_source: str = "query"  # query or fusion, only for extended pools

