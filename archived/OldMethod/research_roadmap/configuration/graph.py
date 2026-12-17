"""Typed component settings; mathematical defaults retained from H1 v2."""
from dataclasses import dataclass, field
from .base import ConfigNode

@dataclass
class CitationConfig(ConfigNode):
    enabled: bool = True
    weight: float = 1.

@dataclass
class SemanticConfig(ConfigNode):
    enabled: bool = False
    weight: float = 1.
    semantic_top_k: int = 20
    semantic_similarity_threshold: float = .3
    semantic_metric: str = "cosine"  # cosine or euclidean (1/(1+distance))
    semantic_symmetrization: str = "max"  # directed, max, mean, mutual
    backend: str = "reuse_faiss"  # reuse_faiss, hnsw, numpy (bounded tests)
    batch_size: int = 256
    hnsw_m: int = 32
    ef_construction: int = 100
    ef_search: int = 64
    threads: int = 1
    numpy_max_nodes: int = 5000

@dataclass
class OverlapConfig(ConfigNode):
    enabled: bool = False
    weight: float = 1.
    similarity: str = "cosine"  # raw, jaccard, cosine, degree_adjusted
    min_shared_neighbors: int = 2
    top_k: int = 20
    min_edge_weight: float = 0.
    max_intermediary_degree: int = 1000
    max_features_per_node: int = 2000
    max_pair_contributions: int = 2_000_000
    scope: str = "candidate"  # candidate or corpus
    symmetrization: str = "max"

@dataclass
class GraphConstructionConfig(ConfigNode):
    citation: CitationConfig = field(default_factory=CitationConfig)
    custom_layers: tuple[str, ...] = ()  # provided by an injected graph_builder
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    co_citation: OverlapConfig = field(default_factory=OverlapConfig)
    bibliographic_coupling: OverlapConfig = field(default_factory=OverlapConfig)
    edge_normalization: str = "none"  # none, row, symmetric, max
    graph_direction_mode: str = "out"  # out, in, undirected
    min_edge_weight: float = 0.
    max_neighbors_per_node: int | None = None

@dataclass
class ImportanceConfig(ConfigNode):
    enabled: bool = True
    compute_pagerank: bool = True
    follow_probability: float = .85
    tolerance: float = 1e-8
    max_iterations: int = 200
    min_cohort_size: int = 20
    max_year_window: int = 5
    citation_count_source: str = "observed_indegree"
    importance_weights: dict[str, float] = field(default_factory=lambda: {"topic": 1., "pagerank": 0., "year": 0.})


@dataclass
class GraphConfig(ConfigNode):
    layers: GraphConstructionConfig = field(default_factory=GraphConstructionConfig)
    importance: ImportanceConfig = field(default_factory=ImportanceConfig)
