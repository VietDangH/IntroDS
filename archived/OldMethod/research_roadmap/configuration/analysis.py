"""Typed component settings; mathematical defaults retained from H1 v2."""
from dataclasses import dataclass, field
from .base import ConfigNode

@dataclass
class NamingConfig(ConfigNode):
    llm_enabled: bool = False
    method: str = "tfidf"  # tfidf, ctfidf, none
    stop_words: str | None = "english"
    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 10_000
    n_keywords: int = 5
    n_representatives: int = 3
    filter_query_terms: bool = False
    max_document_frequency: float = 1.
    generic_terms: tuple[str, ...] = ()

@dataclass
class CommunityConfig(ConfigNode):
    method: str = "kmeans"
    naming: NamingConfig = field(default_factory=NamingConfig)
    kmeans_label_style: str = "legacy"  # legacy Bxx or scoped ECxxxx
    algorithm: str = "louvain"
    scope: str = "candidate"
    resolution: float = 1.
    threshold: float = 1e-7
    minimum_community_size: int = 1
    small_community_policy: str = "unassigned"  # unassigned or keep
    direction: str = "undirected"
    relations: tuple[str, ...] = ("citation", "semantic")
    layer_weights: dict[str, float] = field(default_factory=dict)
    max_nodes: int = 200_000
    max_edges: int = 2_000_000
    n_clusters: int = 5
    kmeans_n_init: int = 10

@dataclass
class BridgeConfig(ConfigNode):
    enabled: bool = False
    community_source: str = "active"  # active, embedding_cluster, citation_community, hybrid_community
    graph_type: tuple[str, ...] = ("citation",)
    scope: str = "candidate"
    direction_mode: str = "undirected"
    degree_normalization: str = "fraction"  # fraction, none
    minimum_degree: int = 2
    community_weights: dict[str, float] = field(default_factory=dict)
    method: str = "composite"  # or registered custom bridge scorer
    participation_weight: float = 1.
    cross_community_weight: float = 1.
    betweenness_weight: float = 0.
    betweenness_approximation_budget: int = 32
    betweenness_max_nodes: int = 20_000
    betweenness_max_edges: int = 200_000
    betweenness_distance: str = "unweighted"  # unweighted or inverse_strength
    bridge_score_normalization: str = "minmax"
    max_connection_facets: int = 10_000

@dataclass
class ManualPeriod(ConfigNode):
    label: str = ""
    start: int = 1
    end: int = 1


@dataclass
class FacetConfig(ConfigNode):
    temporal_strategy: str = "fixed"
    year_bin_width: int = 5
    quantile_bins: int = 4
    manual_periods: list[ManualPeriod] | None = None
    include_branch: bool = True
    include_temporal: bool = True
    include_interactions: bool = False
    branch_weight: float = 1.
    temporal_weight: float = 1.
    interaction_weight: float = 1.
    normalize_group_weights: bool = True
