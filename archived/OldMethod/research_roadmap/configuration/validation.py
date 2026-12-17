"""Type, value and cross-component validation without importing optional algorithms."""
from dataclasses import fields, is_dataclass
import re
from .base import ConfigurationError
from .serialization import encode, decode


def fail(path, message):
    raise ConfigurationError(f"{path}: {message}")


def choice(value, options, path):
    if value not in options:
        fail(path, f"choose one of {sorted(options)}; got {value!r}")


def positive(value, path, minimum=1):
    if value < minimum:
        fail(path, f"must be >= {minimum}")


def interval(value, path, low=0., high=1., open_high=False, open_low=False):
    if value < low or value > high or (open_high and value == high) or (open_low and value == low):
        fail(path, f"must be in {'(' if open_low else '['}{low}, {high}{')' if open_high else ']'}")


def weights(values, path, allowed=None):
    if allowed is not None and set(values) - set(allowed):
        fail(path, f"unknown weights {sorted(set(values) - set(allowed))}")
    for key, value in values.items():
        if not key or value < 0:
            fail(f"{path}.{key}", "weights must have nonempty names and be nonnegative")


def _check(node, path):
    name = type(node).__name__
    def enum(key, options): choice(getattr(node, key), options, f"{path}.{key}")
    def pos(*keys, minimum=1):
        for key in keys:
            value = getattr(node, key)
            if value is not None: positive(value, f"{path}.{key}", minimum)
    def bound(key, **kwargs): interval(getattr(node, key), f"{path}.{key}", **kwargs)
    if name in {"PaperSchema", "ReferenceSchema"}:
        for f in fields(node):
            value = getattr(node, f.name)
            if value is not None and not value:
                fail(f"{path}.{f.name}", "use a nonempty column name, '__auto__', or null")
        if node.delimiter is not None and len(node.delimiter) != 1:
            fail(path + ".delimiter", "must be exactly one character")
        if name == "ReferenceSchema" and node.mode is not None:
            enum("mode", {"adjacency", "edge_list"})
    elif name == "DataConfig":
        enum("duplicate_policy", {"first", "error"}); pos("sample_size", minimum=0)
    elif name == "RetrievalConfig":
        enum("method", {"bm25", "dense", "hybrid"}); enum("dense_backend", {"faiss", "numpy"})
        pos("seed_budget", "batch_size", "chunk_size", "embedding_dim", "retrieval_pool_multiplier", "max_features")
        pos("rrf_k", minimum=0); bound("bm25_b")
        if node.bm25_k1 <= 0: fail(path + ".bm25_k1", "must be positive")
        if not node.model_name or (node.model_id is not None and not node.model_id):
            fail(path, "model_name and any supplied model_id must be nonempty")
        try: re.compile(node.token_pattern)
        except re.error as exc: fail(path + ".token_pattern", str(exc))
    elif name == "CitationConfig":
        pos("weight", minimum=0)
    elif name == "SemanticConfig":
        enum("backend", {"reuse_faiss", "hnsw", "numpy"})
        enum("semantic_metric", {"cosine", "euclidean"})
        enum("semantic_symmetrization", {"directed", "max", "mean", "mutual"})
        bound("semantic_similarity_threshold")
        pos("semantic_top_k", "batch_size", "hnsw_m", "ef_construction", "ef_search", "threads", "numpy_max_nodes")
        pos("weight", minimum=0)
    elif name == "OverlapConfig":
        enum("similarity", {"raw", "jaccard", "cosine", "degree_adjusted"})
        enum("scope", {"candidate", "corpus"})
        enum("symmetrization", {"directed", "max", "mean", "mutual"})
        pos("min_shared_neighbors", "top_k", "max_intermediary_degree", "max_features_per_node", "max_pair_contributions")
        pos("weight", "min_edge_weight", minimum=0)
    elif name == "GraphConstructionConfig":
        enum("edge_normalization", {"none", "row", "symmetric", "max"})
        enum("graph_direction_mode", {"out", "in", "both", "undirected"})
        pos("min_edge_weight", minimum=0); pos("max_neighbors_per_node")
        if len(set(node.custom_layers)) != len(node.custom_layers) or any(not n for n in node.custom_layers):
            fail(path + ".custom_layers", "names must be nonempty and unique")
        if set(node.custom_layers) & {"citation", "semantic", "co_citation", "bibliographic_coupling"}:
            fail(path + ".custom_layers", "cannot replace a built-in layer name")
    elif name in {"ImportanceConfig", "PropagationConfig"}:
        bound("follow_probability", open_high=True); pos("max_iterations")
        if node.tolerance <= 0: fail(path + ".tolerance", "must be positive")
        if name == "ImportanceConfig":
            pos("min_cohort_size", minimum=2); pos("max_year_window", minimum=0)
            enum("citation_count_source", {"observed_indegree", "metadata"})
            weights(node.importance_weights, path + ".importance_weights", {"topic", "pagerank", "year"})
        else:
            pos("candidate_budget", "max_depth"); bound("min_query_relevance")
            enum("direction", {"out", "in", "both", "undirected"})
            pos("propagation_weight", "query_weight", minimum=0)
    elif name == "ExpansionConfig":
        enum("direction", {"out", "in", "both"})
        enum("degree_normalization", {"none", "source", "target"})
        pos("max_depth", "branching_factor", "max_visited_nodes", "candidate_budget", "max_evidence_per_candidate")
        bound("depth_decay"); bound("min_query_relevance")
        pos("support_weight", "query_weight", minimum=0)
    elif name == "FusionConfig":
        enum("method", {"rrf", "query", "weighted"}); enum("relevance_source", {"query", "fusion"})
        pos("rrf_k", "query_weight", "evidence_weight", minimum=0)
        weights(node.source_weights, path + ".source_weights", {"text", "citation_expansion", "graph_retrieval"})
    elif name == "CommunityConfig":
        enum("method", {"kmeans", "citation", "hybrid", "none"})
        enum("algorithm", {"louvain"}); enum("scope", {"candidate", "corpus"})
        enum("direction", {"out", "in", "both", "undirected"})
        enum("small_community_policy", {"unassigned", "keep"})
        enum("kmeans_label_style", {"legacy", "scoped"})
        pos("minimum_community_size", "max_nodes", "max_edges", "n_clusters", "kmeans_n_init")
        if node.resolution <= 0 or node.threshold <= 0: fail(path, "resolution and threshold must be positive")
        weights(node.layer_weights, path + ".layer_weights")
    elif name == "NamingConfig":
        enum("method", {"tfidf", "ctfidf", "none"})
        if node.stop_words not in {None, "english"}: fail(path + ".stop_words", "choose 'english' or null")
        pos("n_keywords", "n_representatives", "max_features")
        bound("max_document_frequency", open_low=True)
        if node.ngram_range[0] < 1 or node.ngram_range[1] < node.ngram_range[0]:
            fail(path + ".ngram_range", "must be a positive (minimum, maximum) pair")
        if node.llm_enabled and node.method == "none": fail(path, "LLM naming requires keyword naming")
    elif name == "FacetConfig":
        enum("temporal_strategy", {"fixed", "quantile", "manual"})
        pos("year_bin_width", "quantile_bins")
        pos("branch_weight", "temporal_weight", "interaction_weight", minimum=0)
        if node.temporal_strategy == "manual" and node.manual_periods is None:
            fail(path + ".manual_periods", "supply periods for the manual strategy")
        if node.manual_periods is not None:
            periods = sorted(node.manual_periods, key=lambda p: (p.start, p.end, p.label))
            if len({p.label for p in periods}) != len(periods): fail(path, "manual period labels must be unique")
            if any(b.start <= a.end for a, b in zip(periods, periods[1:])): fail(path, "inclusive manual periods must not overlap")
    elif name == "ManualPeriod":
        pos("start", "end")
        if not node.label.strip() or node.label in {"Unknown", "Unassigned"} or node.end < node.start:
            fail(path, "use a nonempty, nonreserved label and start <= end")
    elif name == "BridgeConfig":
        enum("scope", {"candidate", "corpus"}); enum("degree_normalization", {"fraction", "none"})
        enum("direction_mode", {"out", "in", "both", "undirected"})
        enum("community_source", {"active", "embedding_cluster", "citation_community", "hybrid_community"})
        enum("betweenness_distance", {"unweighted", "inverse_strength"})
        enum("bridge_score_normalization", {"none", "minmax", "max"})
        pos("minimum_degree", "participation_weight", "cross_community_weight", "betweenness_weight", minimum=0)
        pos("betweenness_approximation_budget", "betweenness_max_nodes", "betweenness_max_edges", "max_connection_facets")
        weights(node.community_weights, path + ".community_weights")
        if not node.method: fail(path + ".method", "supply a registered scorer name")
    elif name == "SelectionConfig":
        pos("alpha", "beta", "gamma", "e2_relevance_weight", "e2_importance_weight", minimum=0)
        bound("mmr_lambda"); enum("graph_missing_fallback", {"content", "zero"})
        if node.e2_relevance_weight + node.e2_importance_weight == 0: fail(path, "E2 requires a positive feature weight")
    elif name == "ObjectiveConfig":
        enum("normalization", {"none", "minmax", "max"})
        if not node.objective or not node.optimizer: fail(path, "objective and optimizer names must be nonempty")
        # Signed custom formulations belong to their registered objective parameters.
        weights(node.component_weights, path + ".component_weights")
        if node.objective == "weighted":
            if "bridge_weight" in node.parameters:
                fail(path + ".parameters.bridge_weight", "use component_weights.bridge or component_weights.bridge_coverage")
            aggregations = node.parameters.get("aggregations", {})
            if not isinstance(aggregations, dict):
                fail(path + ".parameters.aggregations", "must be a dictionary")
            for key, strategy in aggregations.items():
                choice(strategy, {"sum", "log1p", "sqrt"}, path + ".parameters.aggregations." + key)
        if "max_subsets" in node.optimizer_parameters:
            limit = node.optimizer_parameters["max_subsets"]
            if type(limit) is not int or limit < 1: fail(path + ".optimizer_parameters.max_subsets", "must be a positive integer")
    elif name == "RetrievalStorage":
        if not node.directory: fail(path + ".directory", "a directory is required for disk-backed embeddings")
    elif name in {"CachePolicy", "OutputConfig"}:
        if node.directory is not None and not str(node.directory): fail(path + ".directory", "use a nonempty path or null")
    for f in fields(node):
        value = getattr(node, f.name)
        if is_dataclass(value): _check(value, f"{path}.{f.name}")
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if is_dataclass(item): _check(item, f"{path}.{f.name}[{i}]")


def validate_node(node):
    # Reconstruct only for strict type checking; do not mutate the caller.
    decode(type(node), encode(node))
    _check(node, "config")


def validate_framework(cfg, methods=None):
    validate_node(cfg)
    if cfg.schema_version != 1: fail("schema_version", "supported version is 1")
    if not 0 <= cfg.seed < 2**32: fail("seed", "must be an integer in [0, 2**32)")
    enabled = cfg.enabled_relations()
    def relations(names, path, corpus=False):
        if not names or len(set(names)) != len(names) or set(names) - set(enabled):
            fail(path, f"request unique enabled layers; requested={names}, available={enabled}")
        if corpus:
            for name in set(names) & {"co_citation", "bibliographic_coupling"}:
                if getattr(cfg.graph.layers, name).scope != "corpus":
                    fail(path, f"{name} requires scope='corpus' for retrieval or corpus-context consumers")
    if cfg.graph.importance.enabled and not cfg.graph.layers.citation.enabled:
        fail("graph.importance.enabled", "citation layer is disabled; disable importance or enable citation")
    if cfg.expansion.enabled: relations(cfg.expansion.relations, "expansion.relations", True)
    if cfg.graph_retrieval.enabled: relations(cfg.graph_retrieval.relations, "graph_retrieval.relations", True)
    if not cfg.retrieval.enabled and not (cfg.expansion.enabled or cfg.graph_retrieval.enabled):
        fail("retrieval.enabled", "enable expansion or graph retrieval and provide seed_ids when text retrieval is disabled")
    c = cfg.communities
    if c.method == "citation": relations(("citation",), "communities.method")
    if c.method == "hybrid": relations(c.relations, "communities.relations", c.scope == "corpus")
    if cfg.graph.layers.semantic.enabled and cfg.graph.layers.semantic.backend == "reuse_faiss" and cfg.retrieval.dense_backend != "faiss":
        fail("graph.layers.semantic.backend", "reuse_faiss requires retrieval.dense_backend='faiss'; choose hnsw or numpy explicitly")
    if cfg.bridge.enabled:
        if c.method == "none": fail("bridge.enabled", "requires community assignments; choose a community method")
        relations(cfg.bridge.graph_type, "bridge.graph_type", cfg.bridge.scope == "corpus")
        source = {"kmeans": "embedding_cluster", "citation": "citation_community", "hybrid": "hybrid_community"}[c.method]
        if cfg.bridge.community_source not in {"active", source}:
            fail("bridge.community_source", f"choose 'active' or '{source}' to match the configured communities")
        if cfg.bridge.scope == "corpus" and c.scope != "corpus":
            fail("bridge.scope", "corpus bridge measurements require communities.scope='corpus'")
    if methods is not None:
        available = {"E1", "E2", "E3", "E4", "E5", "E6", "BRIDGE", "BRIDGE_COVERAGE", "CUSTOM"}
        if not methods or len(set(methods)) != len(methods) or set(methods) - available:
            fail("methods", f"choose a nonempty unique subset of {sorted(available)}")
        bridge_methods = set(methods) & {"BRIDGE", "BRIDGE_COVERAGE"}
        if bridge_methods and not cfg.bridge.enabled:
            fail("methods", "BRIDGE and BRIDGE_COVERAGE require bridge.enabled=True")
        if bridge_methods and cfg.selection.objective.objective != "weighted":
            fail("selection.objective.objective", "bridge method names require the weighted composition; use CUSTOM for a registered formula")
        components = cfg.selection.objective.component_weights
        if "BRIDGE_COVERAGE" in methods and "bridge" in components and "bridge_coverage" in components and components["bridge"] != components["bridge_coverage"]:
            fail("selection.objective.component_weights", "BRIDGE_COVERAGE substitutes bridge with connection coverage; specify one weight, or equal bridge and bridge_coverage weights")
        if "CUSTOM" in methods and cfg.selection.objective.objective == "weighted":
            requested = {k for k, v in cfg.selection.objective.component_weights.items() if v > 0}
            if requested & {"bridge", "bridge_coverage"} and not cfg.bridge.enabled:
                fail("selection.objective.component_weights", "bridge components require bridge.enabled=True")
