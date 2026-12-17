"""Optional component orchestration; baseline algorithms live in their modules."""
from copy import deepcopy
from dataclasses import asdict
import numpy as np
import pandas as pd
from .pipeline import RoadmapPipeline, METHODS
from .facets import build_facets
from .core.config import FrameworkConfig, CommunityConfig, NamingConfig, ConfigurationError
from .core.cache import ArtifactCache
from .core.repository import PaperRepository
from .relations.layers import build_graph
from .relations.overlap import overlap_layer
from .candidates import expand_candidates, retrieve_from_graph, fuse_candidates
from .communities.discovery import discover_communities, CommunityResult, legacy_candidate_kmeans
from .configuration.legacy import UNSET
from .configuration.resources import binding_description
from .resources import build_resources
from .relations.layers import LayeredGraph
from .scoring.bridge import discover_bridges, bridge_registry
from .scoring.importance import DisabledImportance
from .objectives import SelectionEngine, SelectionContext
from .utils import write_json


class ResearchFramework(RoadmapPipeline):
    """Drop-in baseline runner plus opt-in, independently usable graph components.

    One canonical configuration owns every component. Legacy keyword inputs are
    converted at the boundary. Providers and engines are explicit runtime bindings.
    """
    def __init__(self, dataset, retrieval, output_dir=UNSET, cache_dir=UNSET, seed=UNSET,
                 graph_config=UNSET, facet_config=UNSET, selection_config=UNSET,
                 exclude_outside_candidates=UNSET, *, config=None,
                 selection_engine=None, bridge_scorers=None, label_provider=None,
                 graph_builder=None, importance_scorer=None):
        self.selection_engine = selection_engine or SelectionEngine()
        self.bridge_scorers = bridge_scorers or bridge_registry()
        self.label_provider = label_provider
        self.graph_builder = graph_builder or build_graph
        self.importance_scorer = importance_scorer
        self.runtime_bindings = {name: binding_description(value) for name, value in {
            "selection_engine": selection_engine, "bridge_scorers": bridge_scorers,
            "label_provider": label_provider, "graph_builder": graph_builder,
            "importance_scorer": importance_scorer,
            "encoder": retrieval.encoder if getattr(retrieval, "_injected", False) else None}.items()
            if value is not None}
        super().__init__(dataset, retrieval, output_dir, cache_dir, seed, graph_config,
                         facet_config, selection_config, exclude_outside_candidates, config=config)
        if self.config.graph.layers.custom_layers and graph_builder is None:
            raise ConfigurationError("graph.layers.custom_layers requires an injected graph_builder")
        if self.config.communities.naming.llm_enabled and label_provider is None:
            raise ConfigurationError("LLM naming requires an injected label_provider")
        if not getattr(retrieval, "_prepared", False):
            retrieval.prepare_texts()
        self.repository = PaperRepository(dataset, retrieval)
        policy = self.config.cache.derived
        self.artifacts = ArtifactCache(policy.directory, enabled=policy.enabled, force_rebuild=policy.force_rebuild)
        self.layer_graph, self._local_scope = None, None
        self.diagnostics, self.expansion_evidence = {}, pd.DataFrame()
        self.bridge_result, self.community_result, self._last_result = None, None, None
        self._seed_ids = None

    @classmethod
    def from_config(cls, config, *, encoder=None, **bindings):
        """Build resources and runner from one snapshot; objects are injected explicitly."""
        config = config.snapshot()
        dataset, retrieval = build_resources(config, encoder=encoder)
        return cls(dataset, retrieval, config=config, **bindings)

    def _make_graph_features(self):
        if self.importance_scorer is not None:
            if not hasattr(self.importance_scorer, "config") or not callable(getattr(self.importance_scorer, "compute", None)):
                raise TypeError("Importance scorer requires config and compute(candidates, retrieval, query)")
            return self.importance_scorer
        if not self.config.graph.importance.enabled:
            return DisabledImportance(self.config.graph.importance)
        return super()._make_graph_features()

    def initialize_graph(self, candidate_ids=None):
        """Explicit reusable preprocessing; candidate-local overlaps are deferred."""
        self._assert_configuration()
        if self.layer_graph is None:
            options = self.config.graph.layers if self.graph_builder is build_graph else self.config
            self.layer_graph = self.graph_builder(self.dataset, self.retrieval, options, self.artifacts)
            if not np.array_equal(self.layer_graph.node_ids, self.dataset.node_ids):
                raise ValueError("Injected graph builder must preserve dataset node ID order")
        if candidate_ids is not None:
            scope = tuple(sorted(set(map(str, candidate_ids))))
            if scope != self._local_scope:
                for name in ("co_citation", "bibliographic_coupling"):
                    options = getattr(self.config.graph.layers, name)
                    if options.enabled and options.scope == "candidate":
                        a, report = overlap_layer(self.dataset, name, scope, options, self.artifacts)
                        self.layer_graph.add_layer(name, a, report)
                self._local_scope = scope
        return self.layer_graph

    def run_experiment(self, query, candidate_pool_size=300, k=15, methods=None, *, seed_ids=None):
        self._assert_configuration()
        self._seed_ids = None if seed_ids is None else list(dict.fromkeys(map(str, seed_ids)))
        if not self.config.retrieval.enabled and not self._seed_ids:
            raise ConfigurationError("retrieval.enabled=False requires explicit query-conditioned seed_ids")
        self.diagnostics, self.expansion_evidence = {}, pd.DataFrame()
        self.bridge_result, self.community_result = None, None
        try:
            self._last_result = super().run_experiment(query, candidate_pool_size, k, methods)
            return self._last_result
        finally:
            self._seed_ids = None

    def retrieve_candidates(self, query, top_n=300, method=None):
        method = self.config.retrieval.method if method is None else method
        cfg = self.config
        if not (cfg.expansion.enabled or cfg.graph_retrieval.enabled):
            return super().retrieve_candidates(query, top_n, method)
        qvalues = self.repository.query_values(query)
        sources = {}
        if cfg.retrieval.enabled:
            seeds = super().retrieve_candidates(query, self.config.retrieval.seed_budget, method)
            sources["text"] = seeds
        else:
            self.repository.positions(self._seed_ids or [])
            seeds = pd.DataFrame({"paper_id": self._seed_ids or []})
        if seeds.empty:
            return self.repository.candidate_frame([]).assign(relevance=pd.Series(dtype=float))
        graph = self.initialize_graph()
        if cfg.expansion.enabled:
            expansion = expand_candidates(query, seeds, graph, self.repository, self.config.expansion, qvalues)
            sources["citation_expansion"] = expansion.candidates
            self.expansion_evidence = expansion.evidence
            self.diagnostics["expansion"] = expansion.diagnostics
        if cfg.graph_retrieval.enabled:
            propagation = retrieve_from_graph(query, seeds, graph, self.repository, self.config.graph_retrieval, self.artifacts, qvalues)
            sources["graph_retrieval"] = propagation.candidates
            self.diagnostics["graph_retrieval"] = propagation.diagnostics
        # Eligibility filtering precedes the final budget, so it cannot silently shrink it.
        if self.exclude_outside_candidates:
            outside = set(self.dataset.papers.loc[self.dataset.papers.is_outside, "paper_id"])
            sources = {name: frame.loc[~frame.paper_id.isin(outside)] for name, frame in sources.items()}
        return fuse_candidates(sources, self.repository, qvalues, top_n, self.config.fusion)

    def _prepare_facets(self, candidates, embeddings, query):
        cfg, communities = self.config, self.config.communities
        layers = cfg.graph.layers
        graph_needed = (any(getattr(layers, name).enabled for name in ("semantic", "co_citation", "bibliographic_coupling"))
                        or layers.custom_layers or communities.method in {"citation", "hybrid"} or cfg.bridge.enabled)
        graph = self.initialize_graph(candidates.paper_id) if graph_needed else self.layer_graph
        legacy_clusters = communities.method == "kmeans" and communities.scope == "candidate" and communities.kmeans_label_style == "legacy"
        if legacy_clusters:
            assignments = legacy_candidate_kmeans(candidates.paper_id, embeddings, communities, self.seed)
            self.community_result = CommunityResult(assignments, "embedding_cluster",
                {"method": "kmeans", "scope": "candidate", "config": communities.to_dict()})
        else:
            context_graph = graph if graph is not None else LayeredGraph(self.dataset.node_ids, self.dataset.fingerprint)
            self.community_result = discover_communities(communities.method, context_graph, self.repository,
                candidates.paper_id, communities, self.seed, self.artifacts)
        facets = build_facets(candidates, embeddings, cfg.facets, self.community_result.assignments,
            communities.naming, query=query, provider=self.label_provider if communities.naming.llm_enabled else None)
        active_extensions = (cfg.expansion.enabled or cfg.graph_retrieval.enabled or graph_needed or not legacy_clusters
                             or communities.naming != NamingConfig())
        if active_extensions:
            facets.candidates["global_citation_count"] = pd.to_numeric(
                facets.candidates.get("citation_count", pd.Series(np.nan, index=facets.candidates.index)), errors="coerce")
            self.diagnostics["metadata_citation_count_scope"] = "global_citation_count is an alias for the supplied citation_count metadata; global completeness is not inferred from observed edges"
            communities = self.community_result
            facets.candidates[communities.column] = facets.candidates.paper_id.map(communities.assignments)
            facets.candidates["research_branch_label"] = facets.candidates.branch_label
            self.diagnostics["communities"] = communities.diagnostics
        if cfg.bridge.enabled:
            communities = self.community_result
            if self.config.bridge.community_source not in {"active", communities.column}:
                raise ConfigurationError(f"bridge.community_source={self.config.bridge.community_source} does not match {communities.column}; pass explicit assignments to discover_bridges for independent use")
            if self.config.bridge.scope == "corpus" and self.config.communities.scope != "corpus":
                raise ConfigurationError("Corpus bridge context requires corpus community assignments")
            self.bridge_result = discover_bridges(graph, communities.assignments, self.config.bridge,
                candidates.paper_id, self.seed, self.bridge_scorers, self.artifacts)
            facets.candidates = facets.candidates.merge(self.bridge_result.scores, on="paper_id", validate="one_to_one", how="left")
            self.diagnostics["bridge"] = self.bridge_result.diagnostics
        if graph is not None:
            self.diagnostics["relationship_graph"] = graph.diagnostics()
        return facets

    def _validate_methods(self, methods):
        available = set(METHODS) | {"CUSTOM", "BRIDGE", "BRIDGE_COVERAGE"}
        self.config.validate(methods=methods)
        if set(methods) - set(METHODS):
            self.selection_engine.objectives.get(self.config.selection.objective.objective)
            self.selection_engine.optimizers.get(self.config.selection.objective.optimizer)

    def _select(self, candidates, embeddings, method, k, coverage, facet_weights):
        if method in METHODS:
            return super()._select(candidates, embeddings, method, k, coverage, facet_weights)
        config = deepcopy(self.config.selection.objective)
        bridge_coverage, connections = None, None
        if method == "BRIDGE_COVERAGE":
            weight = config.component_weights.pop("bridge", 1.)
            config.component_weights.setdefault("bridge_coverage", weight)
        if method == "BRIDGE":
            config.component_weights.setdefault("bridge", 1.)
        if self.bridge_result is not None:
            rows = pd.Index(self.bridge_result.scores.paper_id).get_indexer(candidates.paper_id)
            bridge_coverage = self.bridge_result.connection_coverage[rows]
            connections = self.bridge_result.connections
        context = SelectionContext(candidates, embeddings, coverage, facet_weights, bridge_coverage, connections)
        selected, report = self.selection_engine.select(context, k, config)
        self.diagnostics.setdefault("objectives", {})[method] = report
        return selected

    def _extra_manifest(self):
        extra = {**super()._extra_manifest(), "runtime_bindings": self.runtime_bindings,
                 "registrations": {"objectives": self.selection_engine.objectives.describe(),
                    "components": self.selection_engine.components.describe(),
                    "optimizers": self.selection_engine.optimizers.describe(),
                    "bridge_scorers": self.bridge_scorers.describe()},
                 "extension_config": self.config.to_dict(),
                 "extension_diagnostics": self.diagnostics}
        if self.config.expansion.enabled or self.config.graph_retrieval.enabled:
            extra["relevance_scaling"] = {"relevance": self.config.fusion.relevance_source,
                "query_relevance": "max(0, dense cosine)", "fusion": asdict(self.config.fusion),
                "selector_relevance": "candidate-pool min-max as in E1-E6"}
        return extra

    def _export(self, result, coverage):
        super()._export(result, coverage)
        write_json(result.output_path / "extension_diagnostics.json", self.diagnostics)
        if not self.expansion_evidence.empty:
            self.expansion_evidence.to_json(result.output_path / "expansion_evidence.json", orient="records", indent=2)

    def inspect_paper(self, paper_id):
        details = self.repository.inspect(paper_id)
        pid = str(paper_id)
        if self.layer_graph is not None:
            details["neighbors"] = {name: self.layer_graph.neighbors(pid, name, limit=20) for name in self.layer_graph.layers}
        if self._last_result is not None:
            details["candidate"] = self._last_result.candidates.loc[self._last_result.candidates.paper_id == pid].to_dict("records")
            details["selected_by"] = {name: frame.loc[frame.paper_id == pid].to_dict("records") for name, frame in self._last_result.selections.items() if pid in set(frame.paper_id)}
        if not self.expansion_evidence.empty:
            details["expansion_evidence"] = self.expansion_evidence.loc[self.expansion_evidence.paper_id == pid].to_dict("records")
        return details
