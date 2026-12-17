"""Isolated deprecated input conversion. No legacy dictionaries survive as settings."""
from copy import deepcopy
from dataclasses import fields
import warnings
from .base import ConfigurationError
from .serialization import decode, encode

UNSET = object()


def notice(message):
    warnings.warn(message + "; migrate to FrameworkConfig (docs/MIGRATION.md)", DeprecationWarning, stacklevel=3)


def get_path(config, path):
    for name in path.split("."):
        config = getattr(config, name)
    return config


def set_path(config, path, value):
    parent, _, name = path.rpartition(".")
    setattr(get_path(config, parent) if parent else config, name, deepcopy(value))


def manual_periods(value):
    from .analysis import ManualPeriod
    if value is None: return None
    if isinstance(value, dict):
        if any(not isinstance(v, (tuple, list)) or len(v) != 2 for v in value.values()):
            raise ConfigurationError("Manual period mappings require [start, end] intervals")
        value = [(k, *v) for k, v in value.items()]
    if not isinstance(value, (list, tuple)):
        raise ConfigurationError("manual_periods must be a list or label-to-interval mapping")
    for period in value:
        if not isinstance(period, (ManualPeriod, dict)) and (
                not isinstance(period, (list, tuple)) or len(period) != 3):
            raise ConfigurationError("Each manual period must have exactly label, start, end")
    return [p if isinstance(p, ManualPeriod) else
            decode(ManualPeriod, p if isinstance(p, dict) else dict(zip(("label", "start", "end"), p)), "facets.manual_periods")
            for p in value]


def field_mapping():
    """Exhaustive public old-to-new map, also used to generate migration docs."""
    from .data import PaperSchema, ReferenceSchema
    from .retrieval import RetrievalConfig
    from .graph import ImportanceConfig
    from .analysis import FacetConfig
    from .selection import SelectionConfig
    mapping = {}
    for old, cls, prefix in (("paper_schema", PaperSchema, "data.paper_schema"),
                             ("reference_schema", ReferenceSchema, "data.reference_schema"),
                             ("graph_config", ImportanceConfig, "graph.importance"),
                             ("facet_config", FacetConfig, "facets")):
        mapping[old] = {f.name: prefix + "." + f.name for f in fields(cls)}
    retrieval = {f.name: "retrieval." + f.name for f in fields(RetrievalConfig)
                 if f.name not in {"enabled", "method", "seed_budget", "exclude_outside_candidates"}}
    retrieval["seed"] = "seed"
    mapping["retrieval_config"] = retrieval
    mapping["selection_config"] = {f.name: "selection." + f.name for f in fields(SelectionConfig) if f.name != "objective"}
    mapping["facet_config"].update(n_clusters="communities.n_clusters", kmeans_n_init="communities.kmeans_n_init",
        n_keywords="communities.naming.n_keywords", n_representatives="communities.naming.n_representatives",
        keyword_max_features="communities.naming.max_features")
    return mapping


FEATURE_MAPPING = {
    "text_retrieval": "retrieval.enabled", "citation_graph": "graph.layers.citation.enabled",
    "semantic_graph": "graph.layers.semantic.enabled", "co_citation": "graph.layers.co_citation.enabled",
    "bibliographic_coupling": "graph.layers.bibliographic_coupling.enabled",
    "citation_expansion": "expansion.enabled", "graph_retrieval": "graph_retrieval.enabled",
    "community_method": "communities.method", "bridge_discovery": "bridge.enabled",
    "llm_branch_naming": "communities.naming.llm_enabled"}


def from_legacy(*, config=None, extension_config=None, paper_schema=None, reference_schema=None,
                retrieval_config=None, graph_config=None, facet_config=None, selection_config=None,
                seed=UNSET, papers_path=UNSET, references_path=UNSET, cache_dir=UNSET,
                normalized_cache_dir=UNSET, retrieval_cache_dir=UNSET, output_dir=UNSET,
                exclude_outside_candidates=UNSET, _warn=True):
    from .root import FrameworkConfig
    from .analysis import CommunityConfig
    if _warn: notice("Legacy configuration inputs are deprecated")
    if config is not None and not isinstance(config, FrameworkConfig):
        raise ConfigurationError("config must be FrameworkConfig; use extension_config for old dictionaries")
    root = config.snapshot() if config is not None else FrameworkConfig()
    updates = {}
    def put(path, value, origin):
        if path == "facets.manual_periods": value = manual_periods(value)
        if path in updates and encode(updates[path][0]) != encode(value):
            previous = updates[path][1]
            raise ConfigurationError(f"Conflicting {previous} and {origin} for {path}")
        if config is not None and encode(get_path(root, path)) != encode(value):
            raise ConfigurationError(f"Conflicting {origin} and canonical config.{path}; supply one value")
        updates[path] = (value, origin)
    groups = dict(paper_schema=paper_schema, reference_schema=reference_schema,
        retrieval_config=retrieval_config, graph_config=graph_config, facet_config=facet_config,
        selection_config=selection_config)
    for group, mapping in field_mapping().items():
        values = groups[group]
        if values is None: continue
        if not isinstance(values, dict): raise ConfigurationError(f"{group} must be a dictionary")
        unknown = set(values) - set(mapping)
        if unknown: raise ConfigurationError(f"{group}: unknown fields {sorted(unknown)}")
        for key, value in values.items(): put(mapping[key], value, group + "." + key)
    bridge_flag = None
    if extension_config is not None:
        if not isinstance(extension_config, dict): raise ConfigurationError("extension_config must be the old JSON-compatible dictionary")
        allowed = {"features", "graph_construction", "expansion", "graph_retrieval", "fusion", "communities", "naming", "bridge", "objective", "cache"}
        if set(extension_config) - allowed: raise ConfigurationError("Unknown old extension configuration groups")
        for group, values in extension_config.items():
            if not isinstance(values, dict): raise ConfigurationError(f"extension_config.{group} must be a dictionary")
            if group == "objective" and values.get("objective", "weighted") == "weighted":
                values = deepcopy(values)
                params = values.get("parameters", {})
                components = values.get("component_weights", deepcopy(root.selection.objective.component_weights))
                if not isinstance(params, dict) or not isinstance(components, dict):
                    raise ConfigurationError("objective parameters and component_weights must be dictionaries")
                old_weight = params.pop("bridge_weight", UNSET)
                if old_weight is not UNSET:
                    if "bridge" in components and components["bridge"] != old_weight:
                        raise ConfigurationError("Conflicting objective bridge_weight and component_weights.bridge")
                    components["bridge"] = old_weight
                if "bridge" in components and "bridge_coverage" in components and components["bridge_coverage"] != components["bridge"]:
                    raise ConfigurationError("Legacy bridge and bridge_coverage weights conflict; migrate explicitly")
                if "parameters" in values: values["parameters"] = params
                if components: values["component_weights"] = components
            if group == "features":
                unknown = set(values) - set(FEATURE_MAPPING) - {"bridge_aware_selection"}
                if unknown: raise ConfigurationError(f"Unknown legacy feature flags: {sorted(unknown)}")
                for key, value in values.items():
                    if key == "bridge_aware_selection":
                        if type(value) is not bool: raise ConfigurationError("bridge_aware_selection must be boolean")
                        bridge_flag = value
                    else: put(FEATURE_MAPPING[key], value, "features." + key)
            elif group == "graph_construction":
                renamed = {"citation_edge_weight": "citation.weight", "semantic_edge_weight": "semantic.weight",
                    "co_citation_weight": "co_citation.weight", "bibliographic_coupling_weight": "bibliographic_coupling.weight"}
                for key, value in values.items():
                    if key in {"semantic", "co_citation", "bibliographic_coupling"}:
                        if not isinstance(value, dict): raise ConfigurationError(f"graph_construction.{key} must be a dictionary")
                        for sub, item in value.items():
                            target = "graph.layers." + key + "." + sub
                            if not hasattr(get_path(root, "graph.layers." + key), sub): raise ConfigurationError(f"Unknown {target}")
                            put(target, item, "graph_construction." + key + "." + sub)
                    else:
                        target = "graph.layers." + renamed.get(key, key)
                        try: get_path(root, target)
                        except AttributeError as exc: raise ConfigurationError(f"Unknown {target}") from exc
                        put(target, value, "graph_construction." + key)
            else:
                prefix = {"naming": "communities.naming", "objective": "selection.objective", "cache": "cache.derived"}.get(group, group)
                for key, value in values.items():
                    target = {("fusion", "text_method"): "retrieval.method", ("fusion", "seed_budget"): "retrieval.seed_budget"}.get((group, key), prefix + "." + key)
                    try: get_path(root, target)
                    except AttributeError as exc: raise ConfigurationError(f"Unknown legacy field {group}.{key}") from exc
                    put(target, value, group + "." + key)
                if group == "communities":
                    old_default = CommunityConfig().to_dict()
                    if any(encode(value) != old_default.get(key) for key, value in values.items()):
                        put("communities.kmeans_label_style", "scoped", "legacy explicit community configuration")
    for path, value in (("seed", seed), ("data.papers_path", papers_path), ("data.references_path", references_path),
                        ("cache.derived.directory", cache_dir), ("cache.normalized.directory", normalized_cache_dir),
                        ("cache.retrieval.directory", retrieval_cache_dir), ("output.directory", output_dir),
                        ("retrieval.exclude_outside_candidates", exclude_outside_candidates)):
        if value is not UNSET: put(path, value, "legacy argument " + path)
    for path, (value, _) in updates.items(): set_path(root, path, value)
    if bridge_flag and not root.bridge.enabled:
        raise ConfigurationError("Legacy bridge_aware_selection=True requires bridge discovery")
    # The old framework implicitly disabled unspecified importance with citation.
    # Conversion preserves this behavior; the canonical API is explicit.
    if not root.graph.layers.citation.enabled and "graph.importance.enabled" not in updates and config is None:
        root.graph.importance.enabled = False
    return FrameworkConfig.from_dict(root.to_dict())


def component_config(cls, config=None, legacy=None, *, name="configuration"):
    """Single typed boundary for low-level legacy APIs."""
    legacy = legacy or {}
    if isinstance(config, dict):
        if legacy: raise ConfigurationError(f"{name}: do not combine two legacy mappings")
        legacy, config = config, None
    if legacy:
        notice(name + " dictionary/keyword arguments are deprecated")
    if config is None:
        result = decode(cls, legacy, name)
    else:
        if not isinstance(config, cls): raise ConfigurationError(f"{name}: expected {cls.__name__}")
        result = deepcopy(config)
        for key, value in legacy.items():
            if key not in {f.name for f in fields(cls)}: raise ConfigurationError(f"{name}: unknown field {key}")
            if encode(getattr(result, key)) != encode(value): raise ConfigurationError(f"{name}.{key}: conflicting typed and legacy values")
    return result.validate()
