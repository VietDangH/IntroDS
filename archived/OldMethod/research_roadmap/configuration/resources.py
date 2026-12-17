"""Resolve prepared-resource compatibility and record explicit Python bindings."""
from copy import deepcopy
from dataclasses import fields
from .base import ConfigurationError
from .legacy import from_legacy, UNSET
from .root import FrameworkConfig
from .retrieval import RetrievalConfig

ORCHESTRATION_FIELDS = {"enabled", "method", "seed_budget", "exclude_outside_candidates"}


def resolve_configuration(config, dataset, retrieval, **legacy):
    if config is not None and not isinstance(config, FrameworkConfig):
        raise ConfigurationError("config must be FrameworkConfig; load JSON or convert legacy dictionaries first")
    supplied = {k: v for k, v in legacy.items() if v is not UNSET and v is not None}
    # Explicit None output/cache paths are meaningful when canonical config exists.
    for key in ("output_dir", "cache_dir"):
        if legacy.get(key, UNSET) is not UNSET:
            supplied[key] = legacy[key]
    if config is None:
        result = from_legacy(**supplied, _warn=bool(supplied))
        if hasattr(retrieval, "settings"):
            for f in fields(RetrievalConfig):
                if f.name not in ORCHESTRATION_FIELDS:
                    setattr(result.retrieval, f.name, deepcopy(getattr(retrieval.settings, f.name)))
            if "seed" in supplied and supplied["seed"] != retrieval.seed:
                raise ConfigurationError("Conflicting pipeline and prepared retrieval seeds; construct resources with one config.seed")
            result.seed = retrieval.seed
        if hasattr(retrieval, "cache_dir"):
            result.cache.retrieval.directory = str(retrieval.cache_dir)
        if dataset.report.get("input_configuration"):
            from .data import DataConfig
            from .serialization import decode
            result.data = decode(DataConfig, dataset.report["input_configuration"], "data")
    else:
        result = from_legacy(config=config, **supplied) if supplied else config.snapshot()
        if hasattr(retrieval, "settings"):
            for f in fields(RetrievalConfig):
                if f.name not in ORCHESTRATION_FIELDS and getattr(result.retrieval, f.name) != getattr(retrieval.settings, f.name):
                    raise ConfigurationError(f"config.retrieval.{f.name} conflicts with the prepared RetrievalIndex; rebuild it from this configuration")
            if result.seed != retrieval.seed:
                raise ConfigurationError("config.seed conflicts with prepared RetrievalIndex.seed")
        if hasattr(retrieval, "cache_dir") and str(result.cache.retrieval.directory) != str(retrieval.cache_dir):
            raise ConfigurationError("cache.retrieval.directory conflicts with the prepared RetrievalIndex")
        input_config = dataset.report.get("input_configuration")
        if input_config is not None and result.data.to_dict() != input_config:
            raise ConfigurationError("config.data conflicts with the prepared dataset; reload it from this configuration")
    return result.snapshot()


def binding_description(value):
    if value is None: return None
    cls = value if callable(value) and hasattr(value, "__qualname__") else type(value)
    return {"python_name": f"{cls.__module__}.{cls.__qualname__}",
            "serialized": False, "restore": "supply this implementation from trusted Python code"}

