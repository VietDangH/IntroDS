"""Reusable feature sums and coverage components with explicit aggregation."""
import numpy as np
from scipy import sparse
from ..selection import normalize_nonnegative
from ..core.registry import Registry
from .base import ObjectiveCapabilities, BaseObjective


def normalize(values, strategy):
    values = np.asarray(values, dtype=float)
    values = np.where(np.isnan(values), 0., values)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Built-in objective components require nonnegative finite features")
    if strategy == "none":
        return values.copy()
    if strategy == "minmax":
        return normalize_nonnegative(values)
    if strategy == "max":
        return values / values.max() if values.size and values.max() > 0 else np.zeros_like(values)
    raise ValueError("Objective normalization must be none, minmax or max")


class FeatureSum:
    capabilities = ObjectiveCapabilities(True, True, True, True)

    def __init__(self, context, column, normalization):
        if column not in context.candidates:
            raise ValueError(f"Objective component requires candidate column {column}")
        raw = context.candidates[column].to_numpy(dtype=float, na_value=np.nan)
        # Legacy importance availability remains explicit.
        if column == "graph_importance" and "graph_available" in context.candidates:
            raw = np.where(context.candidates.graph_available, raw, np.nan)
        # Missing entries do not participate in min/max normalization.
        self.raw = np.where(np.isnan(raw), 0., raw)
        if not np.isfinite(self.raw).all() or (self.raw < 0).any():
            raise ValueError("Feature components require finite nonnegative observed values")
        self.normalized = normalize_nonnegative(raw) if normalization == "minmax" else normalize(self.raw, normalization)

    def values(self, selected):
        return float(self.raw[list(selected)].sum()), float(self.normalized[list(selected)].sum())


class Coverage:
    capabilities = ObjectiveCapabilities(True, True, True, True)

    def __init__(self, matrix, weights=None):
        self.matrix = sparse.csr_matrix(matrix) if sparse.issparse(matrix) else np.asarray(matrix, dtype=float)
        self.weights = np.ones(self.matrix.shape[1]) if weights is None else np.asarray(weights, dtype=float)
        data = self.matrix.data if sparse.issparse(self.matrix) else self.matrix
        if not np.isfinite(data).all() or (data < 0).any() or not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError("Coverage strengths and weights must be finite and nonnegative")
        if self.weights.shape != (self.matrix.shape[1],):
            raise ValueError("Coverage weight alignment mismatch")

    def values(self, selected):
        covered = np.asarray(self.matrix[list(selected)].sum(axis=0)).ravel() if selected else np.zeros(len(self.weights))
        value = float(np.minimum(1., covered) @ self.weights)
        return value, value


def component_registry():
    registry = Registry()
    for name, column in (("relevance", "relevance"), ("importance", "graph_importance"), ("bridge", "bridge_score_normalized")):
        registry.register(name, lambda context, normalization, parameters, col=column: FeatureSum(context, col, normalization))
    registry.register("coverage", lambda context, normalization, parameters: Coverage(context.coverage, context.facet_weights))
    def bridge_coverage(context, normalization, parameters):
        if context.bridge_coverage is None:
            raise ValueError("Bridge coverage objective requires bridge discovery")
        count = context.bridge_coverage.shape[1]
        return Coverage(context.bridge_coverage, np.ones(count) / max(1, count))
    registry.register("bridge_coverage", bridge_coverage)
    return registry


class WeightedObjective(BaseObjective):
    def __init__(self, config, registry):
        self.config, self.registry = config, registry

    def prepare(self, context):
        super().prepare(context)
        self.components = {}
        self.aggregations = self.config.parameters.get("aggregations", {})
        for name, weight in self.config.component_weights.items():
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("Weighted objective requires nonnegative finite weights; use a custom objective for signed formulations")
            if not weight:
                continue
            aggregation = self.aggregations.get(name, "sum")
            if aggregation not in {"sum", "log1p", "sqrt"}:
                raise ValueError("Aggregation must be sum, log1p or sqrt")
            component = self.registry.get(name)(context, self.config.normalization, self.config.parameters.get(name, {}))
            self.components[name] = component
        # Concave nondecreasing transforms preserve monotonic submodularity for
        # nonnegative normalized monotone submodular functions. Custom declarations are trusted.
        properties = [component.capabilities for component in self.components.values()]
        self.capabilities = ObjectiveCapabilities(**{key: all(getattr(c, key) for c in properties)
                                                    for key in ("normalized", "nonnegative", "monotone", "submodular")})
        return self

    def contributions(self, selected):
        result = {}
        for name, component in self.components.items():
            raw, value = component.values(selected)
            aggregation = self.aggregations.get(name, "sum")
            transform = {"sum": lambda x: x, "log1p": np.log1p, "sqrt": np.sqrt}[aggregation]
            weight = self.config.component_weights[name]
            result[name] = {"raw": float(raw), "normalized": float(value), "aggregated": float(transform(value)),
                            "weight": weight, "weighted": float(weight * transform(value))}
        return result

    def score(self, selected):
        return float(sum(item["weighted"] for item in self.contributions(selected).values()))

