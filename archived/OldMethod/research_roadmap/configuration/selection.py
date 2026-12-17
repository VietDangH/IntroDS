"""Existing E1-E6 coefficients and the independent extensible objective engine."""
from dataclasses import dataclass, field
from typing import Any
from .base import ConfigNode


@dataclass
class ObjectiveConfig(ConfigNode):
    objective: str = "weighted"
    optimizer: str = "greedy_monotone"
    component_weights: dict[str, float] = field(default_factory=lambda: {
        "relevance": 1., "importance": 1., "coverage": 1.})
    normalization: str = "minmax"
    parameters: dict[str, Any] = field(default_factory=dict)
    optimizer_parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelectionConfig(ConfigNode):
    alpha: float = 1.
    beta: float = 1.
    gamma: float = 1.
    mmr_lambda: float = .7
    e2_relevance_weight: float = .7
    e2_importance_weight: float = .3
    facility_query_weighted: bool = True
    graph_missing_fallback: str = "content"
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)

