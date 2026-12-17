from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ObjectiveCapabilities:
    normalized: bool = False
    nonnegative: bool = False
    monotone: bool = False
    submodular: bool = False


@dataclass
class SelectionContext:
    candidates: pd.DataFrame
    embeddings: np.ndarray
    coverage: np.ndarray
    facet_weights: np.ndarray
    bridge_coverage: object = None
    bridge_connections: list | None = None


class BaseObjective:
    capabilities = ObjectiveCapabilities()

    def prepare(self, context):
        self.context = context
        return self

    def score(self, selected):
        raise NotImplementedError

    def marginal_gain(self, selected, candidate):
        return float(self.score([*selected, candidate]) - self.score(selected))

    def contributions(self, selected):
        return {"objective": {"raw": float(self.score(selected)), "normalized": float(self.score(selected)),
                              "weight": 1., "weighted": float(self.score(selected))}}

