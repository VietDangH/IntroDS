"""Instance-owned objective/component/optimizer registration and diagnostics."""
from dataclasses import asdict
import numpy as np
from ..core.registry import Registry
from ..selection import normalize_nonnegative
from .components import component_registry, WeightedObjective
from .algorithms import greedy, exhaustive


class SelectionEngine:
    def __init__(self):
        self.components = component_registry()
        self.objectives = Registry().register("weighted", lambda config: WeightedObjective(config, self.components))
        self.optimizers = Registry().register("greedy_monotone", greedy)
        self.optimizers.register("greedy_general", lambda objective, ids, k, parameters: greedy(objective, ids, k, parameters, require_guarantee=False))
        self.optimizers.register("exhaustive", exhaustive)

    def select(self, context, k, config):
        config.validate()
        if k < 0 or int(k) != k:
            raise ValueError("Selection size must be a nonnegative integer")
        frame = context.candidates
        ids = frame.paper_id.astype(str).tolist()
        if len(ids) != len(set(ids)):
            raise ValueError("Candidate IDs must be unique")
        objective = self.objectives.get(config.objective)(config).prepare(context)
        if not np.isfinite(objective.score([])):
            raise ValueError("Objective value for empty set must be finite")
        if objective.capabilities.normalized and not np.isclose(objective.score([]), 0):
            raise ValueError("Objective declared normalized but F(empty) is nonzero")
        chosen = list(self.optimizers.get(config.optimizer)(objective, ids, k, config.optimizer_parameters))
        if len(chosen) != min(k, len(ids)) or len(set(chosen)) != len(chosen) or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(ids) for i in chosen):
            raise ValueError("Optimizer must return exactly min(k,n) unique valid indices")
        out = frame.iloc[chosen].copy().reset_index(drop=True)
        out["selection_step"] = np.arange(1, len(out) + 1)
        selected, gains, details = [], [], []
        for index in chosen:
            before = objective.score(selected)
            selected.append(index)
            after = objective.score(selected)
            if not np.isfinite(before) or not np.isfinite(after):
                raise ValueError("Objective returned nonfinite selected-set values")
            gains.append(float(after - before))
            details.append(objective.contributions(selected))
        out["marginal_gain"] = gains
        out["selection_score"] = gains
        out["objective_components_cumulative"] = details
        out["selector_relevance"] = normalize_nonnegative(frame.relevance)[chosen]
        if "selector_importance" not in out:
            out["selector_importance"] = normalize_nonnegative(frame.graph_importance)[chosen]
        diagnostics = {"config": asdict(config), "capabilities_declared": asdict(objective.capabilities),
            "capabilities_note": "User declarations are not proofs; only finite values, F(empty), and returned indices checked automatically",
            "objective_value": float(objective.score(chosen)), "components": objective.contributions(chosen),
            "guarantee": "1-1/e for the declared objective under cardinality constraint" if config.optimizer == "greedy_monotone" else "No submodular greedy guarantee claimed"}
        return out, diagnostics
