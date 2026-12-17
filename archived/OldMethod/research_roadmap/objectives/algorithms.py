"""Optimizers declare requirements; arbitrary objectives get no greedy guarantee."""
import itertools
import math
import numpy as np


def greedy(objective, ids, k, parameters=None, *, require_guarantee=True):
    if require_guarantee:
        cap = objective.capabilities
        if not (cap.normalized and cap.nonnegative and cap.monotone and cap.submodular):
            raise ValueError("greedy_monotone requires declared normalized, nonnegative, monotone, submodular capabilities; use greedy_general/exhaustive or a registered optimizer")
    selected = []
    remaining = sorted(range(len(ids)), key=lambda i: str(ids[i]))
    for _ in range(min(k, len(ids))):
        gains = np.asarray([objective.marginal_gain(selected, i) for i in remaining], dtype=float)
        if not np.isfinite(gains).all():
            raise ValueError("Objective returned nonfinite marginal gains")
        best = int(np.argmax(gains))
        selected.append(remaining.pop(best))
    return selected


def exhaustive(objective, ids, k, parameters=None):
    count = min(k, len(ids))
    limit = (parameters or {}).get("max_subsets", 100_000)
    if math.comb(len(ids), count) > limit:
        raise ValueError("Exhaustive selection exceeds max_subsets")
    order = sorted(range(len(ids)), key=lambda i: str(ids[i]))
    best, value = [], -np.inf
    for subset in itertools.combinations(order, count):
        candidate_value = float(objective.score(list(subset)))
        if not np.isfinite(candidate_value):
            raise ValueError("Objective returned nonfinite value")
        if candidate_value > value:
            best, value = list(subset), candidate_value
    return best

