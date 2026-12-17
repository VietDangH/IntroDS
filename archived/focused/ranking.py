"""Scoring and budgeted greedy selection on a fixed RRF prefix."""
import numpy as np
from refine.final import unit_range


def features(fused, degree, form, weight):
    importance = unit_range(np.log1p(degree))
    rel = unit_range(fused) if form == 'local' else fused / fused.max()
    if form == 'product':
        score = rel * (1 + weight * importance)
    elif form == 'citations':
        score = importance
    elif form in ('max', 'local'):
        score = rel + weight * importance
    else:
        raise ValueError(form)
    return rel, importance, score


def choose(pool, score, k, cap=None, groups=None):
    """Local indices. Coverage pays once per group as in the E6 branch term."""
    if groups is None:
        order = np.lexsort((pool, -score))
        if cap is not None:
            tail = order >= 75
            order = order[~tail | (np.cumsum(tail) <= cap)]
        return order[:k]
    available = np.ones(len(pool), bool)
    count = len(np.unique(groups))
    covered = set()
    result = []
    for _ in range(k):
        if cap is not None and sum(i >= 75 for i in result) >= cap:
            available[75:] = False
        indices = np.flatnonzero(available)
        if not len(indices):
            break
        gain = score[indices] + np.array([0. if groups[i] in covered else 1/count for i in indices])
        j = indices[np.lexsort((pool[indices], -gain))[0]]
        result.append(j)
        covered.add(groups[j])
        available[j] = False
    return np.array(result, int)


def clusters(x, pool, count):
    from sklearn.cluster import KMeans
    order = np.argsort(pool)
    vectors = x[pool[order]].astype(float)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
    labels = np.zeros(len(pool),int)
    count = min(count,len(np.unique(vectors,axis=0)))
    labels[order] = KMeans(n_clusters=count,n_init=10,random_state=42).fit_predict(vectors)
    return labels
