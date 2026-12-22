"""Final E6 scoring and optional display grouping."""
import numpy as np


def unit_range(values):
    x = np.asarray(values, float)
    low, high = x.min(), x.max()
    if high == low:
        return np.full(len(x), float(high > 0))
    return (x-low)/(high-low)


def scores(fused, degree):
    relevance = fused / fused.max()
    importance = unit_range(np.log1p(degree))
    return relevance, importance, relevance + importance


def clusters(x, pool, count):
    from sklearn.cluster import KMeans
    order = np.argsort(pool)
    vectors = x[pool[order]].astype(float)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
    labels = np.zeros(len(pool),int)
    count = min(count,len(np.unique(vectors,axis=0)))
    labels[order] = KMeans(n_clusters=count,n_init=10,random_state=42).fit_predict(vectors)
    return labels
