"""Use the verified E6 index and original retrieval arithmetic."""
from math import log1p
import numpy as np
from .index import tokens


def reciprocal(values, positive=False):
    idx = np.flatnonzero(values > 0) if positive else np.arange(len(values))
    order = idx[np.argsort(-values[idx], kind='stable')]
    result = np.zeros(len(values))
    result[order] = 1/(61+np.arange(len(order)))
    return result


def retrieve(db, topic, vector, depth):
    terms = sorted(set(tokens(topic)))
    if not terms or vector.shape != (384,) or not np.isclose(np.linalg.norm(vector),1,atol=1e-5):
        raise ValueError("A topic and a normalized MiniLM vector are required")
    n = len(db.ids)
    lexical = np.zeros(n)
    for term in terms:
        pos, tf = db.postings(term)
        idf = log1p((n-len(pos)+.5)/(len(pos)+.5))
        lexical[pos] += idf*2.2*tf/(tf+1.2*(.25+.75*db.lengths[pos]/db.avg))
    cosine = db.x @ vector
    fused = reciprocal(lexical, True) + reciprocal(cosine)
    pool = np.argsort(-fused,kind='stable')[:depth]
    return pool, fused[pool], cosine[pool]
