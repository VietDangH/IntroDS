"""Use the verified E6 index and original retrieval arithmetic."""
from math import log1p
import numpy as np
from literature_map.index import tokens
from refine.final import reciprocal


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
