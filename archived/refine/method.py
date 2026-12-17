"""Candidate and objective primitives. All indices refer to the sorted, core-only view."""
from pathlib import Path
import json
import numpy as np
from research_roadmap.selection import normalize_nonnegative as scale, greedy_coverage

CFG=json.loads(Path(__file__).with_name('protocol.json').read_text())


def ranked(x, positive=False):
    i=np.flatnonzero(x>0) if positive else np.arange(len(x))
    return i[np.argsort(-x[i],kind='stable')]


def reciprocal(x, positive=False):
    indices=ranked(x,positive)
    r=np.zeros(len(x))
    r[indices]=1/(61+np.arange(len(indices)))
    return r


def candidate_scores(name,bm,sp,mini=None):
    if name=='bm25': return bm
    if name=='mini': return mini
    if name=='specter': return sp
    if name not in ('rrf','mini_rrf','lex2','dense2'): raise ValueError(name)
    d=mini if name=='mini_rrf' else sp
    return (2 if name=='lex2' else 1)*reciprocal(bm,True)+(2 if name=='dense2' else 1)*reciprocal(d)


def ordering(pool, values, n):
    # Index order equals lexicographic ID order even when the candidates came from a ranked list.
    return pool[np.lexsort((pool,-values))[:n]]


def relevance(values,form):
    r=scale(values)
    if form=='minmax': return r
    if form=='sqrt': return np.sqrt(r)
    if form=='rank':
        if len(values)<=1: return np.ones(len(values))
        from scipy.stats import rankdata
        return (rankdata(values)-1)/(len(values)-1)
    raise ValueError(form)


def simple_graph(kind,degree,year):
    if kind=='none': return np.zeros(len(degree))
    if kind=='raw': return scale(degree)
    if kind=='log': return scale(np.log1p(degree))
    if kind=='year': return np.where(degree>0,year,0.)
    if kind=='year_local': return scale(np.where(degree>0,year,np.nan))
    raise ValueError(kind)


def split_facets(cov,weights,years):
    b=cov.shape[1]-len(set(years[np.isfinite(years)]))
    assert 0<b<=5 and np.allclose(cov[:,:b].sum(1),1)
    return {'time':(cov[:,b:],weights[b:]),'branch':(cov[:,:b],weights[:b]),'both':(cov,weights)}


def broad(x,years,pool):
    from sklearn.cluster import KMeans
    order=pool.argsort()
    labels=np.zeros(len(pool),int)
    labels[order]=KMeans(n_clusters=min(3,len(pool)),n_init=10,random_state=42).fit_predict(x[order].astype(float))
    groups=[labels,years//5]
    cov=[];weights=[]
    for group in groups:
        v=np.unique(group[np.isfinite(group)])
        cov.append((group[:,None]==v).astype(float))
        weights.extend([1/len(v)]*len(v))
    return np.column_stack(cov),np.array(weights)


def select(pool,rel,importance,weight,facet,facets,x,k=30):
    if not len(pool): return pool
    score=rel+weight*importance
    if facet=='none': return ordering(pool,score,k)
    if facet=='mmr':
        penalty=np.zeros(len(pool))
        chosen=[]
        for _ in range(min(k,len(pool))):
            j=np.lexsort((pool,-(score-.3*penalty)))[0]
            chosen.append(j)
            penalty=np.maximum(penalty,x@x[j])
            penalty[j]=np.inf
        return pool[chosen]
    cov,w=facets[facet]
    # Position strings padded so numeric and opaque-ID tie orders agree.
    take=greedy_coverage(score,cov,w,k,[f'{j:010d}' for j in pool])[0]
    return pool[take]


def choose(values):
    best=max(values.values())
    return next(k for k,v in values.items() if v>=best-CFG['tolerance']-1e-12)
