"""Evaluate HiReview and fill the missing archived baseline fields."""
import argparse
from collections import defaultdict
from contextlib import closing
from math import log1p
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from comparison.encode import REF_SHA, save
from comparison.metrics import score
from literature_map.index import file_hash, rows, tokens
from refine.final import Recommender, read


DEPTH, K = 750, 15


def prefix(values, positive=True):
    positions = np.flatnonzero(values > 0) if positive else np.arange(len(values))
    return positions[np.argsort(-values[positions], kind='stable')[:DEPTH]]


def bm25(terms, lengths, postings):
    n = len(lengths)
    result = np.zeros(n)
    average = max(float(lengths.mean()), 1e-10)
    for term in terms:
        pos, tf = postings(term)
        idf = log1p((n - len(pos) + .5) / (len(pos) + .5))
        result[pos] += idf * 2.2 * tf / (tf + 1.2 * (.25 + .75 * lengths[pos] / average))
    return result


def title_postings(db):
    from collections import Counter
    index = defaultdict(list)
    lengths = []
    for pos, (title,) in enumerate(db.db.execute("SELECT title FROM docs ORDER BY id")):
        counts = Counter(tokens(title))
        lengths.append(counts.total())
        for term, tf in counts.items():
            index[term].append((pos, tf))
    index = {t: np.array(v, dtype=np.int32).T for t, v in index.items()}
    empty = np.empty((2, 0), dtype=np.int32)
    return np.array(lengths), lambda t: index.get(t, empty)


def graph(ids, refs_path, incoming):
    from array import array
    if file_hash(refs_path) != REF_SHA:
        raise ValueError('Citation file differs from the earlier E6 snapshot')
    order = {paper_id: i for i, paper_id in enumerate(ids)}
    source, target = array('i'), array('i')
    seen = set()
    for source_id, paper in rows(refs_path):
        if source_id not in order:
            continue
        if source_id in seen:
            raise ValueError('Duplicate source bibliography')
        seen.add(source_id)
        i = order[source_id]
        for ref in set(paper['references']):
            if ref != source_id and ref in order:
                source.append(i)
                target.append(order[ref])
    assert len(seen) == len(ids)
    directed = csr_matrix((np.ones(len(source), dtype=np.uint8), (source, target)),
                          shape=(len(ids), len(ids)))
    assert np.array_equal(np.asarray(directed.sum(axis=0)).ravel(), incoming)
    return directed.maximum(directed.T).tocsr(), directed.nnz


def read_inputs(previous, prior):
    dev = read(previous/'dev_gold.json')
    test = read(previous/'test_gold.json')
    zhu = read(previous/'split.json')
    assert set(dev).isdisjoint(test) and set(dev) | set(test) == set(zhu)
    cases = {k: dict(r, gold=(dev if r['split']=='dev' else test)[k]) for k,r in zhu.items()}
    external = read(prior/'external_private.json')
    assert set(cases).isdisjoint(external)
    public = read(Path('refine/results/external_topics.json'))
    assert {k: (r['query'],r['family']) for k,r in external.items()} == {
        k: (r['query'],r['family']) for k,r in public.items()}
    assert len(dev)==89 and len(test)==67 and len(external)==72
    return cases | external


def run(previous, prior, cache, refs, dest):
    dest.mkdir(parents=True, exist_ok=False)
    cases = read_inputs(previous, prior)
    with np.load(prior/'mini_queries.npz') as z:
        vectors = dict(zip(z['texts'].tolist(),z['matrix']))
    with np.load(cache) as z:
        hybrid = dict(zip(z['keys'].tolist(),z['pool'][:, :DEPTH]))
    archived = {k: r for panel in ('test','external')
                for k,r in read(Path('refine/results')/(panel+'_ids.json')).items()}
    saved_dev = read(Path('focused/results/dev_ids.json'))
    saved_eval = read(Path('focused/results/predictions.json'))
    records, timing, predictions = [], [], {}
    t = perf_counter()
    with closing(Recommender(Path('service'))) as db:
        service_s = perf_counter() - t
        assert len(db.ids)==130855
        t = perf_counter()
        lengths, postings = title_postings(db)
        title_s = perf_counter() - t
        t = perf_counter()
        edges, directed = graph(db.ids,refs,db.incoming)
        graph_s = perf_counter() - t
        print('Prepared graph and title index',directed,edges.nnz,title_s,graph_s)
        for key, r in sorted(cases.items()):
            q = r['query']
            terms = sorted(set(tokens(q)))
            tic = perf_counter()
            lexical = prefix(bm25(terms,db.lengths,db.postings))
            bm_ms = 1000*(perf_counter() - tic)
            tic = perf_counter()
            dense = prefix(db.x @ vectors[q],positive=False)
            mini_ms = 1000*(perf_counter() - tic)
            tic = perf_counter()
            title = bm25(terms,lengths,postings)
            hireview = prefix(title + edges @ title)
            hi_ms = 1000*(perf_counter() - tic)
            fused = hybrid[key]
            pools = {'BM25':lexical,'MiniLM':dense,'RRF':fused,'HiReview':hireview}
            pred = {method:[db.ids[p] for p in pool[:K]] for method,pool in pools.items()}
            earlier = saved_dev[key] if r['split']=='dev' else saved_eval[key]
            assert pred['RRF']==earlier['text'],key
            if key in archived:
                for new, old in [('BM25','bm25'),('MiniLM','mini'),('RRF','mini_rrf')]:
                    assert pred[new]==archived[key][old][:K],(key,new)
            elif r['split']=='dev':
                degree = db.incoming[fused]
                # Match the earlier normalization's stable ID ties for the
                # evaluated development cohort.
                from refine.final import unit_range
                values = unit_range(np.log1p(degree))
                positions = np.lexsort((fused,-values))[:K]
                pred['Citation-only'] = [db.ids[p] for p in fused[positions]]
                pools['Citation-only'] = fused
            predictions[key] = pred
            if r['split']=='external':
                timing.append(dict(key=key,BM25=bm_ms,MiniLM=mini_ms,HiReview=hi_ms))
            for view in ('gold','strict'):
                if view=='strict' and (r['split']!='external' or r['linked_family']):
                    continue
                gold = r.get(view,{})
                for method, pool in pools.items():
                    m = dict(panel=r['split'] if view=='gold' else 'strict', key=key,
                             family=r['family'],method=method,size=len(pool),eligible=len(gold),
                             fill=len(pred[method])/K)
                    m['pool_recall'] = sum(db.ids[i] in gold for i in pool)/len(gold) if gold else None
                    if method in ('HiReview','Citation-only'):
                        result = score(pred[method],gold,K)
                        m.update({f:result[f] for f in ('matched','hits','recall','breadth')})
                    records.append(m)
    pd.DataFrame(records).to_csv(dest/'added.csv',index=False)
    pd.DataFrame(timing).to_csv(dest/'timing_added.csv',index=False)
    save(dest/'added_ids.json',predictions)
    save(dest/'run.json',dict(queries=len(cases),depth=DEPTH,k=K,core_papers=130855,
                             directed_edges=directed,symmetric_nnz=edges.nnz,
                             checksums={p.name:file_hash(p) for p in [
                                 refs,cache,previous/'split.json',previous/'dev_gold.json',
                                 previous/'test_gold.json',prior/'external_private.json',
                                 prior/'mini_queries.npz',Path('service/manifest.json')]},
                             prepare_seconds=dict(service_open=service_s,title_index=title_s,graph=graph_s),
                             versions=dict(numpy=np.__version__,pandas=pd.__version__)))
    print('Saved results for',len(cases),'queries')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('previous',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('refs',type=Path)
    parser.add_argument('dest',type=Path)
    a = parser.parse_args()
    run(a.previous,a.prior,a.cache,a.refs,a.dest)
