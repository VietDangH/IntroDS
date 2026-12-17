"""Rank parity, paired timing, and post-lock evidence on recovery of cited papers."""
from bisect import bisect_left
from pathlib import Path
from contextlib import closing
from time import perf_counter
import sys,platform
import numpy as np
import pandas as pd
from refine.final import Recommender, encoder, read
from focused.cache import PRACTICAL
from focused.study import save,BASE
from focused.final import recommend,organize


def benchmark(prev,prior,data):
    winner = read(data/'lock.json')['chosen']
    assert winner=='750-max-1'
    cases = {**read(prev/'split.json'),**read(prior/'external_private.json')}
    gold = {**read(prev/'dev_gold.json'),**read(prev/'test_gold.json')}
    ids = {**read(data/'predictions.json'),**read(data/'dev_ids.json')}
    with np.load(prior/'mini_queries.npz') as z:
        vectors = dict(zip(z['texts'].tolist(),z['matrix']))
    encode = encoder()
    group_examples = {}
    times, audit = [], []
    with closing(Recommender(Path('service'))) as db:
        degree = dict(zip(db.ids, db.incoming))
        def check(key, rows, method):
            assert [r['paperId'] for r in rows]==ids[key][method], (key,method)
        for key,topic in PRACTICAL.items():
            v = encode(topic)
            rows = recommend(db,topic,v,group=True)
            check(key,rows,winner)
            group_examples[key] = rows
        save(data/'live.json',group_examples)
        for key,item in sorted(cases.items()):
            text = item['query']
            v = vectors[text]
            if item['split']=='external':
                t = perf_counter()
                live_vector = encode(text)
                t1 = perf_counter()
                live = recommend(db,text,live_vector)
                t2 = perf_counter()
                grouped = organize(db,live)
                t3 = perf_counter()
                assert [r['paperId'] for r in live]==[r['paperId'] for r in grouped]
                operators = {BASE:db.rank,winner:lambda text,v:recommend(db,text,v)}
                rec = dict(key=key,encode=t1-t,live=t2-t,group=t3-t2,
                           overlap=len({r['paperId'] for r in live}&set(ids[key][winner])))
                for m in (list(operators) if len(times)%2 else list(operators)[::-1]):
                    start = perf_counter()
                    rows = operators[m](text,v)
                    rec[m] = perf_counter()-start
                    check(key,rows,m)
                times.append(rec)
            else:
                check(key,recommend(db,text,v),winner)
            for view in ('gold','strict'):
                labels = gold.get(key,item.get('gold')) if view=='gold' else item.get('strict')
                if not labels:
                    continue
                for m in (BASE,winner,'750-local-2','750-max-2'):
                    chosen = set(ids[key][m])
                    counts = [degree[i] for i in chosen]
                    def count(low,high):
                        relevant = {i for i in labels if low<=degree[i]<high}
                        return [len(chosen & relevant),len(relevant)]
                    audit.append(dict(panel=item['split'] if view=='gold' else view,key=key,method=m,
                        zero_selected=counts.count(0),degree_median=np.median(counts),
                        **dict(zip(['zero_hits','zero_total'],count(0,1))),
                        **dict(zip(['high_hits','high_total'],count(100,1e9))),
                        **dict(zip(['mid_hits','mid_total'],count(1,100)))))
    pd.DataFrame(times).to_csv(data/'timing.csv',index=False)
    pd.DataFrame(audit).to_csv(data/'exposure.csv',index=False)
    print('Checked 228 benchmark lists and 4 practical lists')
    print(pd.DataFrame(times).drop(columns='key').describe())


if __name__=='__main__':
    benchmark(*map(Path,sys.argv[1:]))
