"""Post-lock diagnostic. The results never feed into the release configuration."""
from math import log1p
import sys
from pathlib import Path
from contextlib import closing
import numpy as np
import pandas as pd
from literature_map.index import tokens
from refine.final import Recommender,read,unit_range,reciprocal
from comparison.metrics import score


def run(prev,root,path):
    with np.load(root/'mini_queries.npz') as data:
        qs=dict(zip(data['texts'].tolist(),data['matrix']))
    records=[]
    with closing(Recommender(path)) as db:
        n=len(db.ids)
        for task in ('dev','external','test'):
            cases=read(root/'external_private.json' if task=='external' else prev/'split.json')
            if task!='external':
                for key,g in read(prev/(task+'_gold.json')).items():
                    cases[key]['gold']=g
            if task!='dev':
                original=read(root/'release'/(task+'_ids.json'))
            for key,r in cases.items():
                if r['split']!=task: continue
                text=r['query']
                bm=np.zeros(n)
                for token in sorted(set(tokens(text))):
                    i,tf=db.postings(token)
                    bm[i]+=log1p((n-len(i)+.5)/(len(i)+.5))*2.2*tf/(tf+1.2*(.25+.75*db.lengths[i]/db.avg))
                d=db.x@qs[text]
                fusion=reciprocal(bm,True)+reciprocal(d)
                for name,v,depth in [('final',fusion,75),('wide',fusion,200),('lex',bm,75),('dense',d,75),
                                     ('citations',fusion,75),('weight1',fusion,75),('raw',fusion,75)]:
                    idx=np.flatnonzero(v>0) if name=='lex' else np.arange(n)
                    pool=idx[np.argsort(-v[idx],kind='stable')[:depth]]
                    ids=[]
                    if len(pool):
                        deg=db.incoming[pool]
                        g=unit_range(deg if name=='raw' else np.log1p(deg))
                        rel=unit_range(v[pool])
                        values=(0 if name=='citations' else rel)+(1 if name=='weight1' else 2)*g
                        ids=[db.ids[i] for i in pool[np.lexsort((pool,-values))[:15]]]
                    if task!='dev' and name=='final':
                        assert ids==original[key]['Final'][:15]
                    for view in ['gold','strict']:
                        if not r.get(view): continue
                        labels=r[view]
                        s=score(ids,labels,15)
                        records.append(dict(task=task if view=='gold' else view,key=key,family=r['family'],
                              method=name,matched=s['matched'],hits=s['hits'],
                              pool_recall=sum(db.ids[i] in labels for i in pool)/len(labels),ids=' '.join(ids)))
    df=pd.DataFrame(records)
    df.to_csv(root/'sensitivity_detail.csv',index=False)
    summary=df.groupby(['task','method','family'])[['matched','hits','pool_recall']].mean().groupby(level=[0,1]).mean()
    summary.to_csv(root/'sensitivity.csv')
    print(summary.round(3))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
