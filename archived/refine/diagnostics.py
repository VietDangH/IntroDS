"""Descriptive, post-lock age and citation exposure audit. No tuning."""
from pathlib import Path
import sys
from contextlib import closing
from collections import defaultdict
import numpy as np
from refine.final import Recommender,read
from comparison.encode import save


def audit(prev,root,path):
    with closing(Recommender(path)) as db:
        papers={k:(y,int(d)) for (k,y),d in zip(
            db.db.execute('SELECT id,year FROM docs ORDER BY id'), db.incoming, strict=True)}
    out={}
    for task in ('external','test'):
        topics=read(root/'external_private.json' if task=='external' else prev/'split.json')
        gold={k:r['gold'] for k,r in topics.items()} if task=='external' else read(prev/'test_gold.json')
        picks=read(root/'release'/(task+'_ids.json'))
        for method in ['E6_open','E6_target','TargetText','Final','PlusFacets']:
            samples=defaultdict(list)
            strata=defaultdict(lambda:[0,0])
            changes=[]
            for k,a in picks.items():
                chosen=set(a[method][:15])
                changes.append(len(chosen-set(a['Final'][:15])))
                y,d=np.array([papers[i] for i in chosen],float).T
                samples[topics[k]['family']].append([np.nanmean(y),np.mean(d==0),np.mean(d),np.mean(y>=2023)])
                for i in gold[k]:
                    year,deg=papers[i]
                    for group in ['zero' if deg==0 else 'positive','recent' if year and year>=2023 else 'older_or_missing']:
                        strata[group][0]+=int(i in chosen)
                        strata[group][1]+=1
            out[task+'/'+method]=dict(zip(['year','zero','mean_degree','since_2023'],
                np.mean([np.mean(x,0) for x in samples.values()],0)),micro_hits_total=strata,
                changed=sum(c>0 for c in changes),mean_swaps=np.mean(changes))
    save(root/'exposure.json',out)


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
