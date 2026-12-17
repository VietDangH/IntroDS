"""Reproduce macro outcomes and paired family-resampled intervals locally."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from refine.method import CFG,choose

ROOT=Path(__file__).parent/'results'


def summarize(root):
    rows=[];pairs=[]
    for task in ('external','test'):
        df=pd.read_csv(root/(task+'.csv'),dtype={'key':str,'family':str})
        picks=json.loads((root/(task+'_ids.json')).read_text())
        assert len(picks)=={'test':67,'external':72}[task]
        assert not df.duplicated(['key','view','k','method']).any()
        for r in df.itertuples():
            ids=picks[r.key][r.method]
            assert len(set(ids))==len(ids) and len(ids)<=30
            assert min(len(ids),r.k)==r.hits+r.unjudged
            assert 0<=r.matched<=r.hits<=r.pool_hits<=r.eligible
        for (view,k),tab in df.groupby(['view','k']):
            good=tab[tab.eligible>0].copy()
            good['pool_recall']=good.pool_hits/good.eligible
            variables=['matched','hits','recall','spread','breadth','support','pool_hits','pool_recall']
            by=good.groupby(['method','family'])[variables].mean()
            for name,group in tab.groupby('method'):
                linked=group[group.eligible>0]
                assert len(linked)==len(good.key.unique())
                family=by.loc[name]
                row=dict(panel=task,view=view,k=k,method=name,surveys=len(group),linked=len(linked),families=len(family),
                         known=int(linked.eligible.sum()),empty=int((group['fill']==0).sum()),underfilled=int((group['fill']<1).sum()),
                         zero_hits=int((linked.hits==0).sum()),**family.mean().to_dict())
                for m in ('distance','fill','size'):
                    row[m]=group.groupby('family')[m].mean().mean()
                rows.append(row)
            if k!=15:continue
            rng=np.random.default_rng(CFG['seed'])
            target=by.loc['Final']
            ix=rng.integers(0,len(target),(CFG['bootstrap'],len(target)))
            for m in sorted(set(tab.method)-{'Final'}):
                for field in ('matched','hits'):
                    d=(target[field]-by.loc[m][field]).to_numpy()
                    assert np.isfinite(d).all()
                    lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
                    pairs.append(dict(panel=task,view=view,reference=m,metric=field,delta=d.mean(),
                                      low=lo,high=hi,wins=sum(d>0),ties=sum(d==0),losses=sum(d<0)))
    pd.DataFrame(rows).to_csv(root/'summary.csv',index=False)
    pd.DataFrame(pairs).to_csv(root/'paired.csv',index=False)
    dev=pd.read_csv(root/'development.csv',dtype={'key':str,'family':str})
    ds=dev[dev.recall.notna()].groupby(['stage','setting','family'])[['matched','hits','pool_hits','size','recall','breadth']].mean().groupby(level=[0,1]).mean()
    ds['decision_score']=ds.matched+.25*ds.hits
    ds.to_csv(root/'development_summary.csv')
    for stage in ['retrieval','objective']:
        ref=json.loads((root/(stage+'_summary.json')).read_text())
        for key,row in ref.items():
            assert abs(ds.loc[(stage,key),'decision_score']-row['utility'])<1e-9
    assert choose({m:ds.loc[('retrieval',m+'/200/year'),'decision_score'] for m in CFG['retrieval']})==json.loads((root/'lock.json').read_text())['settings']['retrieval']


if __name__=='__main__':
    summarize(ROOT)
