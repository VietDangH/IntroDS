"""Check archived predictions, regenerate family summaries, and compute paired deltas."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from focused.study import read,summary,select,BASE,settings,TARGET

HERE = Path(__file__).parent


def verify(data):
    lock = read(data/'lock.json')
    expected = hashlib.sha256(b''.join((HERE/n).read_bytes() for n in
        ('plan.md','cache.py','retrieve.py','ranking.py','study.py'))).hexdigest()
    assert lock['stamp']==expected
    winner = lock['chosen']
    def table(name):
        return pd.read_csv(data/(name+'.csv'),dtype={'key':str,'family':str})
    def check_rows(df,predictions):
        assert not df.duplicated(['panel','method','key']).any()
        assert ((df.matched<=df.hits)&(df.hits<=15)&(df.recall<=df.pool_recall)).all()
        for key,method in df[['key','method']].itertuples(index=False):
            assert len(set(predictions[key][method]))==len(predictions[key][method])==15
    dev = table('development')
    branches = table('branches')
    evaluation = table('evaluation')
    check_rows(pd.concat([dev,branches]),read(data/'dev_ids.json'))
    ids = read(data/'predictions.json')
    check_rows(evaluation,ids)
    assert len(dev)==88*len(settings()) and len(branches)==176
    assert len(read(data/'dev_ids.json'))==89
    assert evaluation.groupby('panel').key.nunique().to_dict()==dict(external=71,strict=24,test=65)
    grid = table('grid').set_index('method')
    pd.testing.assert_frame_equal(summary(dev).loc['dev'],grid.drop(columns='attention'),atol=1e-9)
    reconstructed = {'attention':{name:([TARGET] if rank else []) for name,rank in grid.attention.items()}}
    chosen = select(grid,reconstructed)
    assert chosen==lock['score']==winner=='750-max-1'
    assert max(summary(branches).utility)<grid.loc[winner,'utility']+.05
    assert list(settings()[winner])==lock['settings']
    pd.testing.assert_frame_equal(summary(evaluation).reset_index(),table('summary'),atol=1e-9)
    for task in ('test','external'):
        old = read(HERE.parent/'refine/results'/(task+'_ids.json'))
        assert all(ids[k][BASE]==v['Final'][:15] for k,v in old.items())
    for key,rows in read(data/'live.json').items():
        assert ids[key][winner]==[r['paperId'] for r in rows]
        assert all(abs(r['score']-r['relevance']-r['importance'])<1e-10 for r in rows)
    assert ids['attention'][winner].index(TARGET)==10
    pairs=[]
    for panel,sub in evaluation.groupby('panel'):
        for metric in ('matched','hits'):
            values = sub.groupby(['family','method'])[metric].mean().unstack()
            assert not values.isna().any().any()
            rng = np.random.default_rng(61213)
            draws = rng.integers(len(values),size=(10000,len(values)))
            for control in values.columns.drop(winner):
                d = (values[winner]-values[control]).to_numpy()
                lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
                pairs.append(dict(panel=panel,metric=metric,control=control,delta=d.mean(),low=lo,high=hi,
                                  wins=sum(d>0),ties=sum(d==0),losses=sum(d<0)))
    results=pd.DataFrame(pairs)
    if (data/'paired.csv').exists():
        pd.testing.assert_frame_equal(results,table('paired'),atol=1e-9)
    else:
        results.to_csv(data/'paired.csv',index=False)
    print(results[results.control==BASE].round(4).to_string(index=False))
    print(table('timing').drop(columns='key').describe().round(4))
    print(table('exposure').groupby(['panel','method']).sum(numeric_only=True).to_string())


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
