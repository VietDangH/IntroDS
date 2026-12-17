"""Join archived top-15 metrics with new HiReview results and matched-depth recall."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from comparison.encode import save
from refine.final import read

ROOT = Path(__file__).resolve().parent.parent
METRICS = ['matched','hits','recall','breadth']
METHODS = ['Final E6','BM25','MiniLM','RRF','Citation-only','HiReview']
PANELS = ['dev','test','external','strict']
KEY = ['panel','key','family','method']


def csv(path):
    return pd.read_csv(path,dtype={'key':str,'family':str})


def make(root, dest):
    added = csv(dest/'added.csv')
    predictions = read(dest/'added_ids.json')
    assert len(predictions)==228
    focused = root/'focused/results'
    refine = root/'refine/results'
    lock = read(focused/'lock.json')
    assert lock['settings']==[750,'max',1,None] and lock['chosen']=='750-max-1'
    saved_dev = read(focused/'dev_ids.json')
    saved_eval = read(focused/'predictions.json')
    all_lists = {}
    for key, picks in predictions.items():
        original = saved_dev[key] if key in saved_dev else saved_eval[key]
        hybrid = original['text'] if key in saved_dev else original['same-pool-text']
        assert picks['RRF']==hybrid
        selected = {**picks,'Final E6':original[lock['chosen']]}
        if 'Citation-only' not in selected:
            selected['Citation-only'] = original['citation-only']
        assert set(selected)==set(METHODS)
        assert all(len(set(ids))==len(ids)<=15 for ids in selected.values())
        all_lists[key] = selected
    dev = csv(focused/'development.csv')
    evaluation = csv(focused/'evaluation.csv')
    archived_setup = pd.concat([
        dev[dev.method.isin([lock['chosen'],'text'])].replace({'method':{'text':'RRF'}}),
        evaluation[evaluation.method.isin([lock['chosen'],'same-pool-text','citation-only'])]
        .replace({'method':{'same-pool-text':'RRF','citation-only':'Citation-only'}})
    ]).replace({'method':{lock['chosen']:'Final E6'}})
    archived_setup = archived_setup[KEY+METRICS+['pool_recall']]
    archived_setup['metric_source'] = 'focused archived'
    dev_text = csv(refine/'development.csv')
    dev_text = dev_text[dev_text.setting.isin(['bm25/200/text','mini/200/text'])]
    dev_text = dev_text.assign(panel='dev',method=dev_text.setting.map({
        'bm25/200/text':'BM25','mini/200/text':'MiniLM'}))
    test_text = []
    for source in ('test','external'):
        frame = csv(refine/(source+'.csv'))
        frame = frame[(frame.k==15)&frame.method.isin(['bm25','mini'])].copy()
        frame['panel'] = np.where(frame.view=='strict','strict',source)
        test_text.append(frame.replace({'method':{'bm25':'BM25','mini':'MiniLM'}}))
    archived_text = pd.concat([dev_text,*test_text])[KEY+METRICS]
    archived_text['metric_source'] = 'refine archived'
    fresh = added[added.method.eq('HiReview') | added.method.eq('Citation-only')][KEY+METRICS]
    fresh = fresh.assign(metric_source='new')
    results = pd.concat([archived_setup,archived_text,fresh],ignore_index=True)
    # Retain cases with no known papers for list-length/fill reporting. Their
    # relevance metrics are undefined on every method.
    common = added[added.method=='BM25'][KEY[:3]+['eligible']].drop_duplicates()
    assert not common.duplicated(['panel','key']).any()
    methods = pd.DataFrame({'method':METHODS})
    universe = common.merge(methods,how='cross')
    df = universe.merge(results,on=KEY,how='left',validate='one_to_one')
    coverage = added[KEY+['pool_recall','size','fill']].rename(columns={'pool_recall':'depth750'})
    df = df.merge(coverage,on=KEY,how='left',validate='one_to_one')
    both = df.pool_recall.notna() & df.depth750.notna() & ~((df.panel=='dev')&(df.method=='RRF'))
    assert np.allclose(df.loc[both,'pool_recall'],df.loc[both,'depth750'])
    df.loc[(df.panel=='dev')&(df.method=='RRF'),'pool_recall'] = np.nan
    df['pool_recall'] = df.depth750.combine_first(df.pool_recall)
    df.drop(columns='depth750',inplace=True)
    df.loc[df.method.isin(['Final E6','Citation-only']),['size','fill']] = [750,1]
    df.loc[df.eligible.eq(0),METRICS] = np.nan
    assert not df[['size','fill']].isna().any().any()
    assert all(np.isclose(len(all_lists[r.key][r.method])/15,r.fill) for r in df.itertuples())
    assert df[df.eligible.gt(0)][METRICS+['pool_recall']].notna().all().all()
    assert (df.loc[df.eligible.gt(0),'recall'] <= df.loc[df.eligible.gt(0),'pool_recall']+1e-12).all()
    assert (df.matched.dropna()<=df.hits.dropna()).all()
    for panel, expected in zip(PANELS,[(89,88,47),(67,65,59),(72,71,55),(26,24,24)]):
        rows = df[(df.panel==panel)&(df.method=='Final E6')]
        linked = rows[rows.eligible.gt(0)]
        assert (len(rows),len(linked),linked.family.nunique())==expected
    df.to_csv(dest/'query_metrics.csv',index=False)
    save(dest/'predictions.json',all_lists)

    linked = df[df.eligible.gt(0)]
    by = linked.groupby(['panel','method','family'])[METRICS+['pool_recall']].mean()
    table = by.groupby(['panel','method']).mean()
    full = df.assign(underfilled=df['fill']<1).groupby(['panel','method'])
    table = table.assign(top15_fill=full['fill'].mean(),underfilled=full['underfilled'].sum(),
                         mean_candidates=full['size'].mean())
    panel_order = pd.MultiIndex.from_product([PANELS,METHODS],names=['panel','method'])
    table.reindex(panel_order).to_csv(dest/'summary.csv')
    paired = []
    for panel in PANELS:
        vals = by.loc[panel].unstack('method')
        rng = np.random.default_rng(61213)
        ix = rng.integers(len(vals),size=(10000,len(vals)))
        for m in METHODS[1:]:
            for metric in ('matched','hits'):
                delta = (vals[metric]['Final E6']-vals[metric][m]).to_numpy()
                low,high = np.quantile(delta[ix].mean(axis=1),[.025,.975])
                paired.append(dict(panel=panel,baseline=m,metric=metric,delta=delta.mean(),low=low,high=high,
                                   wins=sum(delta>0),ties=sum(delta==0),losses=sum(delta<0)))
    pd.DataFrame(paired).to_csv(dest/'paired.csv',index=False)

    measured = csv(dest/'timing_added.csv')
    baseline_times = csv(focused/'timing.csv')
    selection = evaluation[evaluation.panel.eq('external')].groupby('method')
    assert len(measured)==len(baseline_times)==72 and set(measured.key)==set(baseline_times.key)
    costs = []
    def add(method, phase, sample, source, values):
        q = np.quantile(values,[.5,.95])
        costs.append(dict(method=method,phase=phase,n=len(values),median_ms=q[0],p95_ms=q[1],
                          sample=sample,source=source))
    for method in ('BM25','MiniLM','HiReview'):
        add(method,'scoring and pool retrieval','all transfer topics','new',measured[method])
    for method, name in [('RRF','same-pool-text'),('Citation-only','citation-only'),('Final E6',lock['chosen'])]:
        add(method,'post-retrieval selector','linked transfer topics','archived',selection.get_group(name).ms)
    add('Final E6','retrieval, selector and metadata','all transfer topics','archived',1000*baseline_times[lock['chosen']])
    add('Final E6','online query incl. encoding and metadata','all transfer topics','archived',
        1000*(baseline_times.live+baseline_times.encode))
    add('MiniLM encoder','query encoding','all transfer topics','archived',1000*baseline_times.encode)
    pd.DataFrame(costs).to_csv(dest/'costs.csv',index=False)
    print(table.reindex(panel_order).round(4).to_string())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    make(ROOT,args.dest)
