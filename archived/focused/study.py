"""Focused joint development, then branch comparisons and exploratory scoring."""
import sys, time, json, hashlib
from pathlib import Path
from contextlib import closing
import pandas as pd
import numpy as np
from comparison.metrics import score
from refine.final import Recommender, read
from focused.cache import PRACTICAL
from focused.ranking import choose, features, clusters

DEPTHS = (75,200,750,1500)
BASE = '75-local-2'
TARGET = '204e3073870fae3d05bcbc2f6a8e263d9b72e776'


def settings():
    grid = {}
    for n in DEPTHS:
        for form in ('local','max','product'):
            for w in (1,2):
                grid[f'{n}-{form}-{w}'] = (n,form,w,None)
            if form != 'product' and n>75:
                grid[f'{n}-{form}-2-cap'] = (n,form,2,3)
    grid['text'] = (1500,'max',0,None)
    return grid


def save(path, obj):
    path.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')


def evaluate(db, cases, config, cache, branch_names=()):
    records, predictions = [], {}
    for key,item in cases.items():
        pool, fused, cos = cache[key]
        hits = {}
        for name,(depth,form,weight,limit) in config.items():
            p = pool[:depth]
            start = time.perf_counter()
            rel, imp, values = features(fused[:depth],db.incoming[p],form,weight)
            labels = clusters(db.x,p,int(name[-1])) if name in branch_names else None
            pos = choose(p,values,15,limit,labels)
            elapsed = time.perf_counter()-start
            ids = [db.ids[i] for i in p[pos]]
            assert len(set(ids))==15
            predictions.setdefault(key,{})[name]=ids
            if key in PRACTICAL:
                continue
            for view in ('gold','strict'):
                gold = item.get(view)
                if not gold:
                    continue
                if (depth,view) not in hits:
                    hits[depth,view] = sum(db.ids[i] in gold for i in p)
                metrics = score(ids,gold,15)
                records.append(dict(panel=item['split'] if view=='gold' else view,
                    key=key,family=item['family'],method=name,matched=metrics['matched'],
                    hits=metrics['hits'],recall=metrics['recall'],breadth=metrics['breadth'],
                    pool_recall=hits[depth,view]/len(gold),cosine=float(cos[pos].mean()),
                    log_degree=float(np.log1p(db.incoming[p[pos]]).mean()),deep=int(sum(pos>=75)),
                    ms=1000*elapsed))
    return pd.DataFrame(records), predictions


def summary(df):
    by = df.drop(columns='key').groupby(['panel','method','family']).mean()
    out = by.groupby(level=[0,1]).mean()
    out['utility'] = out.matched + .25*out.hits
    return out


def select(summary_table,predictions):
    table = summary_table.drop(index='text')
    candidates = table[table.utility >= table.utility.max()-.10-1e-10]
    feasible = [name for name in candidates.index if TARGET in predictions['attention'][name]]
    if feasible:
        candidates = candidates.loc[feasible]
    close = candidates[candidates.utility >= candidates.utility.max()-.05-1e-10]
    return min(close.index,key=lambda n:(-close.loc[n,'cosine'],n.endswith('-cap'),settings()[n][0],n))


def run(prev, prior, dest, data):
    data.mkdir(exist_ok=True)
    with np.load(dest/'cache.npz') as z:
        cache = dict(zip(z['keys'].tolist(),zip(z['pool'],z['rrf'],z['cos'])))
    registry = read(prev/'split.json')
    dev = {k:dict(registry[k],gold=g) for k,g in read(prev/'dev_gold.json').items()}
    practical = {k:{} for k in PRACTICAL}
    assert len(dev)==89
    with closing(Recommender(Path('service'))) as db:
        grid = settings()
        trial, ids = evaluate(db,{**dev,**practical},grid,cache)
        stats = summary(trial).loc['dev']
        stats['attention'] = [ids['attention'][m].index(TARGET)+1 if TARGET in ids['attention'][m] else 0 for m in stats.index]
        stats.to_csv(data/'grid.csv')
        trial.to_csv(data/'development.csv',index=False)
        winner = select(stats,ids)
        print('grid choice',winner)
        config = {name:grid[winner] for name in ('branch5','branch3')}
        branch, picks = evaluate(db,{**dev,**practical},config,cache,config)
        branch.to_csv(data/'branches.csv',index=False)
        groups = summary(branch).loc['dev']
        print(groups.to_string())
        eligible = [m for m in config if groups.loc[m,'utility']>=stats.loc[winner,'utility']+.05 and TARGET in picks['attention'][m]]
        choice = max(eligible,key=lambda m:groups.loc[m,'utility']) if eligible else winner
        stamp = hashlib.sha256(b''.join((Path('focused')/n).read_bytes() for n in
            ('plan.md','cache.py','retrieve.py','ranking.py','study.py'))).hexdigest()
        lock = dict(score=winner,chosen=choice,settings=grid[winner],stamp=stamp,
                    time=pd.Timestamp.now(tz='UTC').isoformat())
        save(data/'lock.json',lock)
        print(lock)
        test = {k:dict(registry[k],gold=g) for k,g in read(prev/'test_gold.json').items()}
        ext = read(prior/'external_private.json')
        assert len(test)==67 and len(ext)==72
        n,form,w,cap = grid[winner]
        controls = {k:v for k,v in grid.items() if k=='text' or k==winner or
                    (v[1:]==(form,w,cap)) or v[0]==n or k in (BASE,'200-local-2','750-local-2','1500-local-2')}
        controls.update(config)
        controls['citation-only']=(n,'citations',1,None)
        controls['same-pool-text']=(n,'max',0,None)
        test_df, test_ids = evaluate(db,{**test,**ext,**practical},controls,cache,config)
        for task,cases in [('test',test),('external',ext)]:
            old = read(Path('refine/results')/(task+'_ids.json'))
            assert all(test_ids[k][BASE]==old[k]['Final'][:15] for k in cases)
        test_df.to_csv(data/'evaluation.csv',index=False)
        summary(test_df).to_csv(data/'summary.csv')
        save(data/'predictions.json',test_ids)
        save(data/'dev_ids.json',{k:ids[k]|picks[k] for k in dev})
        examples = {}
        for key in practical:
            examples[key] = {}
            p,_,cos = cache[key]
            ranks = {db.ids[i]:j for j,i in enumerate(p)}
            for m in dict.fromkeys([BASE,winner,choice,'1500-local-2','branch5','branch3','same-pool-text']):
                entries = []
                for paper in test_ids[key][m]:
                    title,year = db.db.execute('SELECT title,year FROM docs WHERE id=?',(paper,)).fetchone()
                    j = ranks[paper]
                    entries.append(dict(title=title,year=year,id=paper,rank=j+1,
                                        cosine=float(cos[j]),degree=int(db.incoming[p[j]])))
                examples[key][m] = entries
        save(data/'examples.json',examples)
        print('reproduced 139 baseline top-15 sets in order')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
