"""Sequential development and evaluation. Save every topic before aggregating."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from collections import defaultdict
import sys, json, hashlib, datetime
import numpy as np
from comparison.legacy import Legacy,CudaPageRank
from comparison.encode import save,DATA,REF_SHA
from comparison.metrics import score
from literature_map.index import Index,file_hash
from literature_map.encoder import Specter
from literature_map.search import Settings,_Search
from refine.panels import read
from refine.method import CFG,ranked,candidate_scores,simple_graph,relevance,split_facets,broad,select,choose,scale


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_mini(folder,db):
    dest=folder/'mini'
    manifest=read(dest/'manifest.json')
    assert sum(f['n'] for f in manifest['files'].values())==db.n
    idx={k:i for i,k in enumerate(db.ids)}
    mat=np.zeros((db.n,384),dtype=np.float32)
    for f,v in manifest['files'].items():
        assert file_hash(dest/f)==v['sha']
        with np.load(dest/f) as block:
            mat[[idx[k] for k in block['ids'].tolist()]]=block['matrix']
    assert np.allclose(np.linalg.norm(mat,axis=1),1)
    return mat


def vectors(path):
    with np.load(path) as block:
        return dict(zip(block['texts'].tolist(),block['matrix']))


def table(engine,s,name,mini,depth,full=False):
    if name=='gated':
        values=s.rrf
        pool=np.array(s.order[:depth],dtype=int)
    else:
        values=candidate_scores(name,s.lex,s.cos,mini)
        pool=ranked(values,name=='bm25')[:depth]
    deg=engine.incoming[pool]
    years=engine.years[pool]
    g={m:simple_graph(m,deg,engine.cohort[pool]) for m in CFG['graphs'][:5]}
    facets={}
    legacy={}
    if full and len(pool):
        legacy,g['full'],tm=engine.run(pool,s.cos,values,30)
        assert tm['converged']
        topic=engine.cited_by@(np.clip(s.cos.astype(float),0,1)/engine.degree)
        g['topic']=scale(np.where(deg>0,topic[pool],np.nan))
        facets=split_facets(engine.coverage,engine.weights,years)
        facets['broad']=broad(s.db.matrix[pool],years,pool)
    elif full:
        g.update(full=np.zeros(0),topic=np.zeros(0))
    return SimpleNamespace(pool=pool,graph=g,values=values[pool],facets=facets,legacy=legacy,x=s.db.matrix[pool])


def pick(t,graph='none',facet='none',form='minmax',weight=1):
    return select(t.pool,relevance(t.values,form),t.graph[graph],weight,facet,t.facets,t.x,30)


def assess(db,t,positions,labels,k):
    ids=[db.ids[i] for i in positions[:k]]
    assert set(positions[:k])<=set(t.pool)
    out=score(ids,labels,k)
    out.update(size=len(t.pool),pool_hits=sum(db.ids[i] in labels for i in t.pool))
    return out


def means(records,key):
    by=defaultdict(list)
    for item in records.values():
        a=item['metrics'][key]
        if a['recall'] is not None:
            by[item['family']].append([a['matched'],a['hits'],a['pool_hits'],a['recall'],a['breadth']])
    avg=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0)
    return dict(zip(['matched','hits','pool_hits','recall','breadth'],avg),utility=avg[0]+.25*avg[1])


def development(db,engine,mini_mat,mini_queries,registry,root,stamp):
    decisions={}
    report={}
    for stage in ['retrieval','objective']:
        phase=root/stage
        phase.mkdir(exist_ok=True)
        records={}
        for key,r in registry.items():
            if r['split']!='dev': continue
            path=phase/(key+'.json')
            if path.exists():
                row=read(path)
                assert row['stamp']==stamp
                records[key]=row
                continue
            s=_Search(db,r['query'],Settings(),None)
            mini=mini_mat@mini_queries[r['query']]
            row={'metrics':{},'stamp':stamp,'family':r['family']}
            def log(label,t,*args):
                pos=pick(t,*args)
                row['metrics'][label]=assess(db,t,pos,r['gold'],15)
                if args==('full','both') and len(t.pool):
                    assert list(pos)==t.legacy['E6']
            if stage=='retrieval':
                for name in CFG['retrieval']:
                    for depth in CFG['depths']:
                        t=table(engine,s,name,mini,depth)
                        log(f'{name}/{depth}/year',t,'year')
                        if depth==200: log(name+'/200/text',t)
                for name in ('rrf','gated'):
                    t=table(engine,s,name,mini,200,True)
                    log('baseline/'+name,t,'full','both')
            else:
                t=table(engine,s,decisions['retrieval'],mini,decisions['depth'],True)
                for graph in CFG['graphs']:
                    for facet in CFG['facets'][:4]:
                        log(f'{graph}/{facet}',t,graph,facet)
                # Keep only the required features for stage 3, keyed by topic.
                path_npz=phase/(key+'.npz')
                np.savez_compressed(path_npz,pool=t.pool,values=t.values,**t.graph,
                    **{f+str(j):a for f,p in t.facets.items() for j,a in enumerate(p)})
                row['feature_sha']=file_hash(path_npz)
            save(path,row)
            records[key]=row
            if len(records)%15==0: print(stage,len(records))
        report[stage]={key:means(records,key) for key in next(iter(records.values()))['metrics']}
        u=lambda name:report[stage][name]['utility']
        if stage=='retrieval':
            method=choose({n:u(f'{n}/200/year') for n in CFG['retrieval']})
            decisions.update(retrieval=method,depth=choose({n:u(f'{method}/{n}/year') for n in CFG['depths']}))
        else:
            decisions['graph']=choose({g:max(u(g+'/'+f) for f in CFG['facets'][:4]) for g in CFG['graphs']})
        print('chosen',decisions)
        save(root/(stage+'_summary.json'),report[stage])
    graph=decisions['graph']
    stored={}
    for key,row in records.items():
        p=root/'objective'/(key+'.npz')
        assert file_hash(p)==row['feature_sha']
        with np.load(p) as a:
            t=SimpleNamespace(pool=a['pool'],values=a['values'],graph={graph:a[graph]},
                facets={f:(a[f+'0'],a[f+'1']) for f in ('time','branch','both','broad')},x=db.matrix[a['pool']])
        stored[key]=t
    def trial(form,w,facet):
        for key,t in stored.items():
            positions=pick(t,graph,facet,form,w)
            records[key]['metrics']['tmp']=assess(db,t,positions,registry[key]['gold'],15)
        return means(records,'tmp')
    scales={(form,w):trial(form,w,'none') for form in CFG['scales'] for w in [1,.5,2]}
    form,w=choose({k:v['utility'] for k,v in scales.items()})
    facets={f:trial(form,w,f) for f in CFG['facets']}
    decisions.update(scale=form,weight=w,facet=choose({k:v['utility'] for k,v in facets.items()}))
    save(root/'refinement.json',dict(scales={f'{f}/{w}':v for (f,w),v in scales.items()},facets=facets))
    save(root/'lock.json',dict(settings=decisions,stamp=stamp,utc=utc()))
    print('locked',decisions,utc())
    return decisions


def main(prev,root,task):
    modules=['study.py','method.py','protocol.json','plan.md','features.py','panels.py']
    stamp=hashlib.sha256(b''.join((Path(__file__).parent/m).read_bytes() for m in modules)).hexdigest()
    assert file_hash(DATA/'references_final.jsonl')==REF_SHA
    assert read('index/manifest.json')==read(prev/'assembled.json')['manifest']
    assert file_hash(prev/'queries.npz')==read(prev/'environment.json')['sha']
    q=vectors(prev/'queries.npz')
    mq=vectors(root/'mini_queries.npz')
    registry=read(prev/'split.json')
    if task=='dev':
        gold=read(prev/'dev_gold.json')
        for k,g in gold.items():registry[k]['gold']=g
    else:
        lock=read(root/'lock.json')
        assert lock['stamp']==stamp
        if task=='external':
            registry=read(root/'external_private.json')
            q.update(vectors(root/'external_queries.npz'))
        else:
            assert task=='test'
            for k,g in read(prev/'test_gold.json').items(): registry[k]['gold']=g
    enc=SimpleNamespace(width=768,signature=Specter.signature,query=q.__getitem__)
    with Index('index',enc) as db:
        mm=load_mini(root,db)
        engine=Legacy(db,DATA/'references_final.jsonl',[])
        engine.pagerank=CudaPageRank(engine.graph)
        if task=='dev':
            if (root/'lock.json').exists(): raise ValueError('Development is already locked')
            development(db,engine,mm,mq,registry,root,stamp)
        else:
            from refine.evaluate import evaluate
            evaluate(db,engine,mm,mq,registry,root,lock,task)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
