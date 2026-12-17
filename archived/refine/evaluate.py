"""Locked external comparison and exploratory reuse of the old test panel."""
import json,time
import numpy as np
from refine.study import table,pick,assess,utc,read
from refine.method import CFG
from comparison.encode import save
from literature_map.search import _Search,Settings
from literature_map.index import file_hash
from pathlib import Path


def predict(db,engine,mini,topic,config):
    start=time.perf_counter()
    state=_Search(db,topic,Settings(),None)
    times={'topic':time.perf_counter()-start}
    panels={}
    outputs={}
    def pool(name,depth=200,full=True):
        key=(name,depth)
        if key not in panels:
            tic=time.perf_counter()
            panels[key]=table(engine,state,name,mini,depth,full)
            times[f'{name}/{depth}']=time.perf_counter()-tic
        return panels[key]
    def add(name,t,*args):
        p=pick(t,*args)
        if args==('full','both') and len(t.pool):
            assert list(p)==t.legacy['E6']
        outputs[name]=(t,p)
    original=pool('gated')
    fusion=pool('rrf')
    target=pool(config['retrieval'],config['depth'])
    add('E6_reference',original,'full','both')
    add('E6_open',fusion,'full','both')
    add('E6_target',target,'full','both')
    add('RRF',fusion)
    for n in ['bm25','specter','mini','mini_rrf']:
        add(n,pool(n,full=False))
    add('SimpleYear',fusion,'year')
    g,f,a,w=(config[i] for i in ('graph','facet','scale','weight'))
    add('Final',target,g,f,a,w)
    add('TargetText',target)
    add('FinalOnRRF',fusion,g,f,a,w)
    add('NoGraph',target,'none',f,a,w)
    add('NoFacets',target,g,'none',a,w)
    add('YearNoFacets',target,'year')
    add('JointDrop',target,'none','none',a,w)
    add('FullGraphNoFacets',target,'full')
    add('PlusFacets',target,g,'both',a,w)
    times['wall']=time.perf_counter()-start
    return outputs,times


def evaluate(db,engine,mm,mq,registry,root,lock,task):
    folder=root/task
    folder.mkdir(exist_ok=True)
    start=time.perf_counter()
    print('START',task,utc())
    stamp=file_hash(Path(__file__))
    count=0
    for key,r in sorted(registry.items()):
        if r['split']!=task: continue
        path=folder/(key+'.json')
        count+=1
        if path.exists():
            assert read(path)['stamp']==stamp
            continue
        mini=mm@mq[r['query']]
        out,times=predict(db,engine,mini,r['query'],lock['settings'])
        metrics=[]
        for method,(pool,p) in out.items():
            for k in CFG['k']:
                pos=p[:k]
                a=db.matrix[pos].astype(float)
                div=float(1-(a@a.T)[np.triu_indices(len(a),1)].mean()) if len(a)>1 else None
                assert len(set(pos))==len(pos) and all(0<=i<db.n for i in pos)
                for view in (['gold','strict'] if task=='external' else ['gold']):
                    if view=='strict' and r['linked_family']:continue
                    labels=r[view]
                    s=assess(db,pool,pos,labels,k)
                    metrics.append(dict(key=key,family=r['family'],k=k,method=method,view=view,
                          eligible=len(labels),distance=div,**s))
        save(path,dict(stamp=stamp,metrics=metrics,times=times,ids={n:[db.ids[i] for i in p] for n,(t,p) in out.items()}))
        if count%10==0:print(task,count,time.perf_counter()-start)
    print(task,count,'complete',utc())
    save(root/(task+'_done.json'),dict(count=count,seconds=time.perf_counter()-start,stamp=stamp,utc=utc()))
