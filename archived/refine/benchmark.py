"""Paired sequential query benchmark, verification against archived predictions."""
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter as now
from collections import defaultdict
import sys, resource, platform
import numpy as np
import torch
from comparison.legacy import Legacy, CudaPageRank
from comparison.encode import DATA,save
from literature_map.index import Index
from literature_map.encoder import Specter
from literature_map.search import _Search,Settings
from refine.final import Recommender,encoder,prepare,read,CONFIG
from refine.study import vectors


def run(prev,root,target):
    assert read(root/'lock.json')['settings']==CONFIG
    torch.set_num_threads(1)
    report=dict(device=torch.cuda.get_device_name(0),cpu=platform.machine(),
                threads=torch.get_num_threads(),torch=str(torch.__version__),numpy=np.__version__)
    start=now()
    if not target.exists():
        prepare(root,target)
        report['prepare_seconds']=now()-start
    report['bytes']={p.name:p.stat().st_size for p in target.iterdir()}
    start=now()
    db=Recommender(target)
    report['open_seconds']=now()-start
    q=vectors(root/'mini_queries.npz')
    cases={}
    for task,meta in [('test',prev/'split.json'),('external',root/'external_topics.json')]:
        ids=read(root/'release'/(task+'_ids.json'))
        registry=read(meta)
        for key,expected in sorted(ids.items()):
            text=registry[key]['query']
            assert [r['paperId'] for r in db.rank(text,q[text],30)]==expected['Final']
            if task=='external':
                cases[key]=(text,expected)
    report['parity']=139
    print('parity 139')
    sample='positional embeddings'
    measurements=defaultdict(list)
    start=now()
    mini=encoder('cpu')
    report['cpu_load_seconds']=now()-start
    save(root/'example.json',dict(query=sample,results=db.rank(sample,mini(sample))))
    for key,(text,expected) in cases.items():
        start=now()
        v=mini(text)
        mid=now()
        live=db.rank(text,v)
        end=now()
        cached=db.rank(text,q[text])
        measurements['final_cached'].append(now()-end)
        measurements['minilm_cpu'].append(mid-start)
        measurements['final_cpu_live'].append(end-start)
        measurements['cpu_overlap'].append(len({r['paperId'] for r in live}&set(expected['Final'][:15])))
    report['peak_cpu_only_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    degrees=db.incoming
    db.close()
    del db,mini
    queries=vectors(root/'external_queries.npz')
    enc=SimpleNamespace(width=768,signature=Specter.signature,query=queries.__getitem__)
    start=now()
    with Index('index',enc) as db:
        engine=Legacy(db,DATA/'references_final.jsonl',[])
        engine.pagerank=CudaPageRank(engine.graph)
        assert np.array_equal(degrees,engine.incoming)
        report['legacy_open_seconds']=now()-start
        for mode,settings in [('E6_reference',Settings()),('E6_open',Settings(floor=-1))]:
            for key in [next(iter(cases)),*cases]:
                text,expected=cases[key]
                start=now()
                state=_Search(db,text,settings,None)
                mid=now()
                chosen,_,tm=engine.run(state.order[:200],state.cos,state.rrf,15)
                elapsed=now()-start-sum(tm['E'+str(i)] for i in range(1,6))
                assert [db.ids[i] for i in chosen['E6']]==expected[mode][:15],(key,mode)
                measurements[mode].append(elapsed)
                for n in ['graph','facets','E6']:
                    measurements[mode+'_'+n].append(tm[n])
                measurements[mode+'_retrieve'].append(mid-start)
            for k,v in measurements.items():
                if k.startswith(mode): v.pop(0)
            print(mode)
    report['keys']=list(cases)
    report['seconds_or_counts']=measurements
    report['mean_median_p95']={k:[np.mean(v),*np.quantile(v,[.5,.95])] for k,v in measurements.items()}
    save(root/'timing.json',report)
    print(report['mean_median_p95'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
