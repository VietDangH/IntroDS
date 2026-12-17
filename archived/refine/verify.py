"""Read-only checks for the distributed results. Run with assertions enabled."""
from pathlib import Path
import json
from uuid import uuid4
import shutil
import hashlib
import numpy as np
import pandas as pd
from refine.analyze import ROOT, summarize
from refine.method import CFG, choose
from refine.final import CONFIG, read


def verify(root=ROOT):
    if not __debug__:
        raise ValueError('Enable assertions for verification')
    src=Path(__file__).parent
    lock=read(root/'lock.json')
    code=['study.py','method.py','protocol.json','plan.md','features.py','panels.py']
    assert hashlib.sha256(b''.join((src/m).read_bytes() for m in code)).hexdigest()==lock['stamp']
    out=Path.cwd()/('.verify-'+uuid4().hex)
    out.mkdir()
    try:
        tables=['summary.csv','development_summary.csv','paired.csv']
        for p in root.iterdir():
            if p.name not in tables and p.is_file():
                shutil.copyfile(p,out/p.name)
        summarize(out)
        for name in tables:
            pd.testing.assert_frame_equal(pd.read_csv(root/name),pd.read_csv(out/name),rtol=1e-9,atol=1e-9)
    finally:
        for f in out.iterdir():
            f.unlink()
        out.rmdir()
    retrieval=read(root/'retrieval_summary.json')
    graph=read(root/'objective_summary.json')
    grid=read(root/'refinement.json')
    method=choose({m:retrieval[m+'/200/year']['utility'] for m in CFG['retrieval']})
    depth=choose({d:retrieval[f'{method}/{d}/year']['utility'] for d in CFG['depths']})
    signal=choose({g:max(graph[g+'/'+f]['utility'] for f in CFG['facets'][:4]) for g in CFG['graphs']})
    scale,w=choose({(s,w):grid['scales'][f'{s}/{w}']['utility'] for s in CFG['scales'] for w in [1,.5,2]})
    facet=choose({f:grid['facets'][f]['utility'] for f in CFG['facets']})
    assert dict(retrieval=method,depth=depth,graph=signal,scale=scale,weight=w,facet=facet)==lock['settings']==CONFIG
    dev=pd.read_csv(root/'development.csv',dtype={'key':str,'family':str})
    assert not dev.duplicated(['key','stage','setting']).any()
    assert dev.key.nunique()==89 and len(dev)==89*(len(retrieval)+len(graph))
    for task in ['test','external']:
        done=read(root/(task+'_done.json'))
        assert done['stamp']==hashlib.sha256((src/'evaluate.py').read_bytes()).hexdigest()
        assert lock['utc']<done['utc']
        ids=read(root/(task+'_ids.json'))
        assert done['count']==len(ids)
        assert all(len(p['Final'])==30 and p['Final']==p['NoFacets'] and
                   p['TargetText']==p['NoGraph']==p['JointDrop'] for p in ids.values())
        if task=='test':
            for mode,path in [('E6_reference','test.jsonl'),('E6_open','ungated/test.jsonl')]:
                prior=src.parent/'comparison/results'/path
                rows=[json.loads(l) for l in prior.read_text(encoding='utf8').splitlines()]
                old=[r for r in rows if r['method']=='OldFinal' and r['k']==15]
                assert len(old)==67 and all(ids[r['qid']][mode][:15]==r['ids'] for r in old)
        metrics=pd.read_csv(root/(task+'.csv'),dtype={'key':str,'family':str})
        assert set(metrics.key)==set(ids)
        for (key,view),g in metrics.groupby(['key','view']):
            assert len(g)==len(ids[key])*3 and set(g.method)==set(ids[key]) and set(g.k)==set(CFG['k'])
        if task=='external':
            topics=read(root/'external_topics.json')
            assert set(metrics[metrics.view=='strict'].key)=={k for k,r in topics.items() if not r['linked_family']}
    data=pd.read_csv(root/'sensitivity_detail.csv',dtype={'key':str,'family':str})
    means=data.groupby(['task','method','family'])[['matched','hits','pool_recall']].mean().groupby(level=[0,1]).mean()
    pd.testing.assert_frame_equal(means.reset_index(),pd.read_csv(root/'sensitivity.csv'),atol=1e-9)
    for key,stats in read(root/'timing.json')['seconds_or_counts'].items():
        assert len(stats)==72 and np.allclose([np.mean(stats),*np.quantile(stats,[.5,.95])],
                                read(root/'timing.json')['mean_median_p95'][key])
    print('Verified source lock, decisions, summaries, paired intervals, list structure, original E6 parity, sensitivity and timings.')


if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
