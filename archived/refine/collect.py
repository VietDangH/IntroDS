"""Compact the experiment for offline verification without any document matrix."""
from pathlib import Path
import json,sys,csv,zipfile,hashlib
from comparison.encode import save
from refine.panels import read


def collect(root):
    results=root/'release'
    results.mkdir(exist_ok=True)
    for f in ['external_topics','lock','retrieval_summary','objective_summary','refinement','test_done','external_done']:
        save(results/(f+'.json'),read(root/(f+'.json')))
    save(results/'mini_manifest.json',read(root/'mini/manifest.json'))
    with (results/'development.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['stage','key','family','setting','matched','hits','pool_hits','size','recall','breadth'])
        for stage in ['retrieval','objective']:
            for p in sorted((root/stage).glob('*.json')):
                r=read(p)
                for m,s in r['metrics'].items():
                    w.writerow([stage,p.stem,r['family'],m,*[s[a] for a in ['matched','hits','pool_hits','size','recall','breadth']]])
    for task in ['test','external']:
        picks={}
        times={}
        with (results/(task+'.csv')).open('w',newline='') as out:
            w=None
            for p in sorted((root/task).glob('*.json')):
                r=read(p)
                picks[p.stem]=r['ids']
                times[p.stem]=r['times']
                if w is None:
                    w=csv.DictWriter(out,fieldnames=list(r['metrics'][0]))
                    w.writeheader()
                w.writerows(r['metrics'])
        assert len(picks)==read(root/(task+'_done.json'))['count']
        save(results/(task+'_ids.json'),picks)
        save(results/(task+'_times.json'),times)
    with zipfile.ZipFile(root/'results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(results.iterdir()):
            z.write(p,p.name)
    print('success',hashlib.sha256((root/'results.zip').read_bytes()).hexdigest())


if __name__=='__main__':
    collect(Path(sys.argv[1]))
