"""Build projected survey evidence. Inference uses only public topic strings."""
import json,re,unicodedata
from collections import defaultdict
from pathlib import Path
from comparison.prepare import query,family_words,divide
from comparison.encode import DATA,save
from literature_map.index import rows
from refine.features import external


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s or '').casefold()))


def jaccard(a,b):
    return len(a&b)/max(1,len(a|b))


def build(prev,root):
    zhu=read(prev/'split.json')
    gold={**read(prev/'dev_gold.json'),**read(prev/'test_gold.json')}
    prior=set().union(*gold.values())
    titles=defaultdict(list)
    for key,p in rows(DATA/'papers_final.jsonl'):
        titles[norm(p['title'])].append(key)
    cases={}
    for r in external():
        assert not titles.get(norm(r['survey'])) and not titles.get(norm(r['survey_topic']))
        paths=defaultdict(set)
        def walk(node,path):
            path=path+(node['name'],)
            for t in node.get('papers',[]) or []: paths[t].add(path)
            for child in node.get('subtopics',[]) or []: walk(child,path)
        walk(r['gt'],())
        a={p:str(i) for i,p in enumerate(sorted(set().union(*paths.values())))}
        matched=defaultdict(set)
        for title,ps in paths.items():
            options=titles.get(norm(title),[])
            if len(options)==1: matched[options[0]].update(a[p] for p in ps)
        labels={i:sorted(v) for i,v in matched.items()}
        q=query(r['survey_topic'])
        cross=[k for k,v in zhu.items() if jaccard(set(labels),set(gold[k]))>=.35 or
               jaccard(family_words(q),family_words(v['query']))>=.5]
        cases['z'+str(r['id'])]=dict(title=r['survey_topic'],query=q,gold=labels,total=len(paths),cross=cross)
    divide(cases)
    linked={v['family'] for v in cases.values() if v['cross']}
    for v in cases.values():
        v['strict']={i:ps for i,ps in v['gold'].items() if i not in prior} if v['family'] not in linked else {}
        v['linked_family']=v['family'] in linked
        v['split']='external'
    assert len(cases)==72
    save(root/'external_private.json',cases)
    save(root/'external_topics.json',{k:{f:v[f] for f in ('family','total','query','cross','linked_family')} for k,v in cases.items()})
    print('External cases, linked families, full and stricter evidence',len(cases),len(linked),
          [(f,sum(bool(v[f]) for v in cases.values()),sum(len(v[f]) for v in cases.values())) for f in ['gold','strict']])


if __name__=='__main__':
    import sys
    build(*map(Path,sys.argv[1:]))
