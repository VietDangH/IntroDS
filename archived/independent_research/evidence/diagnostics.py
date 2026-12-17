"""Reproduce the descriptive checks in report 05 in a Colab CPU runtime.
First mount Drive read-only at /content/drive. Requires the three current input
tables, NumPy, SciPy and requests. Downloads two public annotation files to RAM.
No writing, indexing for search, modeling, training or scoring. Schema excerpts
from the live inspection omitted. Verify all five hashes against observations.json.
"""
from pathlib import Path
base = Path('/content/drive/MyDrive/s2_data')
assert base.is_dir(), 'Read-only Drive mount required'

# Public benchmark schema check. No local identifiers sent to any service.
import requests, json, hashlib, io, zipfile
urls=['https://raw.githubusercontent.com/KongLongGeFDU/TaxoBench/main/dataset/data.jsonl','https://raw.githubusercontent.com/zhukun1020/TaxoBench-CS/main/data/ground_new.zip']
expected_hashes = {
    urls[0]: '62ec5881554a44cd310a785963f347b1747c9003eafdc0658f4eaf142c0b5b64',
    urls[1]: 'a7141b1dfaccd21b42a23bead4bcc3acc813ed1aba2611d28ba41b2e888fd810',
    'papers_final.jsonl': '2ea09967d7d9d004e2cfabc8c1421580947d97c9e808783df6add62e8523be2a',
    'outside_papers.jsonl': '029169a4bb0cf1d60e6e2426db05605101888ed293d07efddc3ec1e9474e734d',
    'references_final.jsonl': '5beada716673b854b44a5a4ff149bcaf664638bbc888a00532a2d588da8a6852'
}
def require_expected_hash(source, value):
    if value != expected_hashes[source]:
        raise ValueError(f'Input has changed since the reported audit: {source}')

def get_public(url):
    r=requests.get(url,timeout=35)
    print(r.status_code,len(r.content),hashlib.sha256(r.content).hexdigest())
    r.raise_for_status()
    require_expected_hash(url, hashlib.sha256(r.content).hexdigest())
    return r.content
tb=[json.loads(l) for l in get_public(urls[0]).splitlines() if l.strip()]

z=zipfile.ZipFile(io.BytesIO(get_public(urls[1])))
print(len(z.namelist()),z.namelist()[:5])
print([(n,z.getinfo(n).file_size) for n in z.namelist() if n.endswith(('.md','.json','.txt'))][:6])

zc={n:json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
z0=next(iter(zc.values()))


print('pdfs, expected',sum(len(p['pdfs']) for p in tb),sum(p['gt_paper_count'] for p in tb))


# Count unique paper memberships within each released hierarchy, no inference.
from collections import Counter,defaultdict
import re, numpy as np
def zpaths(s):
    m=defaultdict(set); unknown=[]
    ids=set(s['papers_index'])
    def walk(node,path):
        for k,v in node.items():
            if k in ids:
                m[k].add(path)
                if v: unknown.append('nested under ID')
            elif v: walk(v,path+(k,))
            else: unknown.append(k)
    walk(s['taxo_tree'],())
    return m,unknown
zz=[zpaths(v) for v in zc.values()]
def tpaths(s):
    m=defaultdict(set)
    def walk(node,path):
        path=path+(node['name'],)
        for p in node.get('papers',[]) or []: m[p].add(path)
        for c in node.get('subtopics',[]) or []: walk(c,path)
    walk(s['gt'],())
    return m
tt=[tpaths(v) for v in tb]
def summarize(maps):
    print('maps, within-map IDs, global IDs, paths assigned, multi-path IDs, maps with multi-path IDs, median papers/map, singleton paths')
    print(len(maps),sum(map(len,maps)),len(set().union(*maps)),sum(len(ps) for m in maps for ps in m.values()),sum(len(ps)>1 for m in maps for ps in m.values()),sum(any(len(ps)>1 for ps in m.values()) for m in maps),np.median(list(map(len,maps))),sum(v==1 for m in maps for v in Counter(p for ps in m.values() for p in ps).values()))
print('Zhu inventory, indexed, unknown leaves',sum(len(s['papers']) for s in zc.values()),sum(len(s['papers_index']) for s in zc.values()),sum(len(u) for m,u in zz))
zm=[m for m,u in zz]
summarize(zm);summarize(tt)
print('Zhu unique IDs only in inventory, Zhang title disagreements',sum(len(set(s['papers_index'])-m.keys()) for s,m in zip(zc.values(),zm)),sum(len({p['title'] for p in s['pdfs']}^m.keys()) for s,m in zip(tb,tt)))
print('Unknown shape',Counter((len(str(k)),bool(re.fullmatch('[0-9a-f]{40}',str(k)))) for m,u in zz for k in u).most_common(5))
print('Zhu keys',list(z0['papers']['0']))

# Read-only diagnostic: can each venue/year support text and reference evidence?
import numpy as np, json, hashlib, unicodedata, re
from collections import Counter, defaultdict
from pathlib import Path
base = Path('/content/drive/MyDrive/s2_data')
digests = {}
def rows(filename):
    h=hashlib.sha256()
    with (base/filename).open('rb') as stream:
        for raw in stream:
            h.update(raw)
            yield json.loads(raw)
    digests[filename]=h.hexdigest()
    require_expected_hash(filename, digests[filename])
def norm(t):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',t or '').casefold()))
docs={}; titles=defaultdict(list); corpus_ids=Counter()
for p in rows('papers_final.jsonl'):
    i=p['paperId']; a=p['abstract'] or ''
    docs[i]=(p['conference'],p['year'],len(a.split()))
    titles[norm(p['title'])].append(i)
    x=p['externalIds'].get('CorpusId')
    if x is not None: corpus_ids[str(x)]+=1
# No outside text or other metadata used
out={p['paperId'] for p in rows('outside_papers.jsonl')}
assert len(docs)==130855 and len(out)==277741 and not out.intersection(docs)
years=sorted({y for v,y,n in docs.values()})
venues=sorted({v for v,y,n in docs.values()})
vc=Counter((v,y) for v,y,n in docs.values())
print('years',years)
for v in venues: print(v,[vc[v,y] for y in years])
print('title keys, collision groups, involved rows, nonunique CorpusId keys',len(titles),sum(len(z)>1 for z in titles.values()),sum(len(z) for z in titles.values() if len(z)>1),sum(z>1 for z in corpus_ids.values()))
print('nonblank abstract whitespace tokens p5 p25 p50 p75 p95 p99 max', np.percentile([n for v,y,n in docs.values() if n],[5,25,50,75,95,99,100]))
print(digests)

# Count only observed reference relationships. No retrieval, partitioning or edge prediction.
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
idx={k:i for i,k in enumerate(docs)}
N=len(idx)
s=[]; t=[]; extra=Counter(); source_stats={}; forward=0; ties=0
for row in rows('references_final.jsonl'):
    i=row['paperId']; targets=row['references']
    local=[j for j in targets if j in idx]
    cat=sum(j in out for j in targets)
    extra.update(j for j in targets if j not in idx)
    s.extend([idx[i]]*len(local))
    t.extend(idx[j] for j in local)
    forward+=sum(docs[j][1]>docs[i][1] for j in local)
    ties+=sum(docs[j][1]==docs[i][1] for j in local)
    source_stats[i]=(len(targets),len(local),cat,len(targets)-len(local)-cat)
assert source_stats.keys()==docs.keys()
A=sp.csr_matrix((np.ones(len(s),np.uint8),(s,t)),shape=(N,N))
c,lab=connected_components(A,directed=False)
indeg=np.bincount(t,minlength=N)
print('sha256',digests)
print('occurrences total C O U',np.sum(list(source_stats.values()),axis=0))
print('targets C O U, noncore seen once, U seen 2+',sum(indeg>0),len(out.intersection(extra)),len(extra.keys()-out),sum(v==1 for v in extra.values()),sum(v>=2 and k not in out for k,v in extra.items()))
print('cc, largest, isolates, later, same yr',c,np.bincount(lab).max(),sum(np.bincount(lab)==1),forward,ties)
print('max core indegree, top ceil 1% edges, max noncore, noncore wedges, top identity wedges',indeg.max(),sum(sorted(indeg,reverse=True)[:int(np.ceil(N*.01))]),max(extra.values()),sum(d*(d-1)//2 for d in extra.values()),max(extra.values())*(max(extra.values())-1)//2)
print('all, venue, year: n, blank abstract, empty refs, no core target, no observed core citer, both blank abstract and empty refs, core edges, all edges')
for axis,levels in [(-1,['all']),(0,venues),(1,years)]:
    for level in levels:
        print(level,*np.sum([(1,x[2]==0,source_stats[k][0]==0,source_stats[k][1]==0,indeg[idx[k]]==0,x[2]==0 and source_stats[k][0]==0,source_stats[k][1],source_stats[k][0]) for k,x in docs.items() if axis==-1 or x[axis]==level],axis=0))

# Exact-ID and title-key availability diagnostics, not relevance or method evaluation.
def mapping(maps,resolve):
    status=Counter(); results=[]
    for m in maps:
        full=Counter();kept=Counter();multi=0; total=0; kept_ids=set()
        for k,paths in m.items():
            full.update(paths)
            outcome,i=resolve(k)
            status[outcome]+=1
            if i is not None:
                kept.update(paths)
                kept_ids.add(i)
                total+=1
                multi+=int(len(paths)>1)
        results.append([len(m),total,len(full),len(kept),sum(n>1 for n in kept.values()),multi,len(kept_ids)])
    a=np.array(results)
    print(status, 'paper instances, mapped, paths, kept, kept with >=2, multi, distinct within-map matched',a.sum(axis=0))
    print('maps with any, >=2 paths, >=2 paths of size >=2, any multi, median share, mapped p25/50/75',sum(a[:,1]>0),sum(a[:,3]>=2),sum(a[:,4]>=2),sum(a[:,5]>0),round(np.median(a[:,1]/np.maximum(a[:,0],1)),4),np.percentile(a[:,1],[25,50,75]))
    return a
def exact(k):
    if k in docs: return ('direct',k)
    return ('outside' if k in out else 'unlisted' if k in extra else 'unseen',None)
def strict_title(k):
    matches=titles.get(norm(k),[])
    return ('one',matches[0]) if len(matches)==1 else ('collision' if matches else 'unresolved',None)
za=mapping(zm,exact)
ta=mapping(tt,strict_title)
print('distinct core IDs from Zhu',len(set().union(*zm)&docs.keys()))

# Link validity and graph confounds. External identifiers only, no external paper text used as evidence.
import itertools, math
ext=defaultdict(dict); look=defaultdict(lambda:defaultdict(set)); tokens={}; byyear=defaultdict(list)
for row in rows('papers_final.jsonl'):
    k=row['paperId']
    byyear[docs[k][:2]].append(k)
    tokens[k]={w for w in norm(row['title']).split() if len(w)>=4}
    for a,v in row['externalIds'].items():
        if a in ['DOI','ArXiv','CorpusId','DBLP'] and v:
            w=str(v).strip().casefold()
            ext[k][a]=w
            look[a][w].add(k)
print('nonunique crosswalk keys',[(k,sum(len(u)>1 for u in d.values())) for k,d in look.items()])
print('blank by ECCV year',[(yr,sum(v=='ECCV' and y==yr and a==0 for v,y,a in docs.values())) for yr in years[::2]])
print('empty refs by venue in 2025, 2026',[(v,*(sum(docs[k][0]==v and docs[k][1]==y and source_stats[k][0]==0 for k in docs) for y in (2025,2026))) for v in venues])
conf=Counter(); single=Counter(); gyear=Counter(); zids=[]; qyrs=[]; svcores=0
for survey,m in zip(zc.values(),zm):
    y=2000+int(survey['arxiv_id'][:2]); qyrs.append(y)
    svcores+=int(survey['arxiv_id'].lower() in look['ArXiv'])
    zids.append(set(m)&docs.keys())
    for k in m:
        info=survey['papers'][str(survey['papers_index'][k])]
        assert info['paperId']==k
        ids={a:str(v).strip().casefold() for a,v in (info.get('externalIds') or {}).items() if a in look and v}
        matches=set().union(*(look[a].get(v,set()) for a,v in ids.items()))
        if k in docs:
            conf['support' if matches=={k} else 'no crosslink' if not matches else 'check']+=1
            gyear['earlier' if docs[k][1]<y else 'same' if docs[k][1]==y else 'later']+=1
        else: single[len(matches)]+=1
print('Zhu support, other candidate crosslinks, by coarse survey arxiv-year, survey IDs in core',conf,single,gyear,svcores)
print('arxiv-year counts',Counter(qyrs))
def survivorship(idsets):
    print('maps with >=2 paths each size>=2, sharing pairs, other pairs, both signs per topic, overlap papers, non-nested repeated IDs')
    pairs=[]; overlaps=0; splitpaths=0; usable=0
    for m,kept in zip(zm,idsets):
        groups=Counter(p for k in kept for p in m[k])
        usable+=sum(v>=2 for v in groups.values())>=2
        shared=sum(bool(m[a]&m[b]) for a,b in itertools.combinations(kept,2))
        pairs.append((shared,math.comb(len(kept),2)-shared))
        overlaps+=sum(len(m[k])>1 for k in kept)
        splitpaths+=sum(any(a[:len(b)]!=b and b[:len(a)]!=a for a,b in itertools.combinations(m[k],2)) for k in kept)
    print(usable,*np.sum(pairs,axis=0),sum(a>0 and b>0 for a,b in pairs),overlaps,splitpaths)
survivorship(zids)
early=[{k for k in ids if docs[k][1]<y} for ids,y in zip(zids,qyrs)]
survivorship(early)
print('Zhu pairwise paper sharing among surveys, largest ID multiplicity, ID frequency >=2')
freq=Counter(k for ids in zids for k in ids)
print(sum(bool(a&b) for a,b in itertools.combinations(zids,2)),max(freq.values()),sum(v>1 for v in freq.values()))
print('cross-release potential overlap',len(set().union(*zids)&{strict_title(k)[1] for m in tt for k in m}))

# How much independent overlap supervision exists? Inspect release labels only.
def compare_sources(maps, idsets):
    occurrences=defaultdict(list); memberships=Counter(); distinct=Counter()
    for m,ids in zip(maps,idsets):
        memberships.update(k for k in ids if len(m[k])>1)
        groupmembers=defaultdict(set)
        for k in ids:
            for p in m[k]: groupmembers[p].add(k)
        for k in ids:
            gs={frozenset(groupmembers[p]) for p in m[k] if len(groupmembers[p])>1}
            if len(gs)>1: distinct[k]+=1
        for x,y in itertools.combinations(sorted(ids),2):
            occurrences[x,y].append(bool(m[x]&m[y]))
    print('unique pairs, repeated pairs, disagree across sources, unique multi, multi in >=2 distinct nonsingleton groups (occurrences, unique)')
    print(len(occurrences),sum(len(v)>1 for v in occurrences.values()),sum(len(set(v))>1 for v in occurrences.values()),len(memberships),sum(distinct.values()),len(distinct))
compare_sources(zm,zids)
compare_sources(zm,early)
links=sp.csr_matrix([[bool(i&j) for j in zids] for i in zids])
print('survey pair sharing connected-component sizes',sorted(np.bincount(connected_components(links,directed=False)[1]),reverse=True))
print('Projection of paths: with any mapped pair, multiple different nonsingleton sets, non-identical covered paths')
def projected(maps, idsets):
    counts=Counter()
    for m,ids in zip(maps,idsets):
        paths=defaultdict(set)
        for k in ids:
            for p in m[k]: paths[p].add(k)
        groups={frozenset(g) for g in paths.values() if len(g)>1}
        counts['any pair']+=int(len(groups)>0)
        counts['>=2 distinct']+=int(len(groups)>1)
        counts['unique sets across maps']+=len(groups)
        counts['overlap evaluable maps']+=int(any(len([g for g in groups if k in g])>=2 for k in ids))
    print(counts)
projected(zm,zids);projected(zm,early)
print('empty refs projected, no citer projected, blank text projected')
print(sum(source_stats[k][0]==0 for ids in zids for k in ids),sum(indeg[idx[k]]==0 for ids in zids for k in ids),sum(docs[k][2]==0 for ids in zids for k in ids))
print('By survey arxiv year, n mapped, year strictly earlier')
for y in sorted(set(qyrs)):
    print(y,sum(len(ids) for ids,yr in zip(zids,qyrs) if yr==y),sum(len(ids) for ids,yr in zip(early,qyrs) if yr==y))
# Sample a recorded core edge and a non-edge with identical source and target venue/year.
# Keep only counts of shared longer title tokens. No ranking or clustering.
import random
rng=random.Random(20261212)
pool=rng.sample([k for k in docs if source_stats[k][1]],5000)
names=list(docs); observations=[]
for k in pool:
    indices=A.indices[A.indptr[idx[k]]:A.indptr[idx[k]+1]]
    cited=names[rng.choice(indices)]
    other=[u for u in byyear[docs[cited][:2]] if u!=k and idx[u] not in indices]
    if not other: continue
    control=rng.choice(other)
    observations.append([len(tokens[k]&tokens[j]) for j in (cited,control)])
vals=np.array(observations)
print('matched n, zeros by group, median and mean intersection by group',len(vals),np.sum(vals==0,axis=0),np.median(vals,axis=0),np.mean(vals,axis=0))
print('O targets lowest degree, core wedges',min(extra[k] for k in out),sum(int(d)*(int(d)-1)//2 for d in indeg))
print('python, scipy, numpy',__import__('sys').version.split()[0],__import__('scipy').__version__,np.__version__)

# Feasibility of contrasting two contexts for the very same core pair.
print("Zhu mapped below 50",int(sum(za[:,1]<50)))
print('core placements by venue',Counter(docs[k][0] for ids in zids for k in ids))
both=defaultdict(dict)
for q,(ids,m) in enumerate(zip(zids,zm)):
    for a,b in itertools.combinations(sorted(ids),2):
        both[a,b][q]=bool(m[a]&m[b])
contrasts={pair:v for pair,v in both.items() if len(set(v.values()))>1}
cq=Counter(tuple(sorted((i,j))) for v in contrasts.values() for i,j in itertools.combinations(v,2) if v[i]!=v[j])
print('contrasting contexts, unique surveys, most contrasts in one context pair, total contrast instances',len(cq),len(set().union(*cq)),max(cq.values()),sum(cq.values()))
q1,q2=cq.most_common(1)[0][0]
surveys=list(zc.values())
for q in (q1,q2): print(surveys[q]['arxiv_id'],surveys[q]['title'])
print('Zhu core n: 0-1, 2-9,10-49,50+',np.histogram(za[:,1],[0,2,10,50,10000])[0])
print('Zhang total retained paths: ',sum(ta[:,3]))
print('full core distinct title tokens by chosen diagnostic, token memberships',len(set().union(*tokens.values())),sum(map(len,tokens.values())))
print('max mapped set size, sum of within-survey pairs',max(za[:,1]),sum(math.comb(len(ids),2) for ids in zids))
print('before survey, maps with any',sum(bool(kept) for kept in early))

# Count nested versus intersecting groups in the public annotations, before any prediction.
def membership_shapes(maps,idsets):
    stats=Counter()
    distinct=set()
    for m,ids in zip(maps,idsets):
        d=defaultdict(set)
        for k in ids:
            for path in m[k]: d[path].add(k)
        groups={frozenset(v) for v in d.values() if len(v)>1}
        cross=set()
        for a,b in itertools.combinations(groups,2):
            if a-b and b-a: cross.update(a&b)
        stats['non-nested maps']+=int(bool(cross))
        stats['non-nested instances']+=len(cross)
        distinct.update(cross)
    print(dict(stats),'non-nested distinct',len(distinct))
membership_shapes(zm,zids)
membership_shapes(zm,early)
