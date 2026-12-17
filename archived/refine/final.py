"""Standalone inference. No legacy engine, SPECTER2, labels, or graph at serving time."""
import argparse
import json
import sqlite3
from contextlib import closing
from math import log1p
from pathlib import Path

import numpy as np
from literature_map.index import Index, file_hash, tokens

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REV = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
LEX_SHA = 'c6850a32a5e1f6a31e46dae33a1b9d5fdec57796a46b2d14451c05a846e48014'
PRE_ASSEMBLY_SHA = 'a697423bfb92280c6836aaaf65384c553c1709f6f56ebc63556d51c01415f6f3'
SOURCE = '2ea09967d7d9d004e2cfabc8c1421580947d97c9e808783df6add62e8523be2a'
CONFIG = dict(depth=75, facet='none', graph='log', retrieval='mini_rrf', scale='minmax', weight=2)


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def prepare(cache, dest, lexical=Path('index/index.sqlite')):
    """Build a compact serving index from verified lexical and MiniLM artifacts."""
    if file_hash(lexical) not in (LEX_SHA, PRE_ASSEMBLY_SHA):
        raise ValueError('Expected the original lexical database')
    mf = read(cache/'mini/manifest.json')
    if mf['spec'] != dict(model=MODEL, rev=REV, source=SOURCE, max_length=256):
        raise ValueError('Wrong paper vectors')
    dest.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(dest/'search.sqlite')) as out:
        out.execute('ATTACH DATABASE ? AS src', (str(lexical.resolve()),))
        out.execute('CREATE TABLE terms(token TEXT PRIMARY KEY, postings BLOB) WITHOUT ROWID')
        out.execute('INSERT INTO terms SELECT token,postings FROM src.terms')
        out.execute('CREATE TABLE docs(id TEXT PRIMARY KEY,length INTEGER,title TEXT,year INTEGER)')
        out.execute("""INSERT INTO docs SELECT id,length,json_extract(data,'$.title'),
                    json_extract(data,'$.year') FROM src.papers ORDER BY id""")
        ids = {k:i for i,(k,) in enumerate(out.execute('SELECT id FROM docs ORDER BY id'))}
        degree = np.zeros(len(ids), dtype=np.int32)
        for (refs,) in out.execute('SELECT refs FROM src.papers'):
            for k in json.loads(refs):
                degree[ids[k]] += 1
        out.commit()
    x = np.zeros((len(ids),384), np.float32)
    for name,info in mf['files'].items():
        path = cache/'mini'/name
        if file_hash(path) != info['sha']:
            raise ValueError('Damaged vector block')
        with np.load(path) as block:
            x[[ids[k] for k in block['ids'].tolist()]] = block['matrix']
    if (sum(a['n'] for a in mf['files'].values()) != len(ids)
            or not np.allclose(np.linalg.norm(x, axis=1), 1)):
        raise ValueError('Invalid vector alignment or norm')
    np.save(dest/'vectors.npy', x)
    np.save(dest/'incoming.npy', degree)
    checks = {f:file_hash(dest/f) for f in ('search.sqlite','vectors.npy','incoming.npy')}
    (dest/'manifest.json').write_text(json.dumps(dict(config=CONFIG,sha=checks)))


def encoder(device='cpu'):
    import torch
    from transformers import AutoModel, AutoTokenizer
    local = Path('mini')/REV
    src = local if local.is_dir() else MODEL
    tok = AutoTokenizer.from_pretrained(src, revision=REV)
    model = AutoModel.from_pretrained(src, revision=REV).to(device).eval()
    if device == 'cuda':
        model.half()

    @torch.inference_mode()
    def encode(topic):
        batch = tok([topic], truncation=True, max_length=256, return_tensors='pt').to(device)
        h = model(**batch).last_hidden_state.float()
        return torch.nn.functional.normalize((h*batch.attention_mask[:,:,None]).sum(1), dim=1)[0].cpu().numpy()
    return encode


def unit_range(values):
    x = np.asarray(values, float)
    low, high = x.min(), x.max()
    if high == low:
        return np.full(len(x), float(high > 0))
    return (x-low)/(high-low)


def reciprocal(values, positive=False):
    idx = np.flatnonzero(values > 0) if positive else np.arange(len(values))
    order = idx[np.argsort(-values[idx], kind='stable')]
    result = np.zeros(len(values))
    result[order] = 1/(61+np.arange(len(order)))
    return result


class Recommender:
    postings = Index.postings

    def __init__(self, path):
        meta = read(path/'manifest.json')
        if meta['config'] != CONFIG or any(file_hash(path/f) != v for f,v in meta['sha'].items()):
            raise ValueError('Serving index failed integrity check')
        self.db = sqlite3.connect((path/'search.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
        self.ids, lengths = zip(*self.db.execute('SELECT id,length FROM docs ORDER BY id'))
        self.lengths = np.asarray(lengths)
        self.avg = self.lengths.mean()
        self.x = np.load(path/'vectors.npy', mmap_mode='r')
        self.incoming = np.load(path/'incoming.npy')

    def close(self):
        self.db.close()
        self.x = None

    def rank(self, topic, q, k=15):
        terms = sorted(set(tokens(topic)))
        if not terms or type(k) is not int or not 1 <= k <= CONFIG['depth']:
            raise ValueError('Use a topic with words or numbers and 1 to 75 results')
        if q.shape != (384,) or not np.isclose(np.linalg.norm(q), 1, atol=1e-5):
            raise ValueError('Expected a normalized MiniLM query')
        n = len(self.ids)
        bm = np.zeros(n)
        for t in terms:
            pos, tf = self.postings(t)
            idf = log1p((n-len(pos)+.5)/(len(pos)+.5))
            bm[pos] += idf*2.2*tf/(tf+1.2*(.25+.75*self.lengths[pos]/self.avg))
        fused = reciprocal(bm, True) + reciprocal(self.x @ q)
        pool = np.argsort(-fused, kind='stable')[:CONFIG['depth']]
        rel = unit_range(fused[pool])
        bonus = unit_range(np.log1p(self.incoming[pool]))
        score = rel + CONFIG['weight']*bonus
        output = []
        for j in np.lexsort((pool,-score))[:k]:
            i = pool[j]
            key = self.ids[i]
            title,year = self.db.execute('SELECT title,year FROM docs WHERE id=?',(key,)).fetchone()
            output.append(dict(paperId=key,title=title,year=year,score=float(score[j]),
                               relevance=float(rel[j]),importance=float(bonus[j]),
                               incoming=int(self.incoming[i]),candidate_rank=int(j+1)))
        return output


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('index', type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', type=Path, help='refinement cache root')
    mode.add_argument('--topic')
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--lexical', type=Path, default=Path('index/index.sqlite'))
    p.add_argument('-k', type=int, default=15)
    args = p.parse_args()
    if args.prepare:
        prepare(args.prepare, args.index, args.lexical)
    else:
        with closing(Recommender(args.index)) as db:
            print(json.dumps(db.rank(args.topic,encoder(args.device)(args.topic),args.k),
                             indent=2, ensure_ascii=False))
