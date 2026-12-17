from contextlib import closing
from pathlib import Path
import json,sys,time
import numpy as np
from refine.final import Recommender,read,encoder
from focused.retrieve import retrieve

PRACTICAL = {'attention':'Attention Transformer',
             'positions':'positional embeddings for length extrapolation in transformers',
             'graph':'graph neural networks for molecular property prediction',
             'retrieval':'retrieval augmented generation for question answering'}


def build(previous, prior, dest):
    with np.load(prior/'mini_queries.npz') as block:
        vectors = dict(zip(block['texts'].tolist(),block['matrix']))
    topics = {**read(previous/'split.json'), **read(prior/'external_topics.json')}
    queries = {k:r['query'] for k,r in topics.items()}
    assert len(queries)==228
    queries.update(PRACTICAL)
    encode = encoder()
    start = time.perf_counter()
    with closing(Recommender(Path('service'))) as db:
        rows = []
        for key,text in queries.items():
            q = encode(text) if key in PRACTICAL else vectors[text]
            rows.append(retrieve(db,text,q,1500))
        pool,rrf,cos = map(np.stack,zip(*rows))
        np.savez_compressed(dest/'cache.npz',keys=list(queries),pool=pool,rrf=rrf,cos=cos)
        print(len(rows),time.perf_counter()-start)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
