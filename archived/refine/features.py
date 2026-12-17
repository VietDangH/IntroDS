"""Pinned query vectors and length-batched second encoder, separate from original caches."""
import sys,time,json,shutil
from pathlib import Path
import numpy as np
from comparison.encode import save,DATA,PAPER_SHA
from comparison.prepare import query
from literature_map.index import file_hash,rows
from literature_map.encoder import Specter

ZHANG='62ec5881554a44cd310a785963f347b1747c9003eafdc0658f4eaf142c0b5b64'
MODEL='sentence-transformers/all-MiniLM-L6-v2'
REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def external():
    path=DATA/'zhang.jsonl'
    assert file_hash(path)==ZHANG
    return [json.loads(l) for l in path.read_bytes().splitlines() if l.strip()]


def small():
    import requests,torch
    from transformers import AutoModel,AutoTokenizer
    folder=Path('mini')/REV
    folder.mkdir(parents=True,exist_ok=True)
    for f in ['config.json','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json','model.safetensors']:
        if not (folder/f).exists():
            res=requests.get(f'https://huggingface.co/{MODEL}/resolve/{REV}/{f}',timeout=120)
            res.raise_for_status()
            (folder/f).write_bytes(res.content)
    tok=AutoTokenizer.from_pretrained(folder)
    model=AutoModel.from_pretrained(folder).cuda().half().eval()
    @torch.inference_mode()
    def vector(texts):
        a=tok(texts,padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
        x=model(**a).last_hidden_state.float()
        return torch.nn.functional.normalize((x*a.attention_mask[:,:,None]).sum(1),dim=1).cpu().numpy()
    return vector


def run(prev,root):
    import torch
    t=time.monotonic()
    assert file_hash(DATA/'papers_final.jsonl')==PAPER_SHA
    split=json.loads((prev/'split.json').read_text())
    topics=sorted({query(r['survey_topic']) for r in external()})
    texts=sorted(set(topics)|{r['query'] for r in split.values()})
    vec=small()
    np.savez(root/'mini_queries.npz',matrix=vec(texts),texts=texts)
    papers=sorted((k,p['title']+' '+(p.get('abstract') or '')) for k,p in rows(DATA/'papers_final.jsonl'))
    order=sorted(range(len(papers)),key=lambda j:len(papers[j][1]))
    dest=root/'mini'
    dest.mkdir(exist_ok=True)
    meta=dest/'manifest.json'
    spec=dict(model=MODEL,rev=REV,source=PAPER_SHA,max_length=256)
    mf=json.loads(meta.read_text()) if meta.exists() else dict(spec=spec,files={})
    assert mf['spec']==spec
    for j in range(0,len(order),16384):
        indices=order[j:j+16384]
        name=f'{j}.npz'
        if name in mf['files'] and (dest/name).exists() and file_hash(dest/name)==mf['files'][name]['sha']:
            continue
        tic=time.perf_counter()
        vs=np.vstack([vec([papers[i][1] for i in indices[h:h+128]]) for h in range(0,len(indices),128)])
        assert np.allclose(np.linalg.norm(vs,axis=1),1,atol=1e-5)
        np.savez(name,matrix=vs,ids=[papers[i][0] for i in indices])
        shutil.copyfile(name,dest/name)
        mf['files'][name]=dict(sha=file_hash(Path(name)),seconds=time.perf_counter()-tic,n=len(indices))
        save(meta,mf)
        print(j+len(indices),time.monotonic()-t)
    del vec
    print('mini done')
    enc=Specter('.models','cuda')
    enc.model.half()
    np.savez(root/'external_queries.npz',matrix=np.stack([enc.query(t) for t in topics]),texts=topics)
    print('ready',len(topics))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
