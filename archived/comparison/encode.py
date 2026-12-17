"""Produce resumable independent SPECTER2 paper-vector blocks. No fitting."""

import hashlib, os, json, time, sys, shutil
from pathlib import Path
from importlib.metadata import version

import numpy as np
from literature_map.encoder import Specter
from literature_map.index import file_hash, rows

PAPER_SHA = "2ea09967d7d9d004e2cfabc8c1421580947d97c9e808783df6add62e8523be2a"
REF_SHA = "5beada716673b854b44a5a4ff149bcaf664638bbc888a00532a2d588da8a6852"
GOLD_SHA = "a7141b1dfaccd21b42a23bead4bcc3acc813ed1aba2611d28ba41b2e888fd810"
DATA = Path("data")


def save(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False),
        encoding="utf8",
    )
    tmp.replace(path)


def encode(root):
    import torch

    start = time.monotonic()
    source = DATA / "papers_final.jsonl"
    assert file_hash(source) == PAPER_SHA
    root.mkdir(parents=True, exist_ok=True)
    papers = [
        {"title": p["title"], "abstract": p["abstract"] or "", "paperId": k} for k, p in rows(source)
    ]
    papers.sort(key=lambda r: (len(r["title"]) + len(r["abstract"]), r["paperId"]))
    e = Specter(".models", "cuda")
    e.model.half()
    print("ready", torch.cuda.get_device_name(), len(papers), flush=True)
    spec = dict(
        papers=PAPER_SHA, encoder=e.signature, precision="float16", order="characters, ID", block=4096
    )
    mf = root / "blocks.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else dict(spec=spec, blocks={})
    assert manifest["spec"] == spec
    for i in range(0, len(papers), spec["block"]):
        name = f"vectors_{i:06d}.npz"
        dst = root / name
        if name in manifest["blocks"] and file_hash(dst) == manifest["blocks"][name]["sha"]:
            continue
        t = time.monotonic()
        docs = papers[i : i + spec["block"]]
        matrix = []
        flags = []
        for j in range(0, len(docs), 64):
            raw, truncated = e.papers(docs[j : j + 64])
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            assert np.isfinite(norms).all() and (norms > 0).all()
            matrix.append(raw / norms)
            flags.extend(truncated)
        tmp = Path(name)
        np.savez(tmp, ids=[p["paperId"] for p in docs], matrix=np.vstack(matrix), truncated=flags)
        shutil.copyfile(tmp, dst)
        manifest["blocks"][name] = dict(
            sha=file_hash(tmp),
            n=len(docs),
            seconds=time.monotonic() - t,
            truncated=sum(flags),
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        )
        save(mf, manifest)
        print(
            i + len(docs),
            "elapsed",
            round(time.monotonic() - start, 1),
            "block",
            round(time.monotonic() - t, 1),
            flush=True,
        )
    print("done")


if __name__ == "__main__":
    encode(Path(sys.argv[1]) / "embeddings")
