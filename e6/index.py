"""Shared index reader and pinned MiniLM text encoder."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import unicodedata

import numpy as np
import regex

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REV = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


WORD = regex.compile(r"[\p{L}\p{N}]+")


def normalize(s):
    return unicodedata.normalize("NFKC", s).casefold()


def tokens(s):
    return WORD.findall(normalize(s))


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open("rb") as stream:
        for n, raw in enumerate(stream, 1):
            item = json.loads(raw)
            key = item.get("paperId")
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{path}:{n} missing paperId")
            yield key, item


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def batch_encoder(device='cpu'):
    os.environ.setdefault("USE_TF", "0")
    import torch
    from transformers import AutoModel, AutoTokenizer
    local = Path('mini')/REV
    src = local if local.is_dir() else MODEL
    tok = AutoTokenizer.from_pretrained(src, revision=REV)
    model = AutoModel.from_pretrained(src, revision=REV).to(device).eval()
    if device == 'cuda':
        model.half()

    @torch.inference_mode()
    def encode(texts):
        batch = tok(texts, padding=True, truncation=True, max_length=256, return_tensors='pt').to(device)
        h = model(**batch).last_hidden_state.float()
        return torch.nn.functional.normalize((h*batch.attention_mask[:,:,None]).sum(1), dim=1).cpu().numpy()
    return encode


def encoder(device="cpu"):
    batch = batch_encoder(device)
    return lambda topic: batch([topic])[0]


INDEX_CONFIG = {"model": MODEL, "revision": REV, "max_length": 256}
# Existing Drive indexes identify their original builder in the manifest.
LEGACY_CONFIG = dict(depth=75, facet='none', graph='log', retrieval='mini_rrf', scale='minmax', weight=2)
INDEX_FILES = ("search.sqlite", "vectors.npy", "incoming.npy")


class Recommender:
    def postings(self, t):
        row = self.db.execute("SELECT postings FROM terms WHERE token=?", (t,)).fetchone()
        if not row:
            return np.empty(0, int), np.empty(0, float)
        entries = np.frombuffer(row[0], dtype="<u4").reshape((-1, 2))
        return entries[:, 0], entries[:, 1].astype(float)


    def __init__(self, path):
        meta = read(path/'manifest.json')
        if (
            meta["config"] not in (INDEX_CONFIG, LEGACY_CONFIG)
            or set(meta["sha"]) != set(INDEX_FILES)
            or any(file_hash(path / name) != digest for name, digest in meta["sha"].items())
        ):
            raise ValueError('Serving index failed integrity check')
        self.db = sqlite3.connect((path/'search.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
        self.ids, lengths = zip(*self.db.execute('SELECT id,length FROM docs ORDER BY id'))
        self.lengths = np.asarray(lengths)
        self.avg = self.lengths.mean()
        self.x = np.load(path/'vectors.npy', mmap_mode='r')
        self.incoming = np.load(path/'incoming.npy')
        if self.x.shape != (len(self.ids), 384) or self.incoming.shape != (len(self.ids),):
            self.close()
            raise ValueError("Index dimensions do not match the document table")

    def close(self):
        self.db.close()
        self.x = None
