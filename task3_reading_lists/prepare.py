"""Build the E6 serving index from core paper and reference JSONL files."""
import argparse
from array import array
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from .index import INDEX_CONFIG, INDEX_FILES, batch_encoder, file_hash, rows, tokens


def load_papers(source):
    papers = {}
    for key, record in rows(source / "papers_final.jsonl"):
        title = record.get("title")
        abstract = record.get("abstract")
        if key in papers or not isinstance(title, str) or not title.strip():
            raise ValueError(f"Duplicate ID or invalid title for {key}")
        if abstract is not None and not isinstance(abstract, str):
            raise ValueError(f"Invalid abstract for {key}")
        papers[key] = (title, abstract or "", record.get("year"))
    if not papers:
        raise ValueError("Empty corpus")
    return dict(sorted(papers.items()))


def degrees(source, papers):
    positions = {key: i for i, key in enumerate(papers)}
    incoming = np.zeros(len(papers), dtype=np.int32)
    seen = set()
    for key, record in rows(source / "references_final.jsonl"):
        refs = record.get("references")
        if key not in positions or key in seen or not isinstance(refs, list):
            raise ValueError(f"Invalid reference row for {key}")
        seen.add(key)
        if not all(isinstance(r, str) and r.strip() for r in refs):
            raise ValueError(f"Invalid target for {key}")
        if key in refs or len(set(refs)) != len(refs):
            raise ValueError(f"Self-link or duplicate target for {key}")
        for target in refs:
            if target in positions:
                incoming[positions[target]] += 1
    if len(seen) != len(papers):
        raise ValueError("Missing reference rows")
    return incoming


def lexical_index(path, papers):
    postings = defaultdict(lambda: array("I"))
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE docs(id TEXT PRIMARY KEY,length INTEGER,title TEXT,year INTEGER)")
        db.execute("CREATE TABLE terms(token TEXT PRIMARY KEY,postings BLOB) WITHOUT ROWID")
        for i, (key, (title, abstract, year)) in enumerate(papers.items()):
            terms = tokens(title) + tokens(abstract)
            for term, count in Counter(terms).items():
                postings[term].extend((i, count))
            db.execute("INSERT INTO docs VALUES(?,?,?,?)", (key, len(terms), title, year))
        db.executemany("INSERT INTO terms VALUES(?,?)", (
            (term, np.asarray(data, dtype="<u4").tobytes()) for term, data in postings.items()
        ))
        db.commit()


def prepare(source, dest, device="cpu", batch_size=128):
    if dest.exists():
        raise FileExistsError(f"Choose a new index directory: {dest}")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    papers = load_papers(source)
    with TemporaryDirectory(dir=dest.parent) as staging:
        folder = Path(staging) / "service"
        folder.mkdir()
        np.save(folder / "incoming.npy", degrees(source, papers))
        lexical_index(folder / "search.sqlite", papers)
        texts = [title + " " + abstract for title, abstract, _ in papers.values()]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(papers), 384), dtype=np.float32)
        encode = batch_encoder(device)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            vectors[batch] = encode([texts[i] for i in batch])
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid paper embeddings")
        np.save(folder / "vectors.npy", vectors)
        hashes = {name: file_hash(folder / name) for name in INDEX_FILES}
        manifest = dict(config=INDEX_CONFIG, sha=hashes)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        folder.rename(dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    prepare(args.source, args.dest, args.device, args.batch_size)


if __name__ == "__main__":
    main()
