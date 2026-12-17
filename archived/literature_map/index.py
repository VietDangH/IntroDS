"""Read-only input tables, resumable vector encoding and immutable index views."""

from array import array
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
import unicodedata

import numpy as np
import regex

FORMAT = 1
WORD = regex.compile(r"[\p{L}\p{N}]+")
GRAPHEME = regex.compile(r"\X")


def normalize(s):
    return unicodedata.normalize("NFKC", s).casefold()


def tokens(s):
    return WORD.findall(normalize(s))


def offsets(s):
    """Yield normalized terms with half-open offsets into the original string."""
    if s.isascii():
        for m in WORD.finditer(s):
            yield m.group().lower(), m.start(), m.end()
        return
    norm = []
    positions = []
    for part in GRAPHEME.finditer(s):
        chunk = normalize(part.group())
        norm.append(chunk)
        positions.extend([part.span()] * len(chunk))
    for m in WORD.finditer("".join(norm)):
        yield m.group(), positions[m.start()][0], positions[m.end() - 1][1]


def phrases(title):
    for n in (2, 3):
        for j in range(len(title) - n + 1):
            yield " ".join(title[j : j + n])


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


def create_tables(db, papers, references, excluded):
    db.executescript("""
        CREATE TABLE papers (id TEXT PRIMARY KEY, data TEXT, refs TEXT, empty INTEGER,
                             length INTEGER, truncated INTEGER DEFAULT 0);
        CREATE TABLE terms (token TEXT PRIMARY KEY, df INTEGER, postings BLOB) WITHOUT ROWID;
        CREATE TABLE phrases (phrase TEXT PRIMARY KEY, df INTEGER) WITHOUT ROWID;
    """)
    source_ids = set()
    for key, item in rows(papers):
        if key in source_ids:
            raise ValueError(f"Duplicate paper {key}")
        source_ids.add(key)
        if key in excluded:
            continue
        title, abstract = item.get("title"), item.get("abstract")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(abstract, (str, type(None)))
        ):
            raise ValueError(f"Invalid text on {key}")
        rec = {
            k: item.get(k)
            for k in ("year", "conference", "abstract_from", "references_from", "list_source")
        }
        rec.update(paperId=key, title=title, abstract=abstract or "")
        db.execute(
            "INSERT INTO papers(id,data) VALUES(?,?)", (key, json.dumps(rec, ensure_ascii=False))
        )
    if not excluded <= source_ids:
        raise ValueError("Exclusion list contains unknown core IDs")
    core = source_ids - excluded
    if not core:
        raise ValueError("No permitted papers")
    seen = set()
    for key, row in rows(references):
        refs = row.get("references")
        if key not in source_ids or key in seen or not isinstance(refs, list):
            raise ValueError(f"Invalid reference source {key}")
        seen.add(key)
        if not all(isinstance(j, str) and j.strip() for j in refs):
            raise ValueError(f"Invalid reference on {key}")
        if key in refs or len(set(refs)) != len(refs):
            raise ValueError(f"Self-citation or duplicate ID in {key}")
        if key in core:
            db.execute(
                "UPDATE papers SET refs=?, empty=? WHERE id=?",
                (json.dumps([j for j in refs if j in core]), int(not refs), key),
            )
    if seen != source_ids:
        raise ValueError("Missing source rows in references table")
    postings = defaultdict(lambda: array("I"))
    phrase_counts = Counter()
    lengths = []
    for pos, (key, data) in enumerate(db.execute("SELECT id,data FROM papers ORDER BY id")):
        doc = json.loads(data)
        tt = tokens(doc["title"])
        terms = tt + tokens(doc["abstract"])
        for term, count in Counter(terms).items():
            postings[term].extend((pos, count))
        phrase_counts.update(set(phrases(tt)))
        lengths.append((len(terms), key))
    db.executemany("UPDATE papers SET length=? WHERE id=?", lengths)
    db.executemany(
        "INSERT INTO terms VALUES(?,?,?)",
        ((k, len(v) // 2, np.asarray(v, dtype="<u4").tobytes()) for k, v in postings.items()),
    )
    db.executemany("INSERT INTO phrases VALUES(?,?)", phrase_counts.items())
    db.commit()
    return len(core)


def _write(path, payload):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf8")
    tmp.replace(path)


def prepare(source, dest, encoder, *, batch_size=16, exclude=(), resume=False, progress=None):
    """Build in a fresh directory. Resume only completed batches of a matching build."""
    source, dest = Path(source), Path(dest)
    papers = source / "papers_final.jsonl"
    refs = source / "references_final.jsonl"
    excluded = set(exclude)
    spec = dict(
        format=FORMAT,
        encoder=encoder.signature,
        exclusions=sorted(excluded),
        preprocessing=dict(
            normalization="NFKC + casefold",
            unicode=unicodedata.unidata_version,
            word=WORD.pattern,
            regex=regex.__version__,
            title_ngrams=[2, 3],
        ),
        files={p.name: file_hash(p) for p in (papers, refs)},
    )
    marker, state = dest / "manifest.json", dest / "checkpoint.json"
    vectors = dest / "papers.npy"
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if resume:
        checkpoint = json.loads(state.read_text(encoding="utf8"))
        if marker.exists() or checkpoint["spec"] != spec:
            raise ValueError("Cannot resume a finished or mismatched index")
        start, n = checkpoint["next"], checkpoint["n"]
    else:
        dest.mkdir(parents=True, exist_ok=False)
        start = 0
    with closing(sqlite3.connect(dest / "index.sqlite")) as db:
        if not resume:
            n = create_tables(db, papers, refs, excluded)
            matrix = np.lib.format.open_memmap(
                vectors, mode="w+", dtype="float32", shape=(n, encoder.width)
            )
            _write(state, dict(spec=spec, next=0, n=n))
        else:
            matrix = np.load(vectors, mmap_mode="r+")
            if matrix.shape != (n, encoder.width):
                raise ValueError("Unexpected embedding dimensions")
        # Finish each SELECT before updating the same table or committing a checkpoint.
        last = ""
        if start:
            last = db.execute(
                "SELECT id FROM papers ORDER BY id LIMIT 1 OFFSET ?", (start - 1,)
            ).fetchone()[0]
        while batch := db.execute(
            "SELECT data FROM papers WHERE id > ? ORDER BY id LIMIT ?", (last, batch_size)
        ).fetchall():
            records = [json.loads(row[0]) for row in batch]
            last = records[-1]["paperId"]
            raw, flags = encoder.papers(records)
            raw = np.asarray(raw, dtype=np.float32)
            if raw.shape != (len(records), encoder.width) or len(flags) != len(records):
                raise ValueError("Unexpected encoder output")
            norm = np.linalg.norm(raw, axis=1, keepdims=True)
            usable = np.isfinite(norm) & (norm > 0)
            end = start + len(records)
            matrix[start:end] = np.divide(raw, norm, out=np.zeros_like(raw), where=usable)
            db.executemany(
                "UPDATE papers SET truncated=? WHERE id=?",
                ((int(t), r["paperId"]) for t, r in zip(flags, records)),
            )
            start = end
            if start == n or (start // batch_size) % 32 == 0:
                matrix.flush()
                db.commit()
                _write(state, dict(spec=spec, next=start, n=n))
                if progress:
                    progress(start, n)
        if start != n:
            raise ValueError("Incomplete index")
        truncated = db.execute("SELECT SUM(truncated) FROM papers").fetchone()[0]
        del matrix
    if any(file_hash(p) != spec["files"][p.name] for p in (papers, refs)):
        raise ValueError("Input changed during preparation")
    spec.update(
        count=n,
        truncated=truncated,
        width=encoder.width,
        digests={p.name: file_hash(p) for p in (vectors, dest / "index.sqlite")},
    )
    _write(marker, spec)
    return spec


class Index:
    def __init__(self, path, encoder, verify=True):
        path = Path(path)
        self.spec = json.loads((path / "manifest.json").read_text(encoding="utf8"))
        if self.spec["format"] != FORMAT or self.spec["encoder"] != encoder.signature:
            raise ValueError("Index format or encoder revision mismatch")
        if verify:
            for name in ("index.sqlite", "papers.npy"):
                if file_hash(path / name) != self.spec["digests"][name]:
                    raise ValueError(f"Index checksum mismatch for {name}")
        self.encoder = encoder
        self.matrix = np.load(path / "papers.npy", mmap_mode="r")
        self.db = sqlite3.connect((path / "index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        self.ids, lengths = zip(*self.db.execute("SELECT id,length FROM papers ORDER BY id"))
        self.n = len(self.ids)
        if self.matrix.shape != (self.n, encoder.width) or self.n != self.spec["count"]:
            raise ValueError("Misaligned index")
        self.lengths = np.asarray(lengths)
        self.valid = np.einsum("ij,ij->i", self.matrix, self.matrix) > 0
        self.avg = max(self.lengths.mean(), 1e-10)
        self.df = dict(self.db.execute("SELECT token,df FROM terms"))
        self.paper = lru_cache(maxsize=4096)(self._paper)
        self.phrase_df = lru_cache(maxsize=65536)(self._phrase_df)

    def _paper(self, i):
        data, refs, empty, truncated = self.db.execute(
            "SELECT data,refs,empty,truncated FROM papers WHERE id=?", (self.ids[i],)
        ).fetchone()
        return dict(
            json.loads(data),
            refs=json.loads(refs),
            empty_references=bool(empty),
            truncated=bool(truncated),
        )

    def _phrase_df(self, phrase):
        return self.db.execute("SELECT df FROM phrases WHERE phrase=?", (phrase,)).fetchone()[0]

    def postings(self, t):
        row = self.db.execute("SELECT postings FROM terms WHERE token=?", (t,)).fetchone()
        if not row:
            return np.empty(0, int), np.empty(0, float)
        entries = np.frombuffer(row[0], dtype="<u4").reshape((-1, 2))
        return entries[:, 0], entries[:, 1].astype(float)

    def close(self):
        self.db.close()
        self.paper.cache_clear()
        self.phrase_df.cache_clear()
        self.matrix = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
