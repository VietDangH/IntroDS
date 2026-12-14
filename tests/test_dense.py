import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from f4.config import FEATURES
from f4.corpus import Corpus
from f4.dataset import PAIR_FIELDS
from f4.dense import (DENSE_COLUMNS, encode_corpus, enrich_dataset, pair_cosines,
                      read_papers, verify_enriched_csv)
from f4.io import Paper


def test_atomic_checkpoint_retries_transient_windows_lock(tmp_path, monkeypatch):
    import f4.dense as dense

    path = tmp_path / "progress.json"
    path.write_text('{"rows": 1}')
    replace = Path.replace
    calls, waits = [], []

    def locked_then_available(source, destination):
        calls.append(str(source))
        if len(calls) <= 2:
            assert json.loads(path.read_text()) == {"rows": 1}
            raise PermissionError("simulated Windows reader lock")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", locked_then_available)
    monkeypatch.setattr(dense.time, "sleep", waits.append)
    dense.atomic_json(path, {"rows": 2})
    assert json.loads(path.read_text()) == {"rows": 2}
    assert len(calls) == 3 and len(waits) == 2
    assert not path.with_suffix(".json.tmp").exists()


class FakeEncoder:
    def __init__(self, fail_after=None):
        self.calls = []
        self.fail_after = fail_after

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **kwargs):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("simulated encoder interruption")
        self.calls.append(list(texts))
        return np.array([[v + 1. for v in hashlib.sha256(t.encode()).digest()[:4]] for t in texts], dtype=np.float32)


def make_prepared(path):
    path.mkdir()
    abstract = " ".join(f"word{i}" for i in range(20))
    papers = [Paper("A", "Alpha paper", abstract, 2018),
              Paper("B", "Missing abstract", "", 2019),
              Paper("Q", "Query paper", abstract + " query", 2021, is_query=True),
              Paper("V", "Validation", abstract + " validation", 2023, is_query=True),
              Paper("T", "Test paper", abstract + " test", 2024, is_query=True)]
    with (path / "papers.jsonl").open("w", encoding="utf-8") as stream:
        for paper in papers:
            stream.write(json.dumps(paper.as_dict()) + "\n")
    np.savez_compressed(path / "edges.npz", source=np.array([2, 3, 4], dtype=np.int32),
                        target=np.array([0, 0, 0], dtype=np.int32), year=np.array([2021, 2023, 2024], dtype=np.int32))
    return Corpus.load(path)


def test_resumable_encoding_preserves_saved_rows_and_zero_abstract(tmp_path):
    prepared, output = tmp_path / "prepared", tmp_path / "vectors"
    corpus = make_prepared(prepared)
    assert read_papers(prepared)[3] == corpus.fingerprint
    first = FakeEncoder(fail_after=1)
    with pytest.raises(RuntimeError, match="simulated"):
        encode_corpus(prepared, output, device="cpu", chunk_size=2,
                      encoder_factory=lambda *_: first)
    state = json.loads((output / "encoding_progress.json").read_text())
    assert state["rows"]["full"] == 2
    saved = np.load(output / "full.npy").copy()[:2]
    resumed = FakeEncoder()
    manifest = encode_corpus(prepared, output, device="cpu", chunk_size=2,
                             encoder_factory=lambda *_: resumed)
    assert manifest["complete"]
    assert np.array_equal(np.load(output / "full.npy")[:2], saved)
    assert not any("Alpha paper" in text or "Missing abstract" in text
                   for batch in resumed.calls for text in batch)
    assert np.linalg.norm(np.load(output / "full.npy")[1]) == pytest.approx(1)
    for role in ("problem", "method"):
        matrix = np.load(output / f"{role}.npy")
        assert np.array_equal(matrix[1], np.zeros(4))
        assert np.allclose(np.linalg.norm(matrix[[0, 2, 3, 4]], axis=1), 1)
    # Completed embeddings must be reusable even after cleanup removes checkpoints.
    (output / "encoding_progress.json").unlink()
    before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    def no_encoder(*args):
        pytest.fail("Cleaned completed embeddings must not be encoded again")
    reused = encode_corpus(prepared, output, device="cpu", encoder_factory=no_encoder)
    assert reused == manifest
    assert before == {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="changed"):
        encode_corpus(prepared, output, device="cpu", max_length=256,
                      encoder_factory=lambda *_: FakeEncoder())


def make_source(path, corpus):
    path.mkdir()
    report = {"all_splits_complete": True, "completed_splits": ["train", "val", "test"],
              "corpus_fingerprint": corpus.fingerprint, "embedding_backend": "none", "splits": {},
              "missing_features": {name: 6 for name in (*DENSE_COLUMNS, "c13_seminal_probability")}}
    for split, query in (("train", "Q"), ("val", "V"), ("test", "T")):
        with (path / f"{split}_pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
            writer.writeheader()
            for i, candidate in enumerate(("A", "B")):
                row = {key: "0.125" for key in PAIR_FIELDS}
                row.update(query_id=query, candidate_id=candidate, split=split,
                           label_cite=str(1-i), label_rank=str(2*(1-i)), retrieved="1")
                row.update({name: "" for name in (*DENSE_COLUMNS, "c13_seminal_probability")})
                writer.writerow(row)
        report["splits"][split] = {"pairs": 2, "queries": 1}
        (path / f"{split}_groups.json").write_text(json.dumps({"query_ids": [query], "group_sizes": [2]}))
    (path / "report.json").write_text(json.dumps(report))
    (path / "feature_schema.json").write_text(json.dumps({"features": FEATURES,
        "missing_features": report["missing_features"], "dense": "none"}))
    for filename in ("queries.jsonl", "negative_sampling.jsonl", "stage1_candidates.csv"):
        (path / filename).write_text("preserved original audit\n")


def test_enrich_existing_pairs_only_changes_dense_columns_and_recovers_tail(tmp_path, monkeypatch):
    import f4.dense as dense

    prepared, vectors = tmp_path / "prepared", tmp_path / "vectors"
    corpus = make_prepared(prepared)
    encode_corpus(prepared, vectors, device="cpu", chunk_size=2, encoder_factory=lambda *_: FakeEncoder())
    source, output = tmp_path / "source", tmp_path / "dense"
    make_source(source, corpus)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    calculate = dense.pair_cosines
    calls = 0

    def interrupt(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated pair interruption")
        return calculate(*args)

    monkeypatch.setattr(dense, "pair_cosines", interrupt)
    with pytest.raises(RuntimeError, match="simulated pair"):
        enrich_dataset(source, vectors, output, chunk_size=1)
    partial = output / "train_pairs.csv.partial"
    with partial.open("ab") as stream:
        stream.write(b"uncommitted tail")
    monkeypatch.setattr(dense, "pair_cosines", calculate)
    enrich_dataset(source, vectors, output, chunk_size=1)
    assert before == {path.name: path.read_bytes() for path in source.iterdir()}
    ids = {pid: i for i, pid in enumerate(corpus.ids)}
    matrices = [np.load(vectors / f"{role}.npy") for role in ("full", "problem", "method")]
    for split, qid in (("train", "Q"), ("val", "V"), ("test", "T")):
        assert verify_enriched_csv(source / f"{split}_pairs.csv", output / f"{split}_pairs.csv") == 2
        with (output / f"{split}_pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = pair_cosines(matrices, np.array([ids[qid], ids[qid]]), np.array([ids["A"], ids["B"]]))
        assert np.allclose([[float(row[c]) for c in DENSE_COLUMNS] for row in rows], expected)
        assert float(rows[1][DENSE_COLUMNS[1]]) == float(rows[1][DENSE_COLUMNS[2]]) == 0
        assert all(row["c13_seminal_probability"] == "" for row in rows)
    schema = json.loads((output / "feature_schema.json").read_text())
    assert schema["missing_features"] == {"c13_seminal_probability": 6}
    report = json.loads((output / "report.json").read_text())
    assert report["embedding_backend"] == "none"  # Original retrieval remains SVD.
    assert report["dense_enrichment"]["mode"] == "feature_only"
    after = {p.name: p.read_bytes() for p in output.glob("*_pairs.csv")}
    enrich_dataset(source, vectors, output, chunk_size=1)
    assert after == {p.name: p.read_bytes() for p in output.glob("*_pairs.csv")}
    with pytest.raises(ValueError, match="separate"):
        enrich_dataset(source, vectors, source)


def test_enrichment_keeps_candidates_and_non_dense_columns(tmp_path, monkeypatch):
    from f4.config import Config
    from f4.dataset import draft_candidates
    from f4.index import build_index

    prep, index = tmp_path / "prep", tmp_path / "index"
    make_prepared(prep)
    (prep / "config.json").write_text(json.dumps(Config(svd_dim=2).to_dict()), encoding="utf8")
    build_index(prep, index)
    draft = tmp_path / "paper.json"
    draft.write_text(json.dumps(dict(paperId="new", year=2024, title="Query paper",
                                     abstract="We propose a query method.")), encoding="utf8")
    monkeypatch.setattr("f4.dense._default_encoder", lambda *args: FakeEncoder())
    def rows(enrich):
        out = tmp_path / ("enriched" if enrich else "plain")
        draft_candidates(prep, index, draft, out, enrich=enrich)
        with (out / "candidate_features.csv").open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    before, after = rows(False), rows(True)
    assert len(before) == len(after) > 0
    for a, b in zip(before, after):
        for col in DENSE_COLUMNS:
            assert a.pop(col) == "" and np.isfinite(float(b.pop(col)))
        assert a == b
