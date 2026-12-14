"""Persisted train-fitted text index; explicit optional dense embeddings."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from .config import Config
from .corpus import Corpus
from .io import dump_json, empty_directory, role_parts, tokenize


class LexicalIndex:
    def __init__(self, train_texts, all_texts, max_features):
        self.vectorizer = CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                          max_features=max_features, dtype=np.float32)
        try:
            train_counts = self.vectorizer.fit_transform(train_texts)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            # An all-empty title/abstract field remains a zero signal at inference.
            self.vectorizer = CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                              vocabulary={"__empty_field__": 0}, dtype=np.float32)
            train_counts = self.vectorizer.transform(train_texts)
        self.counts = self.vectorizer.transform(all_texts).tocsr()
        self.tfidf_transformer = TfidfTransformer().fit(train_counts)
        self.tfidf = self.tfidf_transformer.transform(self.counts).tocsr()
        self.lengths = np.asarray(self.counts.sum(axis=1)).ravel()
        self.average = max(1.0, float(np.asarray(train_counts.sum(axis=1)).mean()))
        df = np.asarray((train_counts > 0).sum(axis=0)).ravel()
        self.idf = np.log((train_counts.shape[0] + 1) / np.maximum(df, 1))
        self.postings = self.counts.tocsc()

    def prepare_scoring(self):
        """Cache document-only BM25 arithmetic once for all subsequent queries."""
        if hasattr(self, "_bm25_saturation"):
            return
        normalization = 1.2 * (0.25 + 0.75 * self.lengths / self.average)
        saturation = np.empty_like(self.postings.data)
        for start in range(0, len(saturation), 1000000):
            stop = min(start + 1000000, len(saturation))
            tf = self.postings.data[start:stop]
            rows = self.postings.indices[start:stop]
            saturation[start:stop] = tf * 2.2 / (tf + normalization[rows])
        self._bm25_saturation = saturation

    def query(self, text):
        self.prepare_scoring()
        count = self.vectorizer.transform([text])
        vector = self.tfidf_transformer.transform(count)
        baseline = float(sum(freq * self.idf[col] for col, freq in zip(count.indices, count.data)))
        score = np.full(self.counts.shape[0], baseline, dtype=float)
        for col, query_tf in zip(count.indices, count.data):
            left, right = self.postings.indptr[col:col + 2]
            rows = self.postings.indices[left:right]
            score[rows] += query_tf * self.idf[col] * self._bm25_saturation[left:right]
        return vector, score, score - baseline

    def terms(self, row):
        if not row.nnz:
            return set()
        order = np.argsort(-row.data, kind="stable")[:15]
        # Vocabulary indices suffice: both sides use the same fitted vocabulary.
        return set(map(int, row.indices[order]))


@dataclass
class QueryVectors:
    tfidf: object
    lsa: np.ndarray
    full: np.ndarray
    problem: np.ndarray
    method: np.ndarray
    lexical: np.ndarray
    bm25_feature: np.ndarray
    tfidf_scores: np.ndarray
    vector_scores: np.ndarray
    terms: set


def unit(array):
    return normalize(np.asarray(array, dtype=np.float32), copy=False)


def topk(scores, eligible, k):
    """Deterministic ties by canonical row ID, including at the partition boundary."""
    eligible = np.asarray(eligible, dtype=int)
    valid = eligible[np.isfinite(scores[eligible]) & (scores[eligible] > 1e-12)]
    if k <= 0 or not len(valid):
        return []
    if len(valid) > k:
        threshold = np.partition(scores[valid], -k)[-k]
        valid = valid[scores[valid] >= threshold]
    ordering = np.lexsort((valid, -scores[valid]))
    return list(map(int, valid[ordering[:k]]))


class TextIndex:
    def __init__(self, corpus, config):
        train = [p for p in corpus.papers if p.year <= config.train_end]
        if len(train) < 2:
            raise ValueError("At least two training-period papers are required")
        self.fit_ids = [p.paper_id for p in train]
        self.ids = corpus.ids
        self.fingerprint = corpus.fingerprint
        self.config = config
        texts = [p.text for p in corpus.papers]
        self.full_lexical = LexicalIndex([p.text for p in train], texts, config.max_features)
        self.title_lexical = LexicalIndex([p.title for p in train], [p.title for p in corpus.papers], config.max_features)
        self.abstract_lexical = LexicalIndex([p.abstract for p in train], [p.abstract for p in corpus.papers], config.max_features)
        fit_indices = [corpus.positions[pid] for pid in self.fit_ids]
        matrix = self.full_lexical.tfidf[fit_indices]
        dim = min(config.svd_dim, matrix.shape[0] - 1, matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=dim, random_state=config.random_seed) if dim >= 1 else None
        if self.svd is not None:
            self.svd.fit(matrix)
        self.lsa = self.project(self.full_lexical.tfidf)
        self.dimension = self.lsa.shape[1]
        self.full, self.problem, self.method = None, None, None
        self.embedding_backend = "none"
        self.embedding_ids = {}
        self.embedding_manifest = {}

    def project(self, matrix):
        if self.svd is None:
            return unit(matrix.toarray())
        result = np.empty((matrix.shape[0], self.svd.components_.shape[0]), dtype=np.float32)
        for start in range(0, matrix.shape[0], 2048):
            result[start:start + 2048] = unit(self.svd.transform(matrix[start:start + 2048]))
        return result

    def attach_embeddings(self, path):
        path = Path(path)
        ids = np.load(path / "paper_ids.npy", allow_pickle=False).tolist()
        if ids != self.ids:
            raise ValueError("Embedding paper_ids must match prepared corpus order exactly")
        arrays = [np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                  for name in ("full", "problem", "method")]
        shape = arrays[0].shape
        if len(shape) != 2 or shape[0] != len(ids) or shape[1] < 1:
            raise ValueError("Invalid dense embedding shape")
        for matrix in arrays:
            if matrix.shape != shape:
                raise ValueError("Dense matrices must have identical shapes")
            for start in range(0, len(ids), 4096):
                block = matrix[start:start + 4096]
                if not np.isfinite(block).all():
                    raise ValueError("Dense embedding contains NaN/Inf")
                norms = np.linalg.norm(block, axis=1)
                if not np.all((norms < 1e-7) | np.isclose(norms, 1, atol=1e-3)):
                    raise ValueError("Dense embeddings must be L2-normalized (or zero for empty text)")
        self.full, self.problem, self.method = arrays
        self.embedding_ids = {pid: i for i, pid in enumerate(ids)}
        self.embedding_backend = "precomputed_dense"
        if (path / "manifest.json").exists():
            import json
            self.embedding_manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            declared = self.embedding_manifest.get("corpus_fingerprint")
            if declared and declared != self.fingerprint:
                raise ValueError("Embedding manifest does not match the prepared corpus")

    def query(self, paper, draft_embeddings=None):
        tfidf, _, lexical = self.full_lexical.query(paper.text)
        lsa = self.project(tfidf)[0]
        _, title_bm25, _ = self.title_lexical.query(paper.title)
        _, abstract_bm25, _ = self.abstract_lexical.query(paper.abstract)
        if self.full is not None:
            if draft_embeddings is not None:
                dense = np.asarray(draft_embeddings, dtype=np.float32)
                if dense.shape != (3, self.full.shape[1]) or not np.isfinite(dense).all():
                    raise ValueError("Draft embeddings must have shape (3,D): full/problem/method")
                full, problem, method = unit(dense)
            elif paper.paper_id in self.embedding_ids:
                i = self.embedding_ids[paper.paper_id]
                full, problem, method = self.full[i], self.problem[i], self.method[i]
            else:
                raise ValueError("A new draft needs --draft-embeddings with this dense index")
            semantic = self.full @ full
        else:
            full = problem = method = np.array([], dtype=np.float32)
            semantic = self.lsa @ lsa
        return QueryVectors(tfidf, lsa, full, problem, method, lexical,
                            0.6 * title_bm25 + 0.4 * abstract_bm25,
                            np.asarray(self.full_lexical.tfidf @ tfidf.toarray().ravel()).ravel(), semantic,
                            self.full_lexical.terms(tfidf[0]))

    def retrieve(self, vectors, eligible, config):
        depth = max(100, config.text_k * 3)
        lexical = topk(vectors.lexical, eligible, depth)
        dense = topk(vectors.vector_scores, eligible, depth)
        rrf = np.zeros(len(self.ids))
        for ranked in (lexical, dense):
            for rank, idx in enumerate(ranked, 1):
                rrf[idx] += 1 / (config.rrf_k + rank)
        return topk(rrf, eligible, config.text_k), lexical[:100], rrf


def build_index(prepared, output):
    import json
    prepared = Path(prepared)
    config = Config(**json.loads((prepared / "config.json").read_text(encoding="utf-8")))
    corpus = Corpus.load(prepared)
    output = empty_directory(output)
    index = TextIndex(corpus, config)
    joblib.dump(index, output / "text_index.joblib", compress=0)
    report = {"fit_papers": len(index.fit_ids), "corpus_papers": len(corpus.ids),
              "svd_dimensions": index.dimension, "vocabulary": len(index.full_lexical.vectorizer.vocabulary_),
              "train_end": config.train_end, "corpus_fingerprint": corpus.fingerprint,
              "dense_features": "c4/c5/c6 are missing until dense embeddings are supplied",
              "fit_ids": index.fit_ids}
    dump_json(output / "index_report.json", report)
    return {k: v for k, v in report.items() if k != "fit_ids"}


def embed_corpus(prepared, output, model_name, batch_size=16):
    """Optional command: downloads weights only when explicitly invoked."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ValueError("Install sentence-transformers first to run the embed command") from exc
    corpus = Corpus.load(prepared)
    output = empty_directory(output)
    model = SentenceTransformer(model_name)
    dimension = model.get_sentence_embedding_dimension()
    np.save(output / "paper_ids.npy", np.array(corpus.ids))
    for name, getter in (("full", lambda p: p.text),
                         ("problem", lambda p: role_parts(p.abstract)[0]),
                         ("method", lambda p: role_parts(p.abstract)[1])):
        matrix = np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype=np.float32,
                                           shape=(len(corpus.ids), dimension))
        for start in range(0, len(corpus.ids), batch_size):
            texts = [getter(p) for p in corpus.papers[start:start + batch_size]]
            vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True)
            vectors = unit(vectors)
            for i, text in enumerate(texts):
                if not text.strip():
                    vectors[i] = 0
            matrix[start:start + len(texts)] = vectors
        matrix.flush()
        del matrix
    report = {"model": model_name, "dimension": dimension, "papers": len(corpus.ids),
              "corpus_fingerprint": corpus.fingerprint, "role_split": "ceil(40% words) / remaining 60%"}
    dump_json(output / "manifest.json", report)
    return report
