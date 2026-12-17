"""Reproducible lexical/dense retrieval with disk-backed, resumable embeddings.

The production backend is FAISS IndexFlatIP over unit vectors. ``numpy`` is an
explicit small/offline-test backend, never an automatic production fallback.
BM25 uses a sparse CSC inverted index; neither backend forms corpus pairwise
similarities. Injected encoders require an explicit model_id and are recorded as
synthetic, so offline verification cannot be mistaken for semantic evaluation.
"""
from __future__ import annotations

import hashlib
import html
import inspect
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from .configuration import RetrievalConfig, ConfigurationError
from .configuration.legacy import UNSET, component_config
from .configuration.serialization import canonical_json


_VERSION = 1
_TAG = re.compile(r"</?(?:p|br|div|span|b|i|em|strong|a|sub|sup|math|mrow|mi|mo|mn|"
                  r"mtext|msup|msub|abstract|jats:[\w-]+)(?:\s+[^<>]*?)?/?>", re.I)
_MISSING_TEXT = {"", "nan", "none", "null", "n/a", "na"}
_RESULT_COLUMNS = ["embedding_index", "bm25_score", "dense_score", "hybrid_score",
                   "bm25_rank", "dense_rank", "hybrid_rank", "relevance"]


def clean_text(value) -> str:
    """Remove ordinary markup/whitespace while retaining math, code and case."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return ""
    text = str(value)
    if text.strip().lower() in _MISSING_TEXT:
        return ""
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]", " ", text)
    return " ".join(text.split())


def embedding_text(title="", abstract="", separator=". ") -> str:
    """Title-only records are valid; short scientific abstracts are retained."""
    return separator.join(part for part in (clean_text(title), clean_text(abstract)) if part)


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2),
                         encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _unit_vectors(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Encoder must return a finite 2-D embedding array.")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return np.ascontiguousarray(np.divide(array, norms, out=np.zeros_like(array), where=norms > 0))


class RetrievalIndex:
    """Build retrieval indexes from a normalized, unique-ID paper dataframe.

    ``text_eligible=False`` is respected. Outside papers are permitted only when
    their real title/abstract is present and ``include_outside=True``. Metadata
    remains on ``papers``; ``eligible_papers`` and ``paper_ids`` are aligned with
    embedding rows, sorted by paper ID to make ties reproducible.

    Cache keys include cleaned text, IDs, model/revision, preprocessing, retrieval
    parameters and encoder identity. Pin ``revision`` for long-lived model
    caches. A single process should write a given cache directory at a time.
    """

    def __init__(self, papers: pd.DataFrame, cache_dir,
                 model_name=UNSET, batch_size=UNSET, seed=42, *,
                 config=None, encoder=None, **legacy):
        for key, value in (("model_name", model_name), ("batch_size", batch_size)):
            if value is not UNSET: legacy[key] = value
        self.settings = component_config(RetrievalConfig, config, legacy, name="retrieval")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ConfigurationError("seed must be an integer in [0, 2**32)")
        self.seed = seed
        self._seed_snapshot = seed
        self._settings_snapshot = canonical_json(self.settings)
        if encoder is not None and not self.settings.model_id:
            raise ValueError("Injected encoders require an explicit, versioned model_id.")
        self.papers = papers.copy()
        self.cache_dir = Path(cache_dir)
        self.encoder = encoder
        self._injected = encoder is not None
        self.embeddings = None
        self.paper_ids = np.array([], dtype=str)
        self.eligible_papers = pd.DataFrame()
        self.texts = []
        self.bm25 = None
        self.vectorizer = None
        self.dense_index = None
        self._prepared = False
        self._indexes_built = False
        self._bm25_built = False

    @property
    def batch_size(self): return self.settings.batch_size

    @property
    def chunk_size(self): return self.settings.chunk_size

    @property
    def embedding_dim(self): return self.settings.embedding_dim

    @property
    def show_progress(self): return self.settings.show_progress

    @property
    def config(self):
        """Derived legacy cache/manifest representation, never mutable settings."""
        c = self.settings
        return {
            "cache_version": _VERSION, "model_name": c.model_name,
            "model_id": c.model_id or c.model_name, "model_revision": c.revision,
            "synthetic_encoder": self._injected, "seed": self.seed,
            "batch_size": c.batch_size, "chunk_size": c.chunk_size,
            "embedding_dim": c.embedding_dim, "device": c.device or "auto",
            "dense_backend": c.dense_backend, "dense_index": "IndexFlatIP" if c.dense_backend == "faiss" else "numpy-exact",
            "embedding_normalization": "l2", "query_document_encoding": "dedicated methods when available",
            "rrf_k": float(c.rrf_k), "retrieval_pool_multiplier": c.retrieval_pool_multiplier,
            "bm25_k1": float(c.bm25_k1), "bm25_b": float(c.bm25_b),
            "bm25_token_pattern": c.token_pattern, "bm25_max_features": c.max_features,
            "include_outside": c.include_outside, "text_separator": c.text_separator,
            "preprocessing": "conservative-html-nfc-whitespace-v1",
            "query_relevance": "max(0, cosine), all eligible papers; uncomputed IDs remain absent",
        }

    def assert_configuration(self):
        if canonical_json(self.settings) != self._settings_snapshot or self.seed != self._seed_snapshot:
            raise ConfigurationError("Retrieval configuration changed; construct a new RetrievalIndex to avoid stale caches")

    def prepare_texts(self) -> list[str]:
        self.assert_configuration()
        if "paper_id" not in self.papers:
            raise ValueError("Expected normalized paper_id column; normalize the source schema first.")
        frame = self.papers.copy()
        if frame["paper_id"].isna().any():
            raise ValueError("paper_id must not be missing.")
        frame["paper_id"] = frame["paper_id"].astype(str).str.strip()
        if frame["paper_id"].eq("").any() or frame["paper_id"].duplicated().any():
            raise ValueError("paper_id must be nonempty and unique after normalization.")
        for field in ("title", "abstract"):
            if field not in frame:
                frame[field] = ""
        if "is_outside" not in frame:
            frame["is_outside"] = False
        frame["is_outside"] = frame["is_outside"].fillna(False).astype(bool)
        texts = [embedding_text(t, a, self.settings.text_separator)
                 for t, a in zip(frame["title"], frame["abstract"])]
        allowed = frame.get("text_eligible", pd.Series(True, index=frame.index)).fillna(False).astype(bool)
        frame["text_eligible"] = allowed.to_numpy(dtype=bool) & np.array([bool(t) for t in texts], dtype=bool)
        if not self.settings.include_outside:
            frame["text_eligible"] &= ~frame["is_outside"]
        self.papers = frame
        eligible = frame.loc[frame["text_eligible"]].copy()
        text_by_id = dict(zip(frame["paper_id"], texts))
        eligible = eligible.sort_values("paper_id", kind="stable").reset_index(drop=True)
        self.eligible_papers = eligible
        self.paper_ids = eligible["paper_id"].to_numpy(dtype=str)
        self.texts = [text_by_id[pid] for pid in self.paper_ids]
        digest = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode())
        for pid, text in zip(self.paper_ids, self.texts):
            digest.update(json.dumps([pid, text], ensure_ascii=False).encode("utf-8"))
            digest.update(b"\n")
        self.cache_key = digest.hexdigest()
        self.cache_path = self.cache_dir / ("retrieval_" + self.cache_key[:24])
        self.cache_path.mkdir(parents=True, exist_ok=True)
        ids_path = self.cache_path / "paper_ids.json"
        previous_ids = _read_json(ids_path)
        if previous_ids is not None and previous_ids != self.paper_ids.tolist():
            raise RuntimeError("Cache paper ID alignment does not match the corpus.")
        if previous_ids is None:
            _write_json(ids_path, self.paper_ids.tolist())
        _write_json(self.cache_path / "config.json", {"cache_key": self.cache_key, **self.config})
        self._prepared = True
        return self.texts

    def _get_encoder(self):
        if self.encoder is None:
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError("Install sentence-transformers (and torch) for semantic embeddings.") from exc
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            device = self.settings.device or "auto"
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            kwargs = {"device": device}
            if self.settings.revision is not None:
                kwargs["revision"] = self.settings.revision
            self.encoder = SentenceTransformer(self.settings.model_name, **kwargs)
        return self.encoder

    def _encode(self, texts: list[str], query=False) -> np.ndarray:
        self.assert_configuration()
        encoder = self._get_encoder()
        function = getattr(encoder, "encode_query" if query else "encode_document", None)
        if not callable(function):
            function = getattr(encoder, "encode", None)
        if not callable(function) and callable(encoder):
            function = encoder
        if not callable(function):
            raise TypeError("Encoder needs encode(), encode_document()/encode_query(), or __call__().")
        kwargs = {"batch_size": self.batch_size, "convert_to_numpy": True,
                  "normalize_embeddings": True, "show_progress_bar": False}
        signature = inspect.signature(function)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in signature.parameters}
        values = _unit_vectors(function(texts, **kwargs))
        if values.shape[0] != len(texts) or values.shape[1] == 0:
            raise ValueError("Encoder output shape does not match input texts.")
        return values

    def build_embeddings(self):
        """Flush each completed chunk before updating the resume manifest."""
        self.assert_configuration()
        if not self._prepared:
            self.prepare_texts()
        n = len(self.paper_ids)
        if not n:
            self.embeddings = np.empty((0, self.embedding_dim or 0), dtype=np.float32)
            return self.embeddings
        manifest_path = self.cache_path / "embeddings_manifest.json"
        data_path = self.cache_path / "embeddings.npy"
        state = _read_json(manifest_path)
        completed = 0
        if state is not None:
            if state.get("cache_key") != self.cache_key or state.get("n_rows") != n:
                raise RuntimeError("Embedding cache manifest does not match corpus/configuration.")
            if not data_path.exists():
                raise RuntimeError("Embedding cache data is missing; remove the incomplete cache directory to rebuild.")
            self.embeddings = np.load(data_path, mmap_mode="r+", allow_pickle=False)
            if self.embeddings.shape != (n, state["dimension"]) or self.embeddings.dtype != np.float32:
                raise RuntimeError("Embedding cache shape/dtype mismatch.")
            completed = int(state["completed_rows"])
            if not 0 <= completed <= n:
                raise RuntimeError("Invalid embedding cache completion offset.")
        if state is None:
            first = self._encode(self.texts[:min(self.chunk_size, n)])
            dimension = first.shape[1]
            if self.embedding_dim is not None and dimension != self.embedding_dim:
                raise ValueError("Configured embedding_dim does not match encoder output.")
            self.embeddings = np.lib.format.open_memmap(data_path, mode="w+", dtype=np.float32,
                                                       shape=(n, dimension))
            self.embeddings[:len(first)] = first
            self.embeddings.flush()
            completed = len(first)
            state = {"cache_key": self.cache_key, "n_rows": n, "dimension": dimension,
                     "dtype": "float32", "normalized": True, "completed_rows": completed,
                     "synthetic_encoder": self._injected}
            _write_json(manifest_path, state)
        offsets = range(completed, n, self.chunk_size)
        if self.show_progress and completed < n:
            from tqdm.auto import tqdm
            offsets = tqdm(offsets, desc="Embedding paper chunks")
        for start in offsets:
            stop = min(start + self.chunk_size, n)
            values = self._encode(self.texts[start:stop])
            if values.shape[1] != self.embeddings.shape[1]:
                raise ValueError("Encoder embedding dimension changed during generation.")
            self.embeddings[start:stop] = values
            self.embeddings.flush()
            state["completed_rows"] = stop
            _write_json(manifest_path, state)
        # Query-time reads should not accidentally modify the durable cache.
        self.embeddings = np.load(data_path, mmap_mode="r", allow_pickle=False)
        return self.embeddings

    def _build_bm25(self):
        matrix_path = self.cache_path / "bm25_weights.npz"
        vocab_path = self.cache_path / "bm25_vocabulary.json"
        manifest_path = self.cache_path / "bm25_manifest.json"
        n = len(self.paper_ids)
        state = _read_json(manifest_path)
        # The manifest is written last, but users can lose individual files when
        # copying a Drive cache. Rebuild this inexpensive derived index if an
        # artifact is missing instead of failing on None/absent .npz data.
        if (state is not None and state.get("cache_key") == self.cache_key
                and matrix_path.is_file() and vocab_path.is_file()):
            vocabulary = _read_json(vocab_path)
            self.bm25 = sparse.load_npz(matrix_path).tocsc()
            if self.bm25.shape != (n, len(vocabulary)):
                raise RuntimeError("BM25 cache shape mismatch.")
            self.vectorizer = CountVectorizer(vocabulary=vocabulary,
                token_pattern=self.settings.token_pattern, dtype=np.int32) if vocabulary else None
            return
        vectorizer = CountVectorizer(token_pattern=self.settings.token_pattern,
                                     max_features=self.settings.max_features, dtype=np.int32)
        try:
            counts = vectorizer.fit_transform(self.texts) if n else sparse.csr_matrix((0, 0))
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            counts = sparse.csr_matrix((n, 0))
        if counts.shape[1] == 0:
            self.vectorizer, self.bm25, vocabulary = None, sparse.csc_matrix((n, 0), dtype=np.float32), {}
        else:
            lengths = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
            average = max(float(lengths.mean()), 1e-12)
            weights = counts.tocsc().astype(np.float32)
            document_frequency = np.diff(weights.indptr)
            idf = np.log1p((n - document_frequency + 0.5) / (document_frequency + 0.5))
            k1, b = self.settings.bm25_k1, self.settings.bm25_b
            norm = k1 * (1 - b + b * lengths / average)
            for col in range(weights.shape[1]):
                start, stop = weights.indptr[col:col + 2]
                tf = weights.data[start:stop]
                weights.data[start:stop] = idf[col] * tf * (k1 + 1) / (tf + norm[weights.indices[start:stop]])
            self.vectorizer, self.bm25 = vectorizer, weights
            vocabulary = {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}
        temporary = matrix_path.with_name("bm25_weights.tmp.npz")
        sparse.save_npz(temporary, self.bm25)
        os.replace(temporary, matrix_path)
        _write_json(vocab_path, vocabulary)
        _write_json(manifest_path, {"cache_key": self.cache_key, "shape": list(self.bm25.shape),
                                    "nonzero_count": int(self.bm25.nnz)})

    def build_indexes(self, *, build_lexical=True):
        self.assert_configuration()
        if self.embeddings is None:
            self.build_embeddings()
        if build_lexical:
            self._build_bm25()
            self._bm25_built = True
        if self.settings.dense_backend == "faiss" and len(self.paper_ids):
            try:
                import faiss
            except ImportError as exc:
                raise ImportError("FAISS is required for production retrieval. Install faiss-cpu; "
                                  "dense_backend='numpy' is only an explicit small/offline alternative.") from exc
            path = self.cache_path / "dense.faiss"
            manifest_path = self.cache_path / "dense_manifest.json"
            state = _read_json(manifest_path)
            if path.exists() and state is not None and state.get("cache_key") == self.cache_key:
                self.dense_index = faiss.read_index(str(path))
                if self.dense_index.ntotal != len(self.paper_ids) or self.dense_index.d != self.embeddings.shape[1]:
                    raise RuntimeError("FAISS cache does not match embedding rows/dimension.")
            else:
                self.dense_index = faiss.IndexFlatIP(self.embeddings.shape[1])
                for start in range(0, len(self.paper_ids), self.chunk_size):
                    self.dense_index.add(np.asarray(self.embeddings[start:start + self.chunk_size]))
                temporary = path.with_suffix(".tmp.faiss")
                faiss.write_index(self.dense_index, str(temporary))
                os.replace(temporary, path)
                _write_json(manifest_path, {"cache_key": self.cache_key, "index": "IndexFlatIP",
                                            "n_rows": len(self.paper_ids), "dimension": self.embeddings.shape[1]})
        self._indexes_built = True
        return self

    def build_lexical_index(self):
        """Build BM25 alone, without an encoder, embeddings or FAISS import."""
        self.assert_configuration()
        if not self._prepared:
            self.prepare_texts()
        self._build_bm25()
        self._bm25_built = True
        return self

    def build(self):
        self.prepare_texts()
        self.build_embeddings()
        self.build_indexes()
        return self

    def encode_query(self, query: str) -> np.ndarray:
        if self.embeddings is None:
            self.build_embeddings()
        query = clean_text(query)
        if not query or not len(self.paper_ids):
            return np.zeros(self.embeddings.shape[1], dtype=np.float32)
        vector = self._encode([query], query=True)[0]
        if vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query/document embedding dimensions differ.")
        return vector

    def _cosines(self, vector):
        scores = np.empty(len(self.paper_ids), dtype=np.float32)
        for start in range(0, len(scores), self.chunk_size):
            scores[start:start + self.chunk_size] = self.embeddings[start:start + self.chunk_size] @ vector
        return np.clip(scores, -1, 1)

    def query_relevance(self, query: str) -> np.ndarray:
        """Nonnegative cosine for EVERY eligible paper, in paper_ids order.

        This dense relevance definition is distinct from candidate-pool RRF.
        Papers missing textual metadata have no entry here, not an implicit zero.
        """
        return np.maximum(self._cosines(self.encode_query(query)), 0)

    def _bm25_scores(self, query):
        scores = np.zeros(len(self.paper_ids), dtype=np.float32)
        if self.vectorizer is None:
            return scores
        terms = self.vectorizer.transform([query])
        for term, frequency in zip(terms.indices, terms.data):
            start, stop = self.bm25.indptr[term:term + 2]
            scores[self.bm25.indices[start:stop]] += self.bm25.data[start:stop] * frequency
        return scores

    def _top_indices(self, scores, count, positive_only=False):
        valid = np.flatnonzero(np.isfinite(scores) & (scores > 0 if positive_only else True))
        count = min(count, len(valid))
        if count <= 0:
            return np.array([], dtype=np.int64)
        if count < len(valid):
            threshold = np.partition(scores[valid], len(valid) - count)[len(valid) - count]
            valid = valid[scores[valid] >= threshold]
        ordering = np.lexsort((self.paper_ids[valid], -scores[valid]))
        return valid[ordering[:count]]

    def _dense_top(self, vector, count):
        if not np.any(vector) or not len(self.paper_ids):
            return np.array([], dtype=np.int64)
        count = min(count, len(self.paper_ids))
        if self.settings.dense_backend == "numpy":
            return self._top_indices(self._cosines(vector), count)
        distances, indices = self.dense_index.search(vector[None, :], count)
        if count < len(self.paper_ids):
            # Include the whole boundary tie before deterministic ID tie-breaking.
            threshold = np.nextafter(np.float32(distances[0, -1]), np.float32(-np.inf))
            _, values, rows = self.dense_index.range_search(vector[None, :], float(threshold))
        else:
            values, rows = distances[0], indices[0]
        ordering = np.lexsort((self.paper_ids[rows], -values))
        return rows[ordering[:count]].astype(np.int64)

    def _empty_result(self):
        frame = self.eligible_papers.iloc[:0].copy() if self._prepared else self.papers.iloc[:0].copy()
        for col in _RESULT_COLUMNS:
            frame[col] = pd.Series(dtype="int64" if col == "embedding_index" else "float64")
        return frame

    def retrieve_candidates(self, query: str, top_n: int = 300, method: str = "hybrid") -> pd.DataFrame:
        self.assert_configuration()
        if method not in {"bm25", "dense", "hybrid"}:
            raise ValueError("method must be bm25, dense or hybrid.")
        if top_n < 0:
            raise ValueError("top_n must be nonnegative.")
        query = clean_text(query)
        if not query or top_n == 0:
            return self._empty_result()
        if method == "bm25":
            if not self._bm25_built:
                self.build_lexical_index()
        elif not self._indexes_built:
            self.build_indexes()
        if not len(self.paper_ids):
            return self._empty_result()
        depth = min(len(self.paper_ids), top_n * self.settings.retrieval_pool_multiplier)
        bm25_scores = self._bm25_scores(query) if method in {"bm25", "hybrid"} else None
        bm25_top = self._top_indices(bm25_scores, depth, positive_only=True) if bm25_scores is not None else []
        vector = self.encode_query(query) if method in {"dense", "hybrid"} else None
        dense_top = self._dense_top(vector, depth) if vector is not None else []
        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_top, 1)}
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_top, 1)}
        if method == "hybrid":
            rows = np.array(sorted(set(bm25_ranks) | set(dense_ranks)), dtype=np.int64)
            k = self.settings.rrf_k
            rank_scores = np.array([(1 / (k + bm25_ranks[i]) if i in bm25_ranks else 0) +
                                    (1 / (k + dense_ranks[i]) if i in dense_ranks else 0) for i in rows])
        elif method == "bm25":
            rows = np.asarray(bm25_top, dtype=np.int64)
            rank_scores = bm25_scores[rows]
        else:
            rows = np.asarray(dense_top, dtype=np.int64)
            rank_scores = self.embeddings[rows] @ vector
        if not len(rows):
            return self._empty_result()
        order = np.lexsort((self.paper_ids[rows], -rank_scores))[:top_n]
        rows, rank_scores = rows[order], rank_scores[order]
        result = self.eligible_papers.iloc[rows].copy().reset_index(drop=True)
        result["embedding_index"] = rows
        result["bm25_score"] = bm25_scores[rows] if bm25_scores is not None else np.nan
        result["dense_score"] = np.clip(self.embeddings[rows] @ vector, -1, 1) if vector is not None else np.nan
        result["hybrid_score"] = rank_scores if method == "hybrid" else np.nan
        result["bm25_rank"] = [bm25_ranks.get(int(i), np.nan) for i in rows]
        result["dense_rank"] = [dense_ranks.get(int(i), np.nan) for i in rows]
        result["hybrid_rank"] = np.arange(1, len(rows) + 1) if method == "hybrid" else np.nan
        nonnegative = np.maximum(rank_scores, 0)
        result["relevance"] = nonnegative / nonnegative.max() if nonnegative.max() > 0 else np.zeros(len(rows))
        return result
