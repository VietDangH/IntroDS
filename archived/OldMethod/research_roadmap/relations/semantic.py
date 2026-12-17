"""Batched kNN graph construction; no corpus-wide pairwise matrix."""
from array import array
from dataclasses import asdict
import numpy as np
import pandas as pd
from scipy import sparse
from ..utils import array_hash
from .layers import symmetrize


def semantic_layer(dataset, retrieval, config, cache):
    if config.semantic_top_k < 1 or config.batch_size < 1:
        raise ValueError("Semantic neighbor count and batch size must be positive")
    if config.semantic_metric not in {"cosine", "euclidean"}:
        raise ValueError("semantic_metric must be cosine or euclidean")
    if not 0 <= config.semantic_similarity_threshold <= 1:
        raise ValueError("Semantic similarity threshold must be in [0,1]")
    if retrieval.embeddings is None:
        raise ValueError("Build embeddings before enabling semantic graph construction")
    ids = np.asarray(retrieval.paper_ids, dtype=str)
    x = retrieval.embeddings
    if x.shape[0] != len(ids):
        raise ValueError("Semantic embedding/ID alignment mismatch")
    deps = {"dataset": dataset.fingerprint, "ids": array_hash(ids),
            "embedding_key": getattr(retrieval, "cache_key", None),
            "embeddings": array_hash(x), "config": {k: v for k, v in asdict(config).items() if k not in {"enabled", "weight"}}}
    saved = cache.load("semantic", deps)
    if saved:
        return saved[0], {**saved[1], "cache_hit": True}
    rows = pd.Index(dataset.node_ids).get_indexer(ids)
    if (rows < 0).any():
        raise ValueError("Semantic paper ID missing from graph universe")
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(norms).all() or not np.all(np.isclose(norms, 1, atol=1e-4) | (norms == 0)):
        raise ValueError("Semantic graph requires finite unit-normalized or zero embedding rows")
    n = len(ids)
    k = min(n, config.semantic_top_k + 1)
    index = None
    if config.backend in {"reuse_faiss", "hnsw"} and n:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("Semantic FAISS backends require faiss-cpu") from exc
        if config.backend == "reuse_faiss":
            index = retrieval.dense_index
            if index is None or index.ntotal != n or index.d != x.shape[1]:
                raise ValueError("reuse_faiss requires the aligned existing dense index")
            if index.metric_type != faiss.METRIC_INNER_PRODUCT:
                raise ValueError("reuse_faiss requires an inner-product index over unit embeddings")
        else:
            if min(config.hnsw_m, config.ef_construction, config.ef_search, config.threads) < 1:
                raise ValueError("HNSW parameters must be positive")
            previous_threads = faiss.omp_get_max_threads()
            try:
                faiss.omp_set_num_threads(config.threads)
                index = faiss.IndexHNSWFlat(x.shape[1], config.hnsw_m, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = config.ef_construction
                index.hnsw.efSearch = config.ef_search
                for start in range(0, n, config.batch_size):
                    index.add(np.ascontiguousarray(x[start:start + config.batch_size], dtype=np.float32))
            finally:
                faiss.omp_set_num_threads(previous_threads)
    elif config.backend == "numpy":
        if n > config.numpy_max_nodes:
            raise ValueError("numpy semantic graph exceeds numpy_max_nodes; select a FAISS backend")
    elif config.backend not in {"reuse_faiss", "hnsw"}:
        raise ValueError("Unknown semantic backend; no silent fallback")
    source, target, strengths = array("I"), array("I"), array("f")
    for start in range(0, n, config.batch_size):
        stop = min(n, start + config.batch_size)
        if index is not None:
            distances, neighbors = index.search(np.ascontiguousarray(x[start:stop], dtype=np.float32), k)
        for local, i in enumerate(range(start, stop)):
            if norms[i] == 0:
                continue
            if index is None:
                cosine = np.clip(np.asarray(x @ x[i]), -1, 1)
                js = np.lexsort((ids, -cosine))[:k]
                values = cosine[js]
            else:
                js, values = neighbors[local], np.clip(distances[local], -1, 1)
            valid = (js >= 0) & (js != i)
            js, values = js[valid], values[valid]
            valid = norms[js] > 0
            js, values = js[valid], values[valid]
            if config.semantic_metric == "euclidean":
                values = 1. / (1. + np.sqrt(np.maximum(0, 2 - 2 * values)))
            valid = (values >= config.semantic_similarity_threshold) & (values > 0)
            js, values = js[valid], values[valid]
            order = np.lexsort((ids[js], -values))[:config.semantic_top_k]
            source.extend([int(rows[i])] * len(order))
            target.extend(map(int, rows[js[order]]))
            strengths.extend(map(float, values[order]))
    a = sparse.csr_matrix((np.asarray(strengths), (np.asarray(source, dtype=int), np.asarray(target, dtype=int))),
                          shape=dataset.adjacency.shape)
    a = symmetrize(a, config.semantic_symmetrization)
    report = {"config": deps["config"], "scope": "corpus text-eligible papers",
              "missing_embeddings": len(dataset.node_ids) - int(np.count_nonzero(norms)),
              "approximate": config.backend == "hnsw", "cache_hit": False,
              "top_k_scope": "outgoing before symmetrization; union may increase degree"}
    cache.save("semantic", deps, a, report)
    return a, report

