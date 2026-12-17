"""Sparse layers retain raw weights; consumer-specific projections are explicit."""
from dataclasses import asdict
import numpy as np
import pandas as pd
from scipy import sparse
from ..core.cache import ArtifactCache, sparse_hash
from ..utils import array_hash, stable_hash


def symmetrize(matrix, mode):
    a = sparse.csr_matrix(matrix, dtype=np.float32)
    if mode == "directed":
        return a
    if mode == "max":
        return a.maximum(a.T).tocsr()
    if mode == "mean":
        return ((a + a.T) * .5).tocsr()
    if mode == "mutual":
        return a.minimum(a.T).tocsr()
    raise ValueError("symmetrization must be directed, max, mean or mutual")


def prune(matrix, ids, minimum=0., top_k=None):
    if not np.isfinite(minimum) or minimum < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Invalid edge threshold or neighbor limit")
    a = sparse.csr_matrix(matrix, dtype=np.float32).copy()
    a.setdiag(0)
    a.data[a.data < minimum] = 0
    a.eliminate_zeros()
    if top_k is None:
        return a
    for i in range(a.shape[0]):
        lo, hi = a.indptr[i:i + 2]
        if hi - lo > top_k:
            order = np.lexsort((ids[a.indices[lo:hi]], -a.data[lo:hi]))
            a.data[lo + order[top_k:]] = 0
    a.eliminate_zeros()
    return a


def normalize_edges(a, method):
    a = sparse.csr_matrix(a, dtype=np.float64)
    if method == "none":
        return a
    if method == "max":
        return a / a.data.max() if a.nnz else a
    rows = np.asarray(a.sum(axis=1)).ravel()
    if method == "row":
        inv = np.divide(1., rows, out=np.zeros_like(rows), where=rows > 0)
        return (sparse.diags(inv) @ a).tocsr()
    if method == "symmetric":
        cols = np.asarray(a.sum(axis=0)).ravel()
        left = np.divide(1., np.sqrt(rows), out=np.zeros_like(rows), where=rows > 0)
        right = np.divide(1., np.sqrt(cols), out=np.zeros_like(cols), where=cols > 0)
        return (sparse.diags(left) @ a @ sparse.diags(right)).tocsr()
    raise ValueError("edge_normalization must be none, row, symmetric or max")


class LayeredGraph:
    def __init__(self, node_ids, fingerprint="", *, config=None):
        self.node_ids = np.asarray(node_ids, dtype=str)
        self.index = pd.Index(self.node_ids)
        if not self.index.is_unique:
            raise ValueError("Graph node IDs must be unique")
        self.fingerprint, self.config = fingerprint, config
        self.layers, self.reports, self._reverse = {}, {}, {}

    def add_layer(self, name, adjacency, report=None):
        a = sparse.csr_matrix(adjacency)
        if a.shape != (len(self.node_ids), len(self.node_ids)):
            raise ValueError("Layer must align with all graph node IDs")
        if not np.isfinite(a.data).all() or (a.data < 0).any():
            raise ValueError("Graph relationship strengths must be finite and nonnegative")
        a = a.copy(); a.sum_duplicates(); a.eliminate_zeros(); a.sort_indices()
        self.layers[name] = a
        self.reports[name] = {**(report or {}), "edge_count": int(a.nnz)}
        self._reverse.pop(name, None)
        return self

    def neighbors(self, paper_id, relation="citation", direction="out", limit=None):
        if relation not in self.layers:
            raise ValueError(f"Disabled/unbuilt relationship: {relation}")
        i = self.index.get_indexer([str(paper_id)])[0]
        if i < 0:
            raise ValueError(f"Unknown paper ID: {paper_id}")
        a = self.layers[relation]
        if direction in {"in", "both", "undirected"}:
            if relation not in self._reverse:
                self._reverse[relation] = a.T.tocsr()
            reverse = self._reverse[relation]
        if direction == "in":
            row = reverse.getrow(i)
        elif direction in {"both", "undirected"}:
            row = a.getrow(i).maximum(reverse.getrow(i))
        elif direction == "out":
            row = a.getrow(i)
        else:
            raise ValueError("direction must be out, in, both or undirected")
        order = np.lexsort((self.node_ids[row.indices], -row.data))
        if limit is not None:
            order = order[:limit]
        return [(str(self.node_ids[row.indices[j]]), float(row.data[j])) for j in order]

    def project(self, relations=None, *, direction=None, weights=None, normalization=None, node_ids=None):
        names = tuple(self.layers) if relations is None else tuple(relations)
        if not names or set(names) - set(self.layers):
            raise ValueError(f"Requested layers are unavailable: {names}")
        cfg = self.config
        direction = direction or (cfg.graph_direction_mode if cfg else "out")
        normalization = normalization or (cfg.edge_normalization if cfg else "none")
        result = sparse.csr_matrix((len(self.node_ids), len(self.node_ids)), dtype=float)
        default_weights = {name: getattr(getattr(cfg, name, None), "weight", 1.)
                           for name in ("citation", "semantic", "co_citation", "bibliographic_coupling")}
        for name in names:
            weight = (weights or {}).get(name, default_weights.get(name, 1.))
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("Layer mixing weights must be finite and nonnegative")
            if weight:
                result = result + weight * normalize_edges(self.layers[name], normalization)
        if direction == "in":
            result = result.T.tocsr()
        elif direction in {"both", "undirected"}:
            result = result.maximum(result.T).tocsr()
        elif direction != "out":
            raise ValueError("Unknown graph direction")
        ids = self.node_ids
        if node_ids is not None:
            rows = self.index.get_indexer(list(map(str, node_ids)))
            if (rows < 0).any() or len(set(rows)) != len(rows):
                raise ValueError("Projection node IDs must be unique and known")
            result = result[rows][:, rows].tocsr()
            ids = ids[rows]
        if cfg:
            result = prune(result, ids, cfg.min_edge_weight, cfg.max_neighbors_per_node)
            if direction in {"both", "undirected"} and cfg.max_neighbors_per_node is not None:
                result = result.minimum(result.T).tocsr()
        return result

    def identity(self, relations=None):
        names = tuple(self.layers) if relations is None else tuple(relations)
        cfg = self.config
        projection = {} if cfg is None else {
            "edge_normalization": cfg.edge_normalization, "direction": cfg.graph_direction_mode,
            "min_edge_weight": cfg.min_edge_weight, "max_neighbors_per_node": cfg.max_neighbors_per_node,
            "weights": {name: getattr(getattr(cfg, name, None), "weight", 1.) for name in names}}
        return stable_hash({"dataset": self.fingerprint, "nodes": array_hash(self.node_ids),
            "layers": {name: sparse_hash(self.layers[name]) for name in names}, "projection": projection})

    def diagnostics(self):
        return {"enabled_edge_types": list(self.layers), "layers": self.reports,
                "construction": asdict(self.config) if self.config else {},
                "node_count": len(self.node_ids), "citation_direction": "citing -> cited"}


def build_graph(dataset, retrieval, config, cache=None, candidate_ids=None):
    """Global citation/semantic layers; overlaps optionally restricted to candidates."""
    from .semantic import semantic_layer
    from .overlap import overlap_layer
    from ..configuration import FrameworkConfig, GraphConstructionConfig
    # Root input remains supported for existing injected graph builders.
    if isinstance(config, FrameworkConfig):
        config = config.graph.layers
    if not isinstance(config, GraphConstructionConfig):
        raise TypeError("build_graph requires GraphConstructionConfig")
    config.validate()
    cache = cache or ArtifactCache()
    graph = LayeredGraph(dataset.node_ids, dataset.fingerprint, config=config)
    enabled = tuple(name for name in ("citation", "semantic", "co_citation", "bibliographic_coupling")
                    if getattr(config, name).enabled) + config.custom_layers
    if "citation" in enabled:
        graph.add_layer("citation", dataset.adjacency, {"scope": "corpus", "direction": "citing -> cited"})
    if "semantic" in enabled:
        a, report = semantic_layer(dataset, retrieval, config.semantic, cache)
        graph.add_layer("semantic", a, report)
    for name in ("co_citation", "bibliographic_coupling"):
        if name in enabled:
            options = getattr(config, name)
            if options.scope == "candidate" and candidate_ids is None:
                continue
            ids = dataset.papers.paper_id.tolist() if options.scope == "corpus" else candidate_ids
            a, report = overlap_layer(dataset, name, ids, options, cache)
            graph.add_layer(name, a, report)
    return graph

