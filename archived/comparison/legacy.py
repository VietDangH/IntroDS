"""OldMethod selectors on an externally supplied pool and aligned common representation.

Only the graph/feature adapter lives here. The original code in OldMethod must
be importable as research_roadmap. No outside node receives a text vector.
"""

from array import array
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse

from literature_map.index import rows
from research_roadmap.communities.discovery import legacy_candidate_kmeans
from research_roadmap.configuration import FrameworkConfig
from research_roadmap.facets import build_facets
from research_roadmap.graph import personalized_pagerank, year_cohort_percentiles
from research_roadmap.selection import normalize_nonnegative, select_papers
from research_roadmap.utils import normalize_feature

METHODS = tuple(f"E{i}" for i in range(1, 7))


class CudaPageRank:
    """Same power iteration and L1 stop as the legacy CPU implementation."""

    def __init__(self, graph):
        import torch

        transposed = graph.T.tocsr()
        self.adj = torch.sparse_csr_tensor(
            torch.from_numpy(transposed.indptr),
            torch.from_numpy(transposed.indices),
            torch.from_numpy(transposed.data.astype(float)),
            size=graph.shape,
            dtype=torch.float64,
            device="cuda",
        )
        degree = np.diff(graph.indptr).astype(float)
        self.inv = torch.from_numpy(
            np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
        ).cuda()
        self.dangling = torch.from_numpy((degree == 0).astype(float)).cuda()

    def __call__(self, graph, seeds, follow_probability, tolerance, max_iterations):
        import torch

        v = torch.from_numpy(seeds / seeds.sum()).cuda()
        p = v
        for step in range(max_iterations):
            mass = torch.dot(p, self.dangling)
            nxt = follow_probability * (torch.mv(self.adj, p * self.inv) + mass * v)
            nxt += (1.0 - follow_probability) * v
            error = (nxt - p).abs().sum().item()
            p = nxt
            if error <= tolerance:
                break
        result = p.cpu().numpy()
        return result / result.sum(), dict(
            iterations=step + 1, converged=error <= tolerance, l1_change=error
        )


def _adjacency(core_ids, refs_path, excluded):
    """Citing rows and cited columns. Keep *all* permitted targets as nodes."""
    index = {key: i for i, key in enumerate(core_ids)}
    n = len(index)
    seen = np.zeros(n, dtype=bool)
    sources, targets = array("i"), array("i")
    for source, row in rows(Path(refs_path)):
        i = index.get(source, n)
        if i >= n:
            continue
        refs = row.get("references")
        if seen[i] or not isinstance(refs, list):
            raise ValueError(f"Duplicate or invalid reference source {source}")
        seen[i] = True
        for target in refs:
            if not isinstance(target, str) or not target:
                raise ValueError(f"Invalid reference on {source}")
            if target != source and target not in excluded:
                sources.append(i)
                targets.append(index.setdefault(target, len(index)))
    if not seen.all():
        raise ValueError("Missing reference rows for permitted core papers")
    size = len(index)
    graph = sparse.csr_matrix(
        (np.ones(len(sources), dtype=np.uint8), (sources, targets)), shape=(size, size)
    )
    graph.sum_duplicates()
    graph.data.fill(1)
    return graph


class Legacy:
    """Precompute query-independent evidence once. All public positions index db.ids."""

    def __init__(self, db, refs_path, excluded):
        self.db = db
        self.config = FrameworkConfig.legacy_h1()
        # Branch names are optional display metadata and do not affect any selector.
        self.config.communities.naming.method = "none"
        self.ids = np.asarray(db.ids, dtype=object)
        forbidden = set(excluded)
        self.active = np.flatnonzero([key not in forbidden for key in self.ids])
        self.nodes = np.full(len(self.ids), -1, dtype=int)
        self.nodes[self.active] = np.arange(len(self.active))
        self.graph = _adjacency(self.ids[self.active], refs_path, forbidden)
        self.pagerank = personalized_pagerank
        n = len(self.active)
        # All auxiliary nodes are targets only. Their outgoing degree is zero.
        # Use just the core block for incoming topic mass, but preserve complete
        # bibliographies in the denominator and every node in the PageRank walk.
        self.cited_by = self.graph[:n, :n].T.tocsr().astype(float)
        self.degree = np.maximum(1, np.diff(self.graph.indptr[: n + 1]))
        self.incoming = np.diff(self.cited_by.indptr)
        years = dict(db.db.execute("SELECT id, json_extract(data,'$.year') FROM papers"))
        self.years = np.asarray([years[key] for key in self.ids[self.active]], dtype=float)
        cfg = self.config.graph.importance
        self.cohort = year_cohort_percentiles(
            self.years, self.incoming, cfg.min_cohort_size, cfg.max_year_window
        )[0]
        self.coverage = np.empty((0, 0))
        self.weights = np.empty(0)

    def _importance(self, nodes, relevance, cosine):
        # Mirrors GraphFeatures.compute on the common scored-citer universe, without
        # re-encoding the topic, loading text or rehashing a query-specific cache.
        cfg = self.config.graph.importance
        topic = self.cited_by @ (np.clip(cosine[self.active], 0, 1) / self.degree)
        seeds = np.zeros(self.graph.shape[0], dtype=float)
        seeds[nodes] = relevance if relevance.sum() > 0 else 1.0
        pr, report = self.pagerank(
            self.graph, seeds, cfg.follow_probability, cfg.tolerance, cfg.max_iterations
        )
        converged = bool(report["converged"])
        incoming = self.incoming[nodes] > 0
        year = self.cohort[nodes]
        numerator = np.zeros(len(nodes))
        denominator = np.zeros(len(nodes))
        for name, values, observed in (
            ("topic", topic[nodes], incoming),
            ("pagerank", pr[nodes], incoming & converged),
            ("year", year, incoming & np.isfinite(year)),
        ):
            weight = cfg.importance_weights[name]
            numerator += weight * np.nan_to_num(normalize_feature(values, observed), nan=0)
            denominator += weight * observed
        available = denominator > 0
        composite = np.divide(numerator, denominator, out=np.full(len(nodes), np.nan), where=available)
        return composite, available, converged

    def run(self, pool, cos, rrf, k):
        """Return E1–E6 position lists, E6 graph bonuses in pool order and timings."""
        positions = np.asarray(pool)
        cos = np.asarray(cos, dtype=float)
        rrf = np.asarray(rrf, dtype=float)
        if cos.shape != self.ids.shape or rrf.shape != self.ids.shape:
            raise ValueError("Full cosine and RRF vectors must align with db.ids")
        if positions.ndim != 1 or (positions.size and positions.dtype.kind not in "iu"):
            raise ValueError("Candidate pool must be a list of integer positions")
        if np.any(positions < 0) or np.any(positions >= len(self.ids)):
            raise ValueError("Candidate position outside the common corpus")
        if not positions.size:
            self.coverage = np.empty((0, 0))
            self.weights = np.empty(0)
            return (
                {m: [] for m in METHODS},
                np.empty(0),
                {
                    **dict.fromkeys(METHODS, 0.0),
                    "graph": 0.0,
                    "facets": 0.0,
                    "available": 0.0,
                    "converged": False,
                },
            )
        nodes = self.nodes[positions]
        if np.any(nodes < 0) or len(nodes) != len(np.unique(nodes)):
            raise ValueError("Candidate pool contains a forbidden or repeated ID")
        if not np.isfinite(cos[self.active]).all() or not np.isfinite(rrf[positions]).all():
            raise ValueError("Nonfinite retrieval evidence")
        relevance = np.maximum(rrf[positions], 0)
        if relevance.max() > 0:
            relevance /= relevance.max()
        frame = pd.DataFrame(
            dict(
                paper_id=self.ids[positions],
                position=positions,
                relevance=relevance,
                year=self.years[nodes],
            )
        )
        vectors = np.asarray(self.db.matrix[positions])
        start = perf_counter()
        composite, available, converged = self._importance(nodes, relevance, cos)
        frame["graph_importance"] = composite
        frame["graph_available"] = available
        importance = normalize_nonnegative(composite)
        times = dict(
            graph=perf_counter() - start, available=float(available.mean()), converged=converged
        )

        start = perf_counter()
        cfg = self.config
        assignments = legacy_candidate_kmeans(frame.paper_id, vectors, cfg.communities, cfg.seed)
        facets = build_facets(frame, vectors, cfg.facets, assignments, cfg.communities.naming)
        self.coverage, self.weights = facets.coverage, facets.weights
        times["facets"] = perf_counter() - start
        picks = {}
        for method in METHODS:
            start = perf_counter()
            selected = select_papers(
                facets.candidates, vectors, method, k, self.coverage, self.weights, config=cfg.selection
            )
            times[method] = perf_counter() - start
            picks[method] = [int(i) for i in selected.position]
        return picks, importance, times
