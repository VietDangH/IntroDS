"""Prepared corpus with stable integer IDs and strictly masked snapshots."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .io import Paper, jsonl


class Corpus:
    def __init__(self, papers, source, target, edge_year):
        self.papers = papers
        self.ids = [p.paper_id for p in papers]
        self.positions = {pid: i for i, pid in enumerate(self.ids)}
        if len(self.positions) != len(papers):
            raise ValueError("Duplicate canonical paper IDs")
        self.years = np.array([p.year for p in papers], dtype=np.int32)
        self.source = np.asarray(source, dtype=np.int32)
        self.target = np.asarray(target, dtype=np.int32)
        self.edge_year = np.asarray(edge_year, dtype=np.int32)
        if not (len(self.source) == len(self.target) == len(self.edge_year)):
            raise ValueError("Inconsistent edge arrays")
        if len(self.source) and (min(self.source.min(), self.target.min()) < 0 or
                                  max(self.source.max(), self.target.max()) >= len(papers)):
            raise ValueError("Edge endpoint outside corpus")
        if len(self.source) and np.any(self.edge_year < np.maximum(self.years[self.source], self.years[self.target])):
            raise ValueError("Citation observed before endpoint publication")
        self.adjacency = sparse.csr_matrix((np.ones(len(self.source)), (self.source, self.target)),
                                           shape=(len(papers), len(papers)))
        self.edge_positions = {}
        for n, u in enumerate(self.source):
            self.edge_positions.setdefault(int(u), []).append(n)
        h = hashlib.sha256()
        h.update(json.dumps(self.ids, separators=(",", ":")).encode())
        for array in (self.years, self.source, self.target, self.edge_year):
            h.update(array.tobytes())
        self.fingerprint = h.hexdigest()

    @classmethod
    def load(cls, path):
        path = Path(path)
        papers = [Paper(**{**row, "keywords": tuple(row.get("keywords", []))})
                  for row in jsonl(path / "papers.jsonl")]
        with np.load(path / "edges.npz", allow_pickle=False) as edges:
            return cls(papers, edges["source"], edges["target"], edges["year"])

    def positives(self, query):
        i = self.positions.get(query.paper_id)
        if i is None:
            return set()
        locations = np.array(self.edge_positions.get(i, []), dtype=int)
        locations = locations[self.edge_year[locations] <= query.year]
        return {int(v) for v in self.target[locations] if v != i and self.years[v] <= query.year}


class Snapshot:
    def __init__(self, corpus, query):
        self.corpus, self.year = corpus, query.year
        self.query_index = corpus.positions.get(query.paper_id, -1)
        self.allowed = corpus.years <= query.year
        if self.query_index >= 0:
            self.allowed[self.query_index] = False
        self.eligible = np.flatnonzero(self.allowed)
        mask = ((corpus.edge_year <= query.year) & self.allowed[corpus.source] & self.allowed[corpus.target])
        u, v, years = corpus.source[mask], corpus.target[mask], corpus.edge_year[mask]
        n = len(corpus.papers)
        self.adjacency = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
        self.adjacency.sum_duplicates()
        self.adjacency.data[:] = 1
        self.incoming = self.adjacency.T.tocsr()
        self.out_degree = np.asarray(self.adjacency.sum(axis=1)).ravel()
        inv = np.divide(1, self.out_degree, out=np.zeros(n), where=self.out_degree > 0)
        self.inbound = (sparse.diags(inv) @ self.adjacency).T.tocsr()
        self.dangling = (self.out_degree == 0) & self.allowed
        recent = (years >= query.year - 2) & (years < query.year)
        self.velocity = np.bincount(v[recent], minlength=n).astype(float) / 2
        h = hashlib.sha256()
        h.update(json.dumps([query.paper_id, query.year, [corpus.ids[i] for i in self.eligible]], separators=(",", ":")).encode())
        for array in (u, v, years):
            h.update(array.tobytes())
        self.fingerprint = h.hexdigest()

    def refs(self, node):
        return self.adjacency.indices[self.adjacency.indptr[node]:self.adjacency.indptr[node + 1]]

    def citers(self, node):
        return self.incoming.indices[self.incoming.indptr[node]:self.incoming.indptr[node + 1]]

    def ppr(self, seeds, weights, config):
        n = len(self.allowed)
        restart = np.zeros(n)
        seeds, weights = np.asarray(seeds, dtype=int), np.asarray(weights, dtype=float)
        valid = self.allowed[seeds] & (weights > 0)
        np.add.at(restart, seeds[valid], weights[valid])
        if not restart.sum():
            return restart
        if not hasattr(self, "_compact_inbound"):
            self._compact_inbound = self.inbound[self.eligible][:, self.eligible].tocsr()
            self._compact_dangling = self.dangling[self.eligible]
        restart = restart[self.eligible]
        restart /= restart.sum()
        score = restart.copy()
        for _ in range(config.ppr_iterations):
            updated = config.alpha * (self._compact_inbound @ score + score[self._compact_dangling].sum() * restart) + (1 - config.alpha) * restart
            if np.abs(updated - score).sum() < config.ppr_tolerance:
                result = np.zeros(n)
                result[self.eligible] = updated
                return result
            score = updated
        raise RuntimeError("PPR did not converge; increase ppr_iterations")

    def citerank(self, config):
        weights = np.exp(-(self.year - self.corpus.years[self.eligible]) / 3.0)
        return self.ppr(self.eligible, weights, config)

    def common_citers(self, node, anchor):
        left, right = self.citers(node), self.citers(anchor)
        shared = len(np.intersect1d(left, right, assume_unique=True))
        total = len(left) + len(right) - shared
        return shared / total if total else 0.0
