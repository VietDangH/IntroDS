"""Paper IDs are the only key shared by text indexes and graph layers."""
import numpy as np
import pandas as pd


class PaperRepository:
    def __init__(self, dataset, retrieval=None):
        self.dataset, self.retrieval = dataset, retrieval
        self.node_ids = np.asarray(dataset.node_ids, dtype=str)
        self.node_index = pd.Index(self.node_ids)
        self.metadata = dataset.papers.set_index("paper_id", drop=False)
        if not self.node_index.is_unique or not self.metadata.index.is_unique:
            raise ValueError("Repository IDs must be unique")
        if retrieval is not None:
            self.eligible = pd.Index(np.asarray(retrieval.paper_ids, dtype=str))
            if not self.eligible.is_unique or (self.node_index.get_indexer(self.eligible) < 0).any():
                raise ValueError("Retrieval IDs must uniquely map into the graph")

    def positions(self, ids):
        rows = self.node_index.get_indexer(list(map(str, ids)))
        if (rows < 0).any():
            raise ValueError("Unknown graph paper ID")
        return rows

    def candidate_frame(self, ids):
        ids = list(dict.fromkeys(map(str, ids)))
        positions = self.eligible.get_indexer(ids)
        valid = positions >= 0
        frame = self.retrieval.eligible_papers.iloc[positions[valid]].copy().reset_index(drop=True)
        frame["embedding_index"] = positions[valid]
        return frame

    def query_values(self, query):
        values = np.asarray(self.retrieval.query_relevance(query), dtype=float)
        if values.shape != (len(self.eligible),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid query relevance or retrieval alignment")
        return pd.Series(values, index=self.eligible, name="query_relevance")

    def inspect(self, paper_id):
        pid = str(paper_id)
        row = int(self.positions([pid])[0])
        metadata = self.metadata.loc[pid].to_dict() if pid in self.metadata.index else None
        return {"paper_id": pid, "graph_index": row, "metadata": metadata,
                "bibliography_status": self.dataset.bibliography_status.loc[pid],
                "observed_outdegree": int(self.dataset.adjacency.indptr[row + 1] - self.dataset.adjacency.indptr[row])}

