"""Global importance is explicit; legacy GraphFeatures remains topic-aware."""
import numpy as np
import pandas as pd
from ..graph import personalized_pagerank, GraphFeatures
from ..configuration import ImportanceConfig
from ..configuration.legacy import component_config


def global_importance(graph, relations=("citation",), direction="out", follow_probability=.85,
                      tolerance=1e-8, max_iterations=200):
    a = graph.project(relations, direction=direction)
    if not len(graph.node_ids):
        return pd.DataFrame(columns=["paper_id", "global_graph_pagerank", "observed_citation_indegree"]), {}
    values, report = personalized_pagerank(a, np.ones(len(graph.node_ids)), follow_probability, tolerance, max_iterations)
    if not report["converged"]:
        raise RuntimeError("Global PageRank did not converge")
    citation = graph.layers.get("citation")
    indegree = np.asarray(citation.sum(axis=0)).ravel() if citation is not None else np.full(len(values), np.nan)
    return pd.DataFrame({"paper_id": graph.node_ids, "global_graph_pagerank": values,
                         "observed_citation_indegree": indegree}), {**report, "seed_policy": "uniform, query-independent"}


class DisabledImportance:
    """No graph arithmetic when importance is explicitly disabled in the new API."""
    def __init__(self, config=None):
        self.settings = component_config(ImportanceConfig, config, name="graph.importance")
        self.settings.enabled = False

    @property
    def config(self):
        return self.settings.to_dict()

    def compute(self, candidates, retrieval, query):
        out = candidates.copy()
        for name in ("topic", "pagerank", "year", "graph"):
            out[name + "_available"] = False
            out[name + "_normalized"] = np.nan
        for name in ("topic_importance", "pagerank", "year_importance", "graph_importance"):
            out[name] = np.nan
        return out, {"graph_features_disabled": True, "config": self.config}

