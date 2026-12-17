"""Structural extension contracts. Implementations need not inherit a base class."""
from typing import Protocol, Any
import numpy as np
import pandas as pd


class TextRetriever(Protocol):
    paper_ids: np.ndarray
    embeddings: Any
    eligible_papers: pd.DataFrame
    config: dict
    def retrieve_candidates(self, query: str, top_n: int, method: str) -> pd.DataFrame: ...
    def query_relevance(self, query: str) -> np.ndarray: ...


class ImportanceScorer(Protocol):
    config: dict
    def compute(self, candidates: pd.DataFrame, retrieval: TextRetriever, query: str) -> tuple[pd.DataFrame, dict]: ...


class GraphBuilder(Protocol):
    def __call__(self, dataset, retrieval: TextRetriever, config, cache): ...
