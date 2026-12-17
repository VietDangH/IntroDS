"""Text retrieval settings; the shared random seed belongs to FrameworkConfig."""
from dataclasses import dataclass
from .base import ConfigNode


@dataclass
class RetrievalConfig(ConfigNode):
    enabled: bool = True
    method: str = "hybrid"
    seed_budget: int = 300
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str | None = None
    model_id: str | None = None
    batch_size: int = 64
    chunk_size: int = 2048
    dense_backend: str = "faiss"
    device: str | None = None
    embedding_dim: int | None = None
    rrf_k: float = 60.
    retrieval_pool_multiplier: int = 2
    bm25_k1: float = 1.5
    bm25_b: float = .75
    max_features: int | None = None
    token_pattern: str = r"(?u)\b\w+\b"
    include_outside: bool = True
    exclude_outside_candidates: bool = False
    text_separator: str = ". "
    show_progress: bool = True

