"""Storage policies are separate from reusable algorithms and per-run arguments."""
from dataclasses import dataclass, field
from .base import ConfigNode


@dataclass
class CachePolicy(ConfigNode):
    directory: str | None = None
    enabled: bool = True
    force_rebuild: bool = False

    @property
    def active_directory(self):
        return self.directory if self.enabled else None


@dataclass
class RetrievalStorage(ConfigNode):
    # Embeddings are disk-backed and resumable; this directory is required.
    directory: str = ".research_roadmap_cache"


@dataclass
class CacheConfig(ConfigNode):
    normalized: CachePolicy = field(default_factory=CachePolicy)
    retrieval: RetrievalStorage = field(default_factory=RetrievalStorage)
    derived: CachePolicy = field(default_factory=CachePolicy)


@dataclass
class OutputConfig(ConfigNode):
    directory: str | None = None

