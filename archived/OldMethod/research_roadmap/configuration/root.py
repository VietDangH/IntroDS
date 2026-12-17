"""The single canonical configuration, independent of query-specific arguments."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
from .base import ConfigNode, ConfigurationError
from .data import DataConfig, PaperSchema, ReferenceSchema
from .retrieval import RetrievalConfig
from .graph import GraphConfig
from .candidates import ExpansionConfig, PropagationConfig, FusionConfig
from .analysis import CommunityConfig, FacetConfig, BridgeConfig
from .selection import SelectionConfig
from .storage import CacheConfig, OutputConfig

SCHEMA_VERSION = 1


@dataclass
class FrameworkConfig(ConfigNode):
    schema_version: int = SCHEMA_VERSION
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    expansion: ExpansionConfig = field(default_factory=ExpansionConfig)
    graph_retrieval: PropagationConfig = field(default_factory=PropagationConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    communities: CommunityConfig = field(default_factory=CommunityConfig)
    facets: FacetConfig = field(default_factory=FacetConfig)
    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self, *, methods=None):
        from .validation import validate_framework
        validate_framework(self, methods=methods)
        return self

    @classmethod
    def from_dict(cls, value):
        from .serialization import decode
        if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
            raise ConfigurationError(f"Configuration requires schema_version={SCHEMA_VERSION}; use from_legacy for older inputs")
        return decode(cls, value).validate()

    def snapshot(self):
        # JSON-compatible reconstruction also normalizes Path values and tuples.
        self.validate()
        return type(self).from_dict(self.to_dict())

    def fingerprint(self):
        from .serialization import canonical_json
        self.validate()
        return hashlib.sha256(canonical_json(self).encode("utf-8")).hexdigest()

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True,
                                   ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        from .serialization import read_json
        return cls.from_dict(read_json(path))

    @classmethod
    def from_legacy(cls, **kwargs):
        from .legacy import from_legacy
        return from_legacy(**kwargs)

    @classmethod
    def legacy_h1(cls):
        """Actual notebook hyperparameters and Drive paths, not library defaults."""
        config = cls()
        config.data.papers_path = "/content/drive/MyDrive/s2_data/papers_final.jsonl"
        config.data.references_path = "/content/drive/MyDrive/s2_data/references_final.jsonl"
        config.data.paper_schema = PaperSchema(paper_id="paperId", title="title", abstract="abstract",
            year="year", venue="conference", citation_count="citationCount", is_outside=None)
        config.data.reference_schema = ReferenceSchema(citing_paper_id="paperId", references="references", mode="adjacency")
        config.retrieval.revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        config.graph.importance.importance_weights = {"topic": .5, "pagerank": .3, "year": .2}
        config.facets.year_bin_width = 1
        directory = "/content/drive/MyDrive/research_roadmap_cache"
        config.cache.normalized.directory = directory
        config.cache.retrieval.directory = directory
        return config.validate()

    def enabled_relations(self):
        layers = self.graph.layers
        return tuple(name for name in ("citation", "semantic", "co_citation", "bibliographic_coupling")
                     if getattr(layers, name).enabled) + layers.custom_layers

