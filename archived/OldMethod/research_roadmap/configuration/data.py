"""Input paths and typed schema mappings. '__auto__' means infer the column."""
from dataclasses import dataclass, field
from .base import ConfigNode

AUTO = "__auto__"


@dataclass
class PaperSchema(ConfigNode):
    paper_id: str | None = AUTO
    title: str | None = AUTO
    abstract: str | None = AUTO
    year: str | None = AUTO
    venue: str | None = AUTO
    citation_count: str | None = AUTO
    is_outside: str | None = AUTO
    records_key: str | None = None
    delimiter: str | None = None

    def mapping(self):
        return {k: v for k, v in self.to_dict().items()
                if v != AUTO and not (k in {"records_key", "delimiter"} and v is None)}


@dataclass
class ReferenceSchema(ConfigNode):
    citing_paper_id: str | None = AUTO
    cited_paper_id: str | None = AUTO
    references: str | None = AUTO
    mode: str | None = None
    reference_item_id: str | None = None
    records_key: str | None = None
    delimiter: str | None = None

    def mapping(self):
        return {k: v for k, v in self.to_dict().items()
                if v != AUTO and not (k in {"mode", "records_key", "delimiter", "reference_item_id"} and v is None)}


@dataclass
class DataConfig(ConfigNode):
    papers_path: str | None = None
    references_path: str | None = None
    paper_schema: PaperSchema = field(default_factory=PaperSchema)
    reference_schema: ReferenceSchema = field(default_factory=ReferenceSchema)
    duplicate_policy: str = "first"
    sample_size: int = 3
    verbose: bool = False

