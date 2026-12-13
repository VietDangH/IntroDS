import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

from s2_data.clean_for_embedding import clean_abstract, clean_rows, clean_text


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON: {path}:{number}") from exc


def tokenize(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def tags(value):
    if not value:
        return ()
    if isinstance(value, str):
        value = json.loads(value) if value.lstrip().startswith("[") else re.split(r"[;|]", value)
    return tuple(sorted({str(v).strip().casefold() for v in value if str(v).strip()}))


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    abstract: str
    year: int
    venue: str = ""
    keywords: tuple[str, ...] = ()
    is_query: bool = False

    @property
    def text(self):
        return ". ".join(x for x in (self.title, self.abstract) if x)

    @classmethod
    def parse(cls, row, is_query=False, *, is_draft=False):
        pid = str(row.get("paper_id", row.get("paperId", ""))).strip()
        year = row.get("year")
        if isinstance(year, bool) or not str(year).isdigit() or not 1000 <= int(year) <= 3000:
            return None
        # is_query marks a corpus paper eligible for a dataset split, not a live draft.
        if is_draft:
            title = clean_text(row.get("title")).rstrip(" .")
            abstract, status = clean_abstract(row.get("abstract"))
            if status == "too_short":
                # Same policy as the existing embedding_text(): retain short drafts.
                abstract = clean_text(row.get("abstract"))
        else:
            normalized = clean_rows([{**row, "paperId": pid}], keep=())[0]
            title, abstract = normalized["title"], normalized["abstract"]
        if not pid or not (title or abstract):
            return None
        return cls(pid, title, abstract, int(year), clean_text(row.get("venue") or row.get("conference")),
                   tags(row.get("raw_keywords") or row.get("keywords")), is_query)

    def as_dict(self):
        return asdict(self)


def role_parts(abstract):
    words = abstract.split()
    boundary = math.ceil(0.4 * len(words))
    return " ".join(words[:boundary]), " ".join(words[boundary:])


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_line(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class CsvWriter:
    """Stream rows to disk; empty cells preserve unavailable numeric features."""
    def __init__(self, path, fields, *, append=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not append or not path.exists() or path.stat().st_size == 0
        self.stream = path.open("a" if append else "w", encoding="utf-8-sig", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=fields)
        if needs_header:
            self.writer.writeheader()

    def row(self, row):
        self.writer.writerow({k: "" if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()})

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()


def empty_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output must be an empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path
