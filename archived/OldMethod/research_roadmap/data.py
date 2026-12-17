"""Streaming dataset inspection and sparse citation normalization.

Mappings are canonical field -> input column. Generic edge columns such as
``source``/``target`` deliberately require an explicit mapping: use
``{'citing_paper_id': 'source', 'cited_paper_id': 'target'}``, or swap the values
if the input direction is reversed. IDs remain opaque strings, including CSV
leading zeros and ``OA:W...`` identifiers. No metadata rows are invented.
"""
from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import dataclass
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import pandas as pd
from scipy import sparse

DATA_VERSION = "3"
_NULLS = {"", "none", "null", "nan", "nat", "<na>"}
_PAPER_ALIASES = {
    "paper_id": ("paper_id", "paperId", "id", "paperID", "corpus_id"),
    "title": ("title", "paper_title", "paperTitle", "name"),
    "abstract": ("abstract", "paper_abstract", "summary"),
    "year": ("year", "publication_year", "publicationYear", "pub_year"),
    "venue": ("venue", "conference", "journal", "publication_venue"),
    "citation_count": ("citation_count", "citationCount", "cited_by_count", "citations"),
    "is_outside": ("is_outside", "is_external", "outside"),
}
_SOURCE_ALIASES = ("citing_paper_id", "citingPaperId", "citing_id", "citing", "paper_id", "paperId")
_TARGET_ALIASES = ("cited_paper_id", "citedPaperId", "cited_id", "cited", "reference_id", "referenced_paper_id")
_LIST_ALIASES = ("references", "reference_ids", "referenced_works", "refs")


@dataclass
class NormalizedDataset:
    papers: pd.DataFrame
    node_ids: np.ndarray
    adjacency: sparse.csr_matrix
    bibliography_status: pd.Series
    report: dict
    fingerprint: str


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _NULLS
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    return False


def normalize_id(value: Any) -> str | None:
    """Return a stable opaque ID; invalid identifiers do not become string IDs."""
    if _missing(value) or isinstance(value, (bool, dict, list, tuple, np.ndarray)):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _text(value: Any) -> str:
    return "" if _missing(value) or isinstance(value, (dict, list, tuple)) else str(value).strip()


def _number(value: Any, *, year: bool = False) -> float | None:
    if _missing(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    if year and (number < 1 or number > 9999 or number != int(number)):
        return None
    return number


def _boolean(value: Any) -> bool:
    if _missing(value):
        return False
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in {"true", "1", "yes", "y"}:
        return True
    if str(value).strip().lower() in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Unrecognized explicit outside flag: {value!r}")


def _format(path: str | Path) -> str:
    suffixes = Path(path).suffixes
    suffix = suffixes[-2] if suffixes and suffixes[-1].lower() == ".gz" else (suffixes[-1] if suffixes else "")
    formats = {".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "json", ".csv": "csv", ".tsv": "tsv", ".parquet": "parquet", ".pq": "parquet"}
    if suffix.lower() not in formats:
        raise ValueError(f"Unsupported file format: {path}. Use CSV, TSV, JSONL, JSON, or Parquet.")
    return formats[suffix.lower()]


def _open_text(path: str | Path):
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def _json_array(handle) -> Iterator[dict]:
    """Incrementally decode a top-level JSON array, bounded by the largest row."""
    decoder = json.JSONDecoder()
    buffer, position, eof = "", 0, False

    def fill():
        nonlocal buffer, position, eof
        chunk = handle.read(1024 * 1024)
        buffer = buffer[position:] + chunk
        position = 0
        eof = not chunk

    def skip_space():
        nonlocal position
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position < len(buffer) or eof:
                return
            fill()

    fill()
    skip_space()
    if position >= len(buffer) or buffer[position] != "[":
        raise ValueError("JSON must contain a top-level array. For a wrapper object, supply schema={'records_key': 'papers'} and install ijson.")
    position += 1
    first = True
    while True:
        skip_space()
        if position < len(buffer) and buffer[position] == "]":
            position += 1
            skip_space()
            if position < len(buffer):
                raise ValueError("Unexpected content after JSON array")
            return
        if not first:
            if position >= len(buffer) or buffer[position] != ",":
                raise ValueError("Expected comma between JSON records")
            position += 1
            skip_space()
        while True:
            try:
                row, end = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError as exc:
                if eof:
                    raise ValueError("Malformed or truncated JSON dataset") from exc
                fill()
        position = end
        if not isinstance(row, dict):
            raise ValueError("Each JSON dataset record must be an object")
        yield row
        first = False


def iter_records(path: str | Path, schema: Mapping | None = None, batch_size: int = 8192) -> Iterator[dict]:
    """Stream records. Parquet requires pyarrow; wrapped JSON requires ijson."""
    path = Path(path)
    fmt, schema = _format(path), dict(schema or {})
    if fmt == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("Parquet support requires pyarrow: pip install pyarrow") from exc
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
            yield from batch.to_pylist()
        return
    with _open_text(path) as handle:
        if fmt in {"csv", "tsv"}:
            yield from csv.DictReader(handle, delimiter=schema.get("delimiter", "\t" if fmt == "tsv" else ","))
        elif fmt == "jsonl":
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSONL at {path}:{line_no}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a record object at {path}:{line_no}")
                yield row
        elif schema.get("records_key"):
            try:
                import ijson
            except ImportError as exc:
                raise ImportError("Wrapped JSON requires ijson: pip install ijson; or convert to JSONL") from exc
            for row in ijson.items(handle, str(schema["records_key"]) + ".item"):
                if not isinstance(row, dict):
                    raise ValueError("Each wrapped JSON record must be an object")
                yield row
        else:
            yield from _json_array(handle)


def _pick(columns: set, aliases: Iterable[str]) -> str | None:
    return next((key for key in aliases if key in columns), None)


def _resolve_schema(columns: Iterable[str], kind: str, schema: Mapping | None) -> dict:
    columns, explicit = set(columns), dict(schema or {})
    if kind not in {"papers", "references"}:
        raise ValueError("kind must be 'papers' or 'references'")
    if kind == "papers":
        mapping = {key: explicit.get(key, _pick(columns, aliases)) for key, aliases in _PAPER_ALIASES.items()}
        required = ["paper_id"]
    else:
        mapping = {
            "citing_paper_id": explicit.get("citing_paper_id", _pick(columns, _SOURCE_ALIASES)),
            "references": explicit.get("references", _pick(columns, _LIST_ALIASES)),
            "cited_paper_id": explicit.get("cited_paper_id", _pick(columns, _TARGET_ALIASES)),
        }
        mode = explicit.get("mode") or ("edge_list" if explicit.get("cited_paper_id") else ("adjacency" if mapping["references"] else "edge_list"))
        if mode not in {"adjacency", "edge_list"}:
            raise ValueError("reference schema mode must be adjacency or edge_list")
        mapping["mode"] = mode
        mapping["reference_item_id"] = explicit.get("reference_item_id")
        required = ["citing_paper_id", "references" if mode == "adjacency" else "cited_paper_id"]
        if not all(mapping.get(key) for key in required):
            raise ValueError("Cannot infer citation direction. Map citing_paper_id and cited_paper_id explicitly (or citing_paper_id and references for adjacency lists). Generic source/target columns are intentionally ambiguous; swap the mapping values for reversed edges.")
    for key in required:
        if not mapping.get(key):
            raise ValueError(f"Cannot infer {key}; supply an explicit schema mapping. Columns: {sorted(columns)}")
    for key, value in mapping.items():
        if key in {"mode", "reference_item_id"} or value is None:
            continue
        if value not in columns:
            raise ValueError(f"Mapped column {value!r} for {key} is absent")
    return mapping


def _reference_values(value: Any) -> list | None:
    if _missing(value):
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("Reference lists in CSV must be JSON arrays, not delimiter-separated strings") from exc
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError("The mapped references field must contain a list (or a JSON-encoded list)")
    return value


def _target_id(item: Any, mapping: Mapping) -> str | None:
    if isinstance(item, dict):
        key = mapping.get("reference_item_id") or _pick(set(item), ("paper_id", "paperId", "id", "cited_paper_id", "citedPaperId"))
        item = item.get(key) if key else None
    return normalize_id(item)


def _sample(value: Any, depth: int = 0) -> Any:
    if _missing(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _sample(v, depth + 1) for k, v in list(value.items())[:30]}
    if isinstance(value, (list, tuple, np.ndarray)):
        values = [_sample(v, depth + 1) for v in list(value)[:5]]
        return values + ([f"... ({len(value)} entries total)"] if len(value) > 5 else [])
    if isinstance(value, str):
        return value[:240] + ("..." if len(value) > 240 else "")
    if isinstance(value, (bool, int, float)):
        return value
    return str(value)


def inspect_dataset(path: str | Path, kind: str = "papers", schema: Mapping | None = None,
                    sample_size: int = 3, verbose: bool = False,
                    metadata_ids: Iterable[str] | None = None) -> dict:
    """Inspect the complete file with bounded samples; no statistical sampling.

    Standalone reference inspection cannot determine unknown targets without
    metadata_ids. Graph degree statistics are added by normalize_dataset.
    """
    if sample_size < 0:
        raise ValueError("sample_size must be nonnegative")
    columns, nonmissing, ids, years = set(), Counter(), Counter(), Counter()
    samples, count, invalid_ids, invalid_years = [], 0, 0, 0
    mapping = None
    reference_stats = Counter()
    known = None if metadata_ids is None else set(metadata_ids)
    unknown = set()
    for row in iter_records(path, schema):
        count += 1
        columns.update(row)
        for key, value in row.items():
            if not _missing(value):
                nonmissing[key] += 1
        if len(samples) < sample_size:
            samples.append(_sample(row))
    if count:
        # Resolve against the complete column union: sparse JSONL records may
        # introduce an optional field (or a required mapping) after row one.
        mapping = _resolve_schema(columns, kind, schema)
    for row in iter_records(path, schema):
        id_key = "paper_id" if kind == "papers" else "citing_paper_id"
        ident = normalize_id(row.get(mapping[id_key]))
        if ident is None:
            invalid_ids += 1
        else:
            ids[ident] += 1
        if kind == "papers":
            raw_year = row.get(mapping.get("year"))
            year = _number(raw_year, year=True)
            if year is not None:
                years[str(int(year))] += 1
            elif not _missing(raw_year):
                invalid_years += 1
        else:
            values = _reference_values(row.get(mapping["references"])) if mapping["mode"] == "adjacency" else [row.get(mapping["cited_paper_id"])]
            if values is None:
                reference_stats["null_bibliography_rows"] += 1
                continue
            if not len(values):
                reference_stats["explicit_empty_bibliography_rows"] += 1
            for value in values:
                reference_stats["raw_reference_entries"] += 1
                target = _target_id(value, mapping)
                if target is None:
                    reference_stats["invalid_target_ids"] += 1
                elif known is not None and target not in known:
                    reference_stats["references_to_missing_metadata"] += 1
                    unknown.add(target)
    if mapping is None:
        # Empty JSON files have no discoverable schema. Normalization still
        # accepts an empty reference file when the caller supplies its mapping.
        mapping = {k: v for k, v in dict(schema or {}).items() if k not in {"records_key", "delimiter"}}
    report = {
        "path": str(Path(path)), "format": _format(path), "record_count": count,
        "columns": sorted(columns), "resolved_schema": mapping, "samples": samples,
        "missing_values": {key: {"count": count - nonmissing[key], "fraction": (count - nonmissing[key]) / max(1, count)} for key in sorted(columns)},
        "invalid_paper_ids" if kind == "papers" else "invalid_citing_ids": invalid_ids,
        "duplicate_paper_ids" if kind == "papers" else "repeated_citing_ids": sum(n - 1 for n in ids.values()),
        "distinct_valid_ids": len(ids),
    }
    if kind == "papers":
        report.update(year_distribution=dict(sorted(years.items())), invalid_years=invalid_years)
    else:
        report.update(reference_stats)
        report["edge_direction"] = "citing paper -> cited paper"
        report["references_to_missing_metadata"] = reference_stats["references_to_missing_metadata"] if known is not None else None
        report["distinct_targets_missing_metadata"] = len(unknown) if known is not None else None
        report["unknown_target_note"] = "Requires metadata IDs or normalize_dataset" if known is None else "Counts raw reference entries before edge deduplication"
    if verbose:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def _fingerprint(paths: Iterable[str | Path], settings: dict) -> str:
    digest = hashlib.sha256(json.dumps({"version": DATA_VERSION, **settings}, sort_keys=True).encode())
    for path in paths:
        digest.update(b"\x00FILE\x00")
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _degree_summary(values: np.ndarray) -> dict:
    return {"minimum": int(values.min()) if values.size else 0,
            "maximum": int(values.max()) if values.size else 0,
            "mean": float(values.mean()) if values.size else 0.0,
            "median": float(np.median(values)) if values.size else 0.0,
            "p90": float(np.quantile(values, 0.9)) if values.size else 0.0,
            "zero_count": int(np.count_nonzero(values == 0))}


def _restore_types(papers: pd.DataFrame) -> pd.DataFrame:
    papers = papers.reset_index(drop=True)
    for key in ("paper_id", "title", "abstract", "venue"):
        papers[key] = papers[key].fillna("").astype(str)
    papers["year"] = pd.to_numeric(papers["year"], errors="coerce").astype("Int64")
    papers["citation_count"] = pd.to_numeric(papers["citation_count"], errors="coerce").astype("Float64")
    for key in ("is_outside", "text_eligible"):
        papers[key] = papers[key].astype(bool)
    return papers


def _load_cache(folder: Path, fingerprint: str) -> NormalizedDataset | None:
    if not (folder / "complete.json").exists():
        return None
    try:
        with open(folder / "complete.json", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("fingerprint") != fingerprint:
            return None
        papers = _restore_types(pd.read_json(folder / "papers.jsonl", lines=True, dtype={"paper_id": str, "title": str, "abstract": str, "venue": str}, convert_dates=False))
        nodes = np.load(folder / "node_ids.npy", allow_pickle=False)
        status_values = np.load(folder / "bibliography_status.npy", allow_pickle=False)
        adjacency = sparse.load_npz(folder / "adjacency.npz").tocsr()
        with open(folder / "report.json", encoding="utf-8") as handle:
            report = json.load(handle)
        if adjacency.shape != (len(nodes), len(nodes)) or len(status_values) != len(nodes):
            return None
        status = pd.Series(status_values, index=pd.Index(nodes, name="paper_id"), name="bibliography_status")
        report["cache_hit"] = True
        return NormalizedDataset(papers, nodes, adjacency, status, report, fingerprint)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_cache(folder: Path, dataset: NormalizedDataset) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    marker.unlink(missing_ok=True)
    dataset.papers.to_json(folder / "papers.jsonl", orient="records", lines=True, force_ascii=False)
    np.save(folder / "node_ids.npy", dataset.node_ids, allow_pickle=False)
    np.save(folder / "bibliography_status.npy", dataset.bibliography_status.to_numpy(dtype=str), allow_pickle=False)
    sparse.save_npz(folder / "adjacency.npz", dataset.adjacency)
    with open(folder / "report.json", "w", encoding="utf-8") as handle:
        json.dump(dataset.report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump({"fingerprint": dataset.fingerprint, "version": DATA_VERSION}, handle)


def normalize_dataset(papers_path: str | Path, references_path: str | Path,
                      paper_schema: Mapping | None = None, reference_schema: Mapping | None = None,
                      cache_dir: str | Path | None = None, duplicate_policy: str = "first",
                      sample_size: int = 3, verbose: bool = False,
                      force_rebuild: bool = False) -> NormalizedDataset:
    """Normalize metadata and build a uint8 CSR graph with complete node coverage.

    Duplicate metadata rows keep the first occurrence by default (or raise with
    duplicate_policy='error'). Empty lists are observed empty bibliographies;
    absent internal adjacency rows are missing_row; null lists and absent edge
    list sources are unobserved. Outside nodes without rows are unobserved.
    These statuses describe the file, never prove complete real bibliographies.
    Caches use a hash of both input file contents, schemas and normalization
    settings; checking an existing cache still requires linear file hashing.
    """
    from .configuration import PaperSchema, ReferenceSchema, DataConfig
    from .configuration.legacy import component_config
    # Validate legacy inputs once, then use resolved column maps as data-access
    # details. Unknown keys must fail even when an old normalized cache exists.
    paper_schema = component_config(PaperSchema, paper_schema, name="paper_schema").mapping()
    reference_schema = component_config(ReferenceSchema, reference_schema, name="reference_schema").mapping()
    DataConfig(duplicate_policy=duplicate_policy, sample_size=sample_size, verbose=verbose).validate()
    settings = {"paper_schema": dict(paper_schema or {}), "reference_schema": dict(reference_schema or {}),
                "duplicate_policy": duplicate_policy, "sample_size": sample_size}
    fingerprint = _fingerprint([papers_path, references_path], settings)
    cache = Path(cache_dir) / ("normalized_" + fingerprint) if cache_dir else None
    if cache is not None and not force_rebuild:
        result = _load_cache(cache, fingerprint)
        if result is not None:
            if verbose:
                print(json.dumps(result.report, indent=2, ensure_ascii=False))
            return result
    paper_inspection = inspect_dataset(papers_path, "papers", paper_schema, sample_size)
    if paper_inspection["record_count"] == 0:
        raise ValueError("Paper metadata file contains no records")
    mapping = paper_inspection["resolved_schema"]
    columns = {key: [] for key in ("paper_id", "title", "abstract", "year", "venue", "citation_count", "is_outside", "text_eligible")}
    seen, duplicates, invalid = set(), 0, 0
    for row in iter_records(papers_path, paper_schema):
        ident = normalize_id(row.get(mapping["paper_id"]))
        if ident is None:
            invalid += 1
            continue
        if ident in seen:
            duplicates += 1
            if duplicate_policy == "error":
                raise ValueError(f"Duplicate paper ID: {ident}")
            continue
        seen.add(ident)
        title, abstract = _text(row.get(mapping.get("title"))), _text(row.get(mapping.get("abstract")))
        values = {"paper_id": ident, "title": title, "abstract": abstract,
                  "year": _number(row.get(mapping.get("year")), year=True),
                  "venue": _text(row.get(mapping.get("venue"))),
                  "citation_count": _number(row.get(mapping.get("citation_count"))),
                  "is_outside": _boolean(row.get(mapping.get("is_outside"))),
                  "text_eligible": bool(title or abstract)}
        for key, value in values.items():
            columns[key].append(value)
    if not seen:
        raise ValueError("Paper metadata contains no valid IDs")
    papers = _restore_types(pd.DataFrame(columns))
    del columns
    reference_inspection = inspect_dataset(references_path, "references", reference_schema, sample_size, metadata_ids=seen)
    refmap = reference_inspection["resolved_schema"]
    mode = refmap.get("mode", "adjacency" if refmap.get("references") else "edge_list")
    nodes = papers["paper_id"].tolist()
    node_index = {ident: index for index, ident in enumerate(nodes)}
    row_indices, col_indices = array("I"), array("I")
    raw_status: dict[str, str] = {}
    invalid_sources, invalid_targets, self_loops = 0, 0, 0
    priorities = {"unobserved": 0, "observed_empty": 1, "observed_nonempty": 2}

    def node(ident: str) -> int:
        if ident not in node_index:
            if len(nodes) >= 2 ** 32:
                raise ValueError("More than 2^32 graph nodes are not supported")
            node_index[ident] = len(nodes)
            nodes.append(ident)
        return node_index[ident]

    for row in iter_records(references_path, reference_schema):
        source = normalize_id(row.get(refmap["citing_paper_id"]))
        if source is None:
            invalid_sources += 1
            continue
        source_index = node(source)
        values = _reference_values(row.get(refmap["references"])) if mode == "adjacency" else [row.get(refmap["cited_paper_id"])]
        status = "observed_empty" if values is not None and len(values) == 0 else "unobserved"
        for value in values or []:
            target = _target_id(value, refmap)
            if target is None:
                invalid_targets += 1
                continue
            target_index = node(target)
            if source == target:
                self_loops += 1
                continue
            row_indices.append(source_index)
            col_indices.append(target_index)
            status = "observed_nonempty"
        if priorities[status] > priorities.get(raw_status.get(source, "unobserved"), -1) or source not in raw_status:
            raw_status[source] = status
    edge_count = len(row_indices)
    adjacency = sparse.csr_matrix((np.ones(edge_count, dtype=np.uint32),
                                   (np.frombuffer(row_indices, dtype=np.uint32), np.frombuffer(col_indices, dtype=np.uint32))),
                                  shape=(len(nodes), len(nodes)))
    adjacency.sum_duplicates()
    adjacency.data[:] = 1
    adjacency = adjacency.astype(np.uint8)
    adjacency.sort_indices()
    duplicate_edges = edge_count - adjacency.nnz
    del row_indices, col_indices
    outside_ids = set(papers.loc[papers.is_outside, "paper_id"])
    statuses = [raw_status.get(ident, "missing_row" if mode == "adjacency" and ident in seen and ident not in outside_ids else "unobserved") for ident in nodes]
    node_ids = np.asarray(nodes, dtype=str)
    bibliography_status = pd.Series(statuses, index=pd.Index(node_ids, name="paper_id"), name="bibliography_status")
    outdegree = np.diff(adjacency.indptr)
    indegree = np.asarray(adjacency.sum(axis=0)).ravel()
    unknown_nodes = len(nodes) - len(papers)
    unknown_targets = int(np.count_nonzero(indegree[len(papers):]))
    graph_report = {
        "node_count": len(nodes), "edge_count": int(adjacency.nnz), "metadata_paper_count": len(papers),
        "internal_paper_count": int((~papers.is_outside).sum()), "explicit_outside_metadata_count": int(papers.is_outside.sum()),
        "nodes_missing_metadata": unknown_nodes, "outside_reference_node_count": unknown_targets,
        "unknown_source_node_count": int(np.count_nonzero(outdegree[len(papers):])),
        "unique_edges_to_missing_metadata": int(adjacency[:, len(papers):].nnz),
        "invalid_source_rows_removed": invalid_sources, "invalid_targets_removed": invalid_targets,
        "self_loops_removed": self_loops, "duplicate_edges_removed": int(duplicate_edges),
        "in_degree": _degree_summary(indegree), "out_degree": _degree_summary(outdegree),
        "dangling_node_count": int(np.count_nonzero(outdegree == 0)),
        "dangling_node_fraction": float(np.mean(outdegree == 0)),
        "bibliography_status_counts": {str(k): int(v) for k, v in bibliography_status.value_counts().items()},
        "metadata_bibliography_status_counts": {str(k): int(v) for k, v in bibliography_status.iloc[:len(papers)].value_counts().items()},
        "papers_missing_bibliography_rows": int((bibliography_status.iloc[:len(papers)] == "missing_row").sum()),
        "unobserved_metadata_bibliographies": int((bibliography_status.iloc[:len(papers)] == "unobserved").sum()),
        "metadata_without_observed_incoming_edges": int(np.count_nonzero(indegree[:len(papers)] == 0)),
        "direction": "citing paper -> cited paper",
        "scope_note": "Observed file edges only. Missing outgoing edges and zero incoming edges do not establish complete bibliography or lack of influence. Unknown endpoint nodes have no invented metadata.",
        "outside_flag_note": "Metadata is_outside uses only an explicit outside flag; absence of such a flag is not evidence of full observation.",
    }
    report = {"papers": paper_inspection, "references": reference_inspection, "graph": graph_report,
              "normalization": {"duplicate_policy": duplicate_policy, "duplicate_paper_rows_removed": duplicates,
                                "invalid_paper_ids_removed": invalid, "text_eligible_count": int(papers.text_eligible.sum()),
                                "unknown_year_count": int(papers.year.isna().sum())},
              "fingerprint": fingerprint, "cache_hit": False}
    result = NormalizedDataset(papers, node_ids, adjacency, bibliography_status, report, fingerprint)
    if cache is not None:
        _save_cache(cache, result)
    if verbose:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return result


def load_dataset(config, cache=None):
    """Canonical typed entry point; schema dictionaries below are resolved column maps."""
    from .configuration import DataConfig, CachePolicy, ConfigurationError
    from .configuration.legacy import component_config
    config = component_config(DataConfig, config, name="data")
    cache = component_config(CachePolicy, cache, name="cache.normalized")
    if config.papers_path is None or config.references_path is None:
        raise ConfigurationError("Set data.papers_path and data.references_path before loading the dataset")
    result = normalize_dataset(config.papers_path, config.references_path,
        paper_schema=config.paper_schema.mapping(), reference_schema=config.reference_schema.mapping(),
        duplicate_policy=config.duplicate_policy, sample_size=config.sample_size, verbose=config.verbose,
        cache_dir=cache.active_directory, force_rebuild=cache.force_rebuild)
    result.report["input_configuration"] = config.to_dict()
    return result
