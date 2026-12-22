"""Read the actual Semantic Scholar files in data/raw without altering them."""
from collections import Counter
from dataclasses import replace
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np

from .config import Config
from .io import Paper, dump_json, empty_directory, jsonl, sha256, tokenize, write_line


def main_rows(path, limit, config):
    if limit is None:
        yield from jsonl(path)
        return
    # Source files may be sorted by conference/year. A prefix could have no Train.
    # Reserve one third of the sample for each split and use stable hash priority.
    budgets = {s: limit // 3 + int(i < limit % 3) for i, s in enumerate(("train", "val", "test"))}
    heaps = {s: [] for s in budgets}
    for line_number, row in enumerate(jsonl(path)):
        year = row.get("year")
        if isinstance(year, bool) or not str(year).isdigit() or not 1000 <= int(year) <= 3000:
            continue
        split = config.split(int(year))
        if budgets[split] == 0:
            continue
        pid = str(row.get("paperId", row.get("paper_id", "")))
        digest = int.from_bytes(hashlib.sha256(f"{config.random_seed}|{pid}".encode()).digest()[:8], "big")
        item = (-digest, line_number, row)
        if len(heaps[split]) < budgets[split]:
            heapq.heappush(heaps[split], item)
        elif item[:2] > heaps[split][0][:2]:
            heapq.heapreplace(heaps[split], item)
    for split in ("train", "val", "test"):
        for _, _, row in sorted(heaps[split], key=lambda x: x[1]):
            yield row


def deduplicate(papers, mode="exact", seed=42):
    aliases, representatives = {}, {}
    exact = {}
    lsh = None
    if mode == "near":
        from datasketch import MinHash, MinHashLSH
        from sklearn.feature_extraction.text import TfidfVectorizer
        lsh = MinHashLSH(threshold=0.85, num_perm=128)
    for p in sorted(papers, key=lambda p: (p.year, p.paper_id)):
        match, mh = None, None
        key = (" ".join(tokenize(p.title)), " ".join(tokenize(p.abstract)))
        possible = list(exact.get(key, [])) if mode != "none" else []
        if lsh is not None and tokenize(p.title):
            mh = MinHash(num_perm=128, seed=seed)
            for word in sorted(set(tokenize(p.title))):
                mh.update(word.encode())
            possible += lsh.query(mh)
        for pid in sorted(set(possible)):
            other = representatives[pid]
            if p.year - other.year > 1:
                continue
            if key == (" ".join(tokenize(other.title)), " ".join(tokenize(other.abstract))):
                match = pid
                break
            a, b = set(tokenize(p.title)), set(tokenize(other.title))
            if not a or not b or len(a & b) / len(a | b) < 0.85 or not p.abstract or not other.abstract:
                continue
            # Pair-local IDF does not learn a vocabulary from future test records.
            try:
                tf = TfidfVectorizer(tokenizer=tokenize, token_pattern=None).fit_transform([p.abstract, other.abstract])
                cosine = float((tf[0] @ tf[1].T).toarray()[0, 0])
            except ValueError:
                cosine = 0.0
            if cosine >= 0.90:
                match = pid
                break
        aliases[p.paper_id] = match or p.paper_id
        if match:
            if p.is_query:
                representatives[match] = replace(representatives[match], is_query=True)
        else:
            representatives[p.paper_id] = p  # Earliest metadata; never backdate conference text.
            exact.setdefault(key, []).append(p.paper_id)
            if lsh is not None and mh is not None:
                lsh.insert(p.paper_id, mh)
    return representatives, aliases


def prepare(data_dir, output, config=None, limit_main=None, limit_outside=None,
            include_outside=True, dedup="exact"):
    config = config or Config()
    data_dir, output = Path(data_dir), empty_directory(output)
    if dedup not in {"none", "exact", "near"}:
        raise ValueError("dedup must be none, exact or near")
    for value in (limit_main, limit_outside):
        if value is not None and value < 1:
            raise ValueError("Paper limits must be positive")
    papers_path = data_dir / "papers_final.jsonl"
    references_path = data_dir / "references_final.jsonl"
    outside_path = data_dir / "outside_papers.jsonl"
    stats = Counter()
    papers, external_aliases = {}, {}
    for row in main_rows(papers_path, limit_main, config):
        p = Paper.parse(row, is_query=True)
        if p is None:
            stats["invalid_main_papers"] += 1
            continue
        if p.paper_id in papers:
            raise ValueError(f"Duplicate main paperId: {p.paper_id}")
        papers[p.paper_id] = p
        stats["main_papers"] += 1
    if not papers:
        raise ValueError("No valid main papers")
    raw_edges, referenced = [], set()
    for row in jsonl(references_path):
        source = str(row.get("paperId", row.get("paper_id", "")))
        if source not in papers:
            continue
        refs = row.get("references", [])
        if not isinstance(refs, list):
            raise ValueError("references must be a list of IDs")
        for ref in refs:
            target = str(ref.get("paperId", "")) if isinstance(ref, dict) else str(ref)
            if target:
                raw_edges.append((source, target, papers[source].year))
                referenced.add(target)
    if include_outside and outside_path.exists():
        for row in jsonl(outside_path):
            pid = str(row.get("paperId", row.get("paper_id", "")))
            merged = [str(v) for v in (row.get("merged_ids") or [])]
            if pid not in referenced and not referenced.intersection(merged):
                continue
            p = Paper.parse(row)
            if p is None:
                stats["invalid_outside_papers"] += 1
                continue
            for alias in merged:
                if alias not in papers:  # Main IDs are authoritative; do not silently reassign them.
                    external_aliases[alias] = pid
            if pid not in papers:
                papers[pid] = p
                stats["outside_papers"] += 1
            if limit_outside is not None and stats["outside_papers"] >= limit_outside:
                break
    canonical, aliases = deduplicate(list(papers.values()), dedup, config.random_seed)
    for original, target in external_aliases.items():
        aliases[original] = aliases[target]
    ordered = sorted(canonical.values(), key=lambda p: p.paper_id)
    position = {p.paper_id: i for i, p in enumerate(ordered)}
    edges = {}
    for u, v, year in raw_edges:
        if v not in aliases:
            stats["references_outside_loaded_corpus"] += 1
            continue
        source, target = aliases[u], aliases[v]
        if source == target:
            stats["self_edges_removed"] += 1
            continue
        if canonical[target].year > year:
            stats["future_references_removed"] += 1
            continue
        key = (position[source], position[target])
        if key in edges:
            stats["duplicate_edges_removed"] += 1
        edges[key] = min(year, edges.get(key, year))
    stats["canonical_papers"] = len(ordered)
    stats["deduplicated_papers"] = len(papers) - len(ordered)
    stats["edges"] = len(edges)
    with (output / "papers.jsonl").open("w", encoding="utf-8") as stream:
        for p in ordered:
            write_line(stream, p.as_dict())
    sorted_edges = sorted(edges.items())
    np.savez_compressed(output / "edges.npz",
                        source=np.array([e[0][0] for e in sorted_edges], dtype=np.int32),
                        target=np.array([e[0][1] for e in sorted_edges], dtype=np.int32),
                        year=np.array([e[1] for e in sorted_edges], dtype=np.int32))
    dump_json(output / "aliases.json", aliases)
    dump_json(output / "config.json", config.to_dict())
    report = {"counts": dict(stats), "dedup": dedup, "include_outside": include_outside,
              "limit_main": limit_main, "limit_outside": limit_outside,
              "input_sha256": {"papers_final.jsonl": sha256(papers_path),
                               "references_final.jsonl": sha256(references_path)},
              "ignored_fields": ["citationCount", "cited_by_in_set", "authors", "publicationDate"],
              "time_resolution": "year; same-year papers are considered available",
              "outside_graph": "Outside papers have only incoming edges observed in references_final; unknown outgoing references are not fabricated."}
    if include_outside and outside_path.exists():
        report["input_sha256"]["outside_papers.jsonl"] = sha256(outside_path)
    dump_json(output / "prepare_report.json", report)
    return report
