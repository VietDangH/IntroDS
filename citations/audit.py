"""Stream the corpus once, checking identifiers, graph coverage and source hashes."""
from collections import Counter
import hashlib
from pathlib import Path

from e6.index import rows


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(source):
    root = Path(source)
    papers, refs, extra = (root / f for f in (
        "papers_final.jsonl", "references_final.jsonl", "outside_papers.jsonl"))
    meta = {}
    venues, years, lists, missing = Counter(), Counter(), Counter(), Counter()
    for key, paper in rows(papers):
        year, title = paper.get("year"), paper.get("title")
        abstract = paper.get("abstract")
        if (key in meta or type(year) is not int or not 1000 <= year <= 3000 or
                not isinstance(title, str) or not title.strip() or
                (abstract is not None and not isinstance(abstract, str))):
            raise ValueError(f"Duplicate ID or invalid core record {key}")
        meta[key] = (title, year)
        venues[paper.get("conference") or "unknown"] += 1
        years[str(year)] += 1
        lists[paper.get("list_source") or "unknown"] += 1
        if not (abstract or "").strip():
            missing["abstract"] += 1
    if not meta:
        raise ValueError("Empty corpus")
    seen, incoming, outside = set(), Counter(), Counter()
    counts = Counter()
    for key, row in rows(refs):
        targets = row.get("references")
        if key not in meta or key in seen or not isinstance(targets, list):
            raise ValueError(f"Unknown, repeated or malformed reference row {key}")
        if any(not isinstance(t, str) or not t.strip() for t in targets):
            raise ValueError(f"Invalid target at {key}")
        if len(targets) != len(set(targets)) or key in targets:
            raise ValueError(f"Duplicate or self-reference at {key}")
        seen.add(key)
        if not targets:
            missing["references"] += 1
        for t in targets:
            if t in meta:
                incoming[t] += 1
                counts["internal"] += 1
                counts["forward_year"] += meta[t][1] > meta[key][1]
            else:
                outside[t] += 1
                counts["external"] += 1
    if len(seen) != len(meta):
        raise ValueError(f"{len(meta) - len(seen)} missing reference rows")
    summary = dict(core=len(meta), by_venue=venues, by_year=years, lists=lists,
                   missing=missing, outside_ids=len(outside), nodes=len(meta)+len(outside),
                   edges=counts["internal"]+counts["external"], internal=counts["internal"],
                   external=counts["external"], later_internal_targets=counts["forward_year"],
                   uncited_core=len(meta)-len(incoming), singleton_outside=sum(v == 1 for v in outside.values()),
                   top_core=[dict(title=meta[k][0], year=meta[k][1], incoming=n)
                             for k, n in incoming.most_common(10)])
    if extra.exists():
        ids = set()
        for key, paper in rows(extra):
            if key in meta or key in ids or key not in outside:
                raise ValueError(f"Outside row is a duplicate, core or uncited ID {key}")
            if paper.get("cited_by_in_set", outside[key]) != outside[key]:
                raise ValueError(f"Outside citation count differs for {key}")
            ids.add(key)
        summary["outside_rows"] = len(ids)
        summary["outside_edges_with_metadata_row"] = sum(outside[k] for k in ids)
        summary["repeated_outside_without_row"] = sum(n > 1 and k not in ids for k, n in outside.items())
    summary["sha256"] = {p.name: digest(p) for p in (papers, refs, extra) if p.exists()}
    return summary
