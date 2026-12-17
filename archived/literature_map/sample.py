"""Reproduce the bounded integration input. This deliberately biased subset is for debugging."""

import argparse
import json
from pathlib import Path

from .index import rows


def sample(source, output):
    counts = {
        "graph neural network": 18,
        "graph convolution": 14,
        "graph representation": 12,
        "": 36,
    }
    selected = {}
    for key, paper in rows(source / "papers_final.jsonl"):
        category = next(c for c in counts if c in paper["title"].casefold())
        if counts[category]:
            counts[category] -= 1
            selected[key] = {
                k: paper.get(k) for k in ("paperId", "title", "abstract", "year", "conference")
            }
        if not sum(counts.values()):
            break
    if len(selected) != 80:
        raise ValueError("This sample requires the project's core snapshot")
    references = {}
    for key, row in rows(source / "references_final.jsonl"):
        if key in selected:
            targets = [t for t in row["references"] if t in selected]
            # Retain empty-list status even when no target is in the selected subset.
            references[key] = dict(paperId=key, references=targets or row["references"][:1])
        if len(references) == len(selected):
            break
    if set(references) != set(selected):
        raise ValueError("Incomplete reference rows for the sample")
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("papers", selected), ("references", references)):
        with (output / f"{name}_final.jsonl").open("x", encoding="utf8") as f:
            for record in table.values():
                print(json.dumps(record, ensure_ascii=False), file=f)
    print(f"Created a topic-enriched sample of {len(selected)} records at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample(args.source, args.output)
