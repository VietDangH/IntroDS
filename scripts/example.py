"""Extract the internal references of the report's running example from the shared release."""
from collections import Counter
import json
from pathlib import Path
from e6.index import rows
from e6.verify import EXPECTED


def trace(raw):
    focus = EXPECTED[10]
    meta = {k: (r['title'], r['year']) for k,r in rows(raw/'papers_final.jsonl')}
    citations, edges = Counter(), []
    for key, record in rows(raw/'references_final.jsonl'):
        targets = record['references']
        if focus in targets:
            citations[meta[key][1]] += 1
        if key == focus:
            outgoing = targets
        if key in EXPECTED:
            edges.extend([EXPECTED.index(key)+1,EXPECTED.index(t)+1] for t in targets if t in EXPECTED)
    return dict(title=meta[focus][0], references=len(outgoing),
                core_references=[meta[t][0] for t in outgoing if t in meta],
                cited_by_year=dict(sorted(citations.items())), internal=sum(citations.values()),
                saved_list=[meta[t] for t in EXPECTED], edges_by_rank=sorted(edges))


if __name__ == "__main__":
    print(json.dumps(trace(Path("data/raw")), ensure_ascii=False, indent=2))
