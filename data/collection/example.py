"""Extract the internal references of the report's running example from the shared release."""
from collections import Counter
import json
from pathlib import Path
from .records import rows

# Paper IDs in the published reading list for “Attention Transformer”.
READING_LIST = [
    "131ba9932572c92155874db93626cf299659254e",
    "268d347e8a55b5eb82fb5e7d2f800e33c75ab18a",
    "2a4024163826151303aa0bbb18320b8a67167794",
    "0acd7ff5817d29839b40197f7a4b600b7fba24e4",
    "48af9b314181b04edcc0b7224ffe4689036b755f",
    "0ae67202f0584afccefa770865d14a46655d2975",
    "e5cb26148791b57bfd36aa26ce2401e231d01b57",
    "97ed18b9f4197d71ad7a6bc4dade4f69b15cd139",
    "1a883522f3c0051d70be1f8cbdb8989a77395006",
    "7cd11b9f4502669b27794b222a03bbd741912015",
    "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
    "ebbd118d7f6383f8a08eb6ea6fbfd24a19639505",
    "c8b25fab5608c3e033d34b4483ec47e68ba109b7",
    "ad7bcec33f5206d4f28687a6a5a950de67010651",
    "62b18cc55dcc7ffe52c28e1086aee893b7bc4334",
]


def trace(raw):
    focus = READING_LIST[10]
    meta = {k: (r['title'], r['year']) for k,r in rows(raw/'papers_final.jsonl')}
    citations, edges = Counter(), []
    for key, record in rows(raw/'references_final.jsonl'):
        targets = record['references']
        if focus in targets:
            citations[meta[key][1]] += 1
        if key == focus:
            outgoing = targets
        if key in READING_LIST:
            edges.extend([READING_LIST.index(key)+1,READING_LIST.index(t)+1] for t in targets if t in READING_LIST)
    return dict(title=meta[focus][0], references=len(outgoing),
                core_references=[meta[t][0] for t in outgoing if t in meta],
                cited_by_year=dict(sorted(citations.items())), internal=sum(citations.values()),
                saved_list=[meta[t] for t in READING_LIST], edges_by_rank=sorted(edges))


if __name__ == "__main__":
    print(json.dumps(trace(Path("data/raw")), ensure_ascii=False, indent=2))
