"""Final E6 ranking, with optional post-selection reading groups."""
import argparse
from bisect import bisect_left
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from .index import Recommender, encoder, read
from .retrieve import retrieve
from .ranking import scores as compute_scores, clusters

DEPTH, SCALE, WEIGHT, CAP = read(Path(__file__).with_name("lock.json"))["settings"]
if (DEPTH, SCALE, WEIGHT, CAP) != (750, "max", 1, None):
    raise ValueError("Unexpected E6 configuration")
DEFAULT_K = 15


def organize(db, papers):
    """Group selected papers, identifying each group by a representative title."""
    positions = np.array([bisect_left(db.ids, r['paperId']) for r in papers])
    labels = clusters(db.x, positions, 3)
    # Number the groups by their first occurrence in the ranked list.
    grouped = [dict(row) for row in papers]
    for number, label in enumerate(dict.fromkeys(labels), 1):
        members = np.flatnonzero(labels == label)
        vectors = db.x[positions[members]].astype(float)
        nearest = members[np.argmax(vectors @ vectors.mean(axis=0))]
        for i in members:
            grouped[i].update(group=number, example_title=papers[nearest]['title'])
    return grouped


def recommend(db, topic, vector, k=DEFAULT_K, group=False):
    if type(k) is not int or not 1 <= k <= min(DEPTH, len(db.ids)):
        raise ValueError('Choose a result count from 1 through the available pool size')
    pool, fused, cosine = retrieve(db, topic, vector, DEPTH)
    relevance, importance, scores = compute_scores(fused, db.incoming[pool])
    selected = np.lexsort((pool, -scores))[:k]
    results = []
    for rank, j in enumerate(selected, 1):
        i = pool[j]
        paper_id = db.ids[i]
        title, year = db.db.execute('SELECT title,year FROM docs WHERE id=?', (paper_id,)).fetchone()
        results.append(dict(rank=rank, paperId=paper_id, title=title, year=year,
                            candidate_rank=int(j+1), incoming=int(db.incoming[i]),
                            relevance=float(relevance[j]), importance=float(importance[j]),
                            score=float(scores[j]), cosine=float(cosine[j])))
    return organize(db, results) if group else results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('index',type=Path)
    parser.add_argument('--topic',required=True)
    parser.add_argument('-k',type=int,default=DEFAULT_K)
    parser.add_argument('--group', action='store_true')
    args = parser.parse_args(argv)
    with closing(Recommender(args.index)) as db:
        rows = recommend(db,args.topic,encoder()(args.topic),args.k,args.group)
        print(json.dumps(rows,ensure_ascii=False))


if __name__ == "__main__":
    main()
