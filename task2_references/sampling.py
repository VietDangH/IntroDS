from collections import defaultdict
from collections.abc import Sequence
from bisect import bisect_left, bisect_right
import hashlib
import random


class _Without(Sequence):
    """Sorted pool minus a few used IDs, without copying/sorting the whole pool."""
    def __init__(self, values, excluded):
        self.values = values
        positions = []
        for value in sorted(excluded):
            position = bisect_left(values, value)
            if position < len(values) and values[position] == value:
                positions.append(position)
        self.skips = [position - i for i, position in enumerate(positions)]

    def __len__(self):
        return len(self.values) - len(self.skips)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.values[index + bisect_right(self.skips, index)]


def prepare_metadata(corpus):
    """Build immutable lookup pools before starting concurrent queries."""
    if not hasattr(corpus, "_sampling_metadata"):
        venues, domains = defaultdict(set), defaultdict(set)
        for v, p in enumerate(corpus.papers):
            if p.venue:
                venues[p.venue.casefold()].add(v)
            for domain in p.keywords:
                domains[domain].add(v)
        corpus._sampling_metadata = venues, domains
    return corpus._sampling_metadata


def negatives(corpus, query, positives, snapshot, lexical_top100, config):
    """Sample 3 lexical, 4 structural, 2 random per positive; preserve audit."""
    pool = set(map(int, snapshot.eligible)) - positives
    sources = defaultdict(set)
    for v in positives:
        sources[v].add("positive")
    audit = []
    # Metadata membership never changes; apply the query's time/positive filter below.
    venues, domains = prepare_metadata(corpus)
    random_pool = sorted(pool)
    lexical_pool = sorted(set(lexical_top100) & pool)
    for positive in sorted(positives):
        digest = hashlib.sha256(f"{config.random_seed}|{query.paper_id}|{corpus.ids[positive]}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        p = corpus.papers[positive]
        structural = set(map(int, snapshot.refs(positive))) | venues.get(p.venue.casefold(), set())
        for domain in p.keywords:
            structural |= domains.get(domain, set())
        pools = (lexical_pool, sorted(structural & pool), random_pool)
        used = set()
        for kind, amount, candidates in zip(("lexical", "structural", "random"), config.negative_counts, pools):
            available = _Without(candidates, used)
            picked = rng.sample(available, min(len(available), amount))
            shortage = amount - len(picked)
            if shortage and config.strict_negatives:
                raise ValueError(f"{query.paper_id}/{p.paper_id}: missing {shortage} {kind} negatives")
            for v in picked:
                sources[v].add(kind)
            used.update(picked)
            audit.append({"query_id": query.paper_id, "positive_id": p.paper_id, "type": kind,
                          "requested": amount, "actual": len(picked), "shortfall": shortage,
                          "negative_ids": [corpus.ids[i] for i in picked]})
    return dict(sources), audit
