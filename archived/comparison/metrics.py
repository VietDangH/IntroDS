"""Set-level agreement with a survey's eligible, directly placed core papers."""

from collections import Counter, deque


def _matching_size(adjacency):
    """Maximum cardinality with capacity one on both papers and paths.

    Search for an alternating path from each new paper. Backtracking along
    the path lets an earlier paper switch directions to make room for it.
    """
    owner = {}  # path -> paper
    assigned = {}  # paper -> path
    for start in adjacency:
        queue = deque([start])
        previous = {}
        while queue:
            paper = queue.popleft()
            for path in adjacency[paper]:
                if path in previous:
                    continue
                previous[path] = paper
                if path in owner:
                    queue.append(owner[path])
                    continue
                while path is not None:
                    paper = previous[path]
                    owner[path] = paper
                    path, assigned[paper] = assigned.get(paper), path
                break
            else:
                continue
            break
    return len(owner)


def _valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def score(chosen, gold, k):
    """Score up to k unique core IDs against paper -> direct path IDs.

    The caller supplies the eligible reference view and enforces membership
    in the core corpus. An absent ID is unjudged. Repeated placements of the
    same paper on the same path count once. Order never affects the scores.
    Fractions conditional on a reference set are undefined for an empty view.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(chosen, list) or not all(map(_valid_id, chosen)):
        raise ValueError("chosen must be a list of nonblank paper IDs")
    if len(chosen) > k or len(set(chosen)) != len(chosen):
        raise ValueError("chosen must contain at most k distinct papers")
    if not isinstance(gold, dict):
        raise ValueError("gold must map paper IDs to lists of direct path IDs")

    eligible_paths = set()
    placed = {}
    selected = set(chosen)
    for paper, paths in gold.items():
        if not _valid_id(paper):
            raise ValueError("Invalid gold paper ID")
        if not isinstance(paths, list) or not paths or not all(map(_valid_id, paths)):
            raise ValueError("A gold paper must have a nonempty list of valid path IDs")
        eligible_paths.update(paths)
        if paper in selected:
            placed[paper] = set(paths)

    counts = Counter(path for paths in placed.values() for path in paths)
    hits = len(placed)
    n_paths = len(eligible_paths)
    matched = _matching_size(placed)
    supported = sum(n >= 2 for n in counts.values())
    return {
        "hits": hits,
        "hit_rate": hits / k,
        "recall": hits / len(gold) if gold else None,
        "paths": len(counts),
        "breadth": len(counts) / n_paths if n_paths else None,
        "matched": matched,
        "spread": matched / n_paths if n_paths else None,
        "utility": matched / k,
        "unjudged": len(chosen) - hits,
        "fill": len(chosen) / k,
        "support": supported / n_paths if n_paths else None,
    }
