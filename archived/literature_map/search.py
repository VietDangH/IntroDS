"""A single query's search state. All internal document positions follow sorted core IDs."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations
from math import log, log1p, sqrt

import numpy as np

from .index import offsets, phrases, tokens


@dataclass(frozen=True)
class Settings:
    # Provisional operating point, not selected on survey judgments.
    budget: int = 200
    initial: int = 40
    page: int = 10
    display: int | None = None
    shortlist: int = 48
    carriers: int = 8
    capacity: int = 32
    floor: float = 0.8
    frequency: float = 0.25
    peer: float = 0.10
    duplicate: float = 0.80

    def __post_init__(self):
        for name in ("budget", "initial", "page", "shortlist", "carriers", "capacity", "display"):
            value = getattr(self, name)
            if name == "display" and value is None:
                continue
            if type(value) is not int or value < {"carriers": 2, "display": 0}.get(name, 1):
                raise ValueError(f"Invalid {name}")
        if any(
            type(v) not in (int, float)
            for v in (self.floor, self.frequency, self.peer, self.duplicate)
        ):
            raise ValueError("Thresholds must be numeric")
        if not (
            -1 <= self.floor <= 1
            and 0 < self.frequency <= 1
            and 0 < self.peer <= 1
            and 0 < self.duplicate <= 1
        ):
            raise ValueError("Invalid threshold")


@dataclass
class Direction:
    number: int
    phrase: str
    anchors: tuple
    enrichment: float
    scores: dict = field(default_factory=dict)
    members: set = field(default_factory=set)
    turns: int = 0
    closed: bool = False


def jaccard(a, b):
    return len(a & b) / len(a | b)


def compatible(a, b, delta):
    return (
        bool(set(a.anchors) - b.members)
        and bool(set(b.anchors) - a.members)
        and jaccard(a.members, b.members) < delta
    )


def search(index, topic, settings=Settings(), *, eligible_ids=None):
    return _Search(index, topic, settings, eligible_ids).run()


class _Search:
    def __init__(self, index, topic, settings, eligible):
        self.db, self.q, self.cfg = index, topic, settings
        self.qtokens = tokens(topic)
        if not self.qtokens:
            raise ValueError("Enter a nonempty topic containing letters or numbers")
        self.ids = index.ids
        self.pool = set()
        self.history = []
        self.builds = []
        self.registry = {}
        self.failed = {}
        self.origins = defaultdict(list)
        self.words = {}
        self.title_phrases = {}
        self.continue_order(eligible)

    def continue_order(self, eligible):
        db = self.db
        q = np.asarray(db.encoder.query(self.q), dtype=np.float32)
        length = np.linalg.norm(q)
        if not np.isfinite(length) or not length:
            raise ValueError("Invalid query vector")
        self.cos = db.matrix @ (q / length)
        self.valid = db.valid
        self.lex = np.zeros(db.n)
        common = None
        for t in sorted(set(self.qtokens)):
            pos, tf = db.postings(t)
            idf = log1p((db.n - len(pos) + 0.5) / (len(pos) + 0.5))
            self.lex[pos] += idf * 2.2 * tf / (tf + 1.2 * (0.25 + 0.75 * db.lengths[pos] / db.avg))
            common = set(map(int, pos)) if common is None else common.intersection(map(int, pos))
        allowed = np.ones(db.n, dtype=bool)
        if eligible is not None:
            keys = set(eligible)
            allowed = np.asarray([key in keys for key in db.ids])
        self.eligible = int(allowed.sum())
        screen = allowed & self.valid & (self.cos >= self.cfg.floor)
        literal = " " + " ".join(self.qtokens) + " "
        for i in sorted(common):
            if allowed[i] and not screen[i]:
                doc = db.paper(i)
                screen[i] = any(
                    literal in " " + " ".join(tokens(doc[k])) + " " for k in ("title", "abstract")
                )
        self.rrf = np.zeros(db.n)
        for scores, mask in ((self.cos, self.valid), (self.lex, self.lex > 0)):
            positions = np.flatnonzero(screen & mask)
            positions = positions[np.argsort(-scores[positions], kind="stable")]
            self.rrf[positions] += 1.0 / (61 + np.arange(len(positions)))
        pos = np.flatnonzero(screen)
        self.order = pos[np.argsort(-self.rrf[pos], kind="stable")].tolist()
        self.rank = {i: r for r, i in enumerate(self.order, 1)}

    def allowed_token(self, t):
        return self.db.df[t] <= self.cfg.frequency * self.db.n

    def inspect(self, page, origin):
        for i in page:
            self.origins[i].append(origin)
            if i in self.pool:
                continue
            doc = self.db.paper(i)
            title = tokens(doc["title"])
            terms = set(title + tokens(doc["abstract"])) - set(self.qtokens)
            self.words[i] = {t for t in terms if self.allowed_token(t)}
            self.title_phrases[i] = set(phrases(title))
            self.pool.add(i)

    def peer(self, p, i, j):
        a = self.words[i].difference(p.split())
        b = self.words[j].difference(p.split())
        n = len(a & b)
        return n / sqrt(len(a) * len(b)) if n >= 2 else 0.0

    def support(self, g, i):
        return min(self.peer(g.phrase, i, j) for j in g.anchors if j != i)

    def refresh(self, g):
        for i in self.pool.difference(g.scores):
            g.scores[i] = self.support(g, i)
            if g.scores[i] >= self.cfg.peer:
                g.members.add(i)

    def propose(self):
        carriers = defaultdict(list)
        for i in sorted(self.pool, key=self.rank.get):
            for p in self.title_phrases[i]:
                if p not in self.registry:
                    carriers[p].append(i)
        proposals = []
        query_terms = set(self.qtokens)
        for p, ids in carriers.items():
            parts = p.split()
            first = tuple(ids[: self.cfg.carriers])
            if (
                len(ids) < 2
                or set(parts) <= query_terms
                or first == self.failed.get(p)
                or not self.allowed_token(parts[0])
                or not self.allowed_token(parts[-1])
            ):
                continue
            lift = (
                (len(ids) + 1)
                * (self.db.n + 2)
                / ((len(self.pool) + 2) * (self.db.phrase_df(p) + 1))
            )
            if lift > 1:
                proposals.append((-log1p(len(ids)) * log(lift), -len(parts), p, first))
        for neg, _, p, ids in sorted(proposals)[: self.cfg.shortlist]:
            pairs = (
                (-self.peer(p, a, b), max(self.rank[a], self.rank[b]), tuple(sorted((a, b))))
                for a, b in combinations(ids, 2)
            )
            weak, _, ab = min(pairs)
            if -weak < self.cfg.peer:
                self.failed[p] = ids
                continue
            yield Direction(len(self.registry) + 1, p, tuple(sorted(ab, key=self.rank.get)), -neg)

    def build(self):
        kept = []
        suppressed = []

        def admit(g):
            self.refresh(g)
            conflict = next((h for h in kept if not compatible(g, h, self.cfg.duplicate)), None)
            if conflict:
                suppressed.append({"phrase": g.phrase, "conflict": conflict.number})
                return False
            kept.append(g)
            return True

        for g in self.registry.values():
            admit(g)
        if len(self.registry) < self.cfg.capacity:
            for g in self.propose():
                if admit(g):
                    self.registry[g.phrase] = g
                    if len(self.registry) == self.cfg.capacity:
                        break
        self.builds.append(
            dict(inspected=len(self.pool), retained=[g.number for g in kept], conflicts=suppressed)
        )
        return kept

    def test(self, g, groups, unseen, a):
        others = set().union(*(h.members for h in groups if h is not g))
        seeds = sorted(i for i in set(g.anchors) | (g.members - others) if self.valid[i])
        centroid = self.db.matrix[seeds].mean(axis=0)
        score = (self.cos + self.db.matrix @ centroid) * 0.5
        valid = np.array(sorted(i for i in unseen if self.valid[i]), dtype=int)
        directed = valid[np.argsort(-score[valid], kind="stable")[:a]].tolist()
        if len(directed) < a:
            directed += [i for i in unseen if not self.valid[i]][: a - len(directed)]
        ordinary = unseen[:a]
        # Both pages use the same unseen pool and the same predicates, including closed rivals.
        self.inspect(directed, f"direction {g.number}")
        self.inspect(ordinary, "topic")
        votes = {}
        for i in sorted(set(directed) | set(ordinary)):
            votes[self.ids[i]] = [h.number for h in groups if self.support(h, i) >= self.cfg.peer]
        hits = lambda page: sum(votes[self.ids[i]] == [g.number] for i in page)
        gain = (hits(directed) - hits(ordinary)) / a
        g.turns += 1
        g.closed = gain <= 0
        return dict(
            direction=g.number,
            feedback=self.keys(seeds),
            ordinary=self.keys(ordinary),
            predicates=[h.number for h in groups],
            overlap=self.keys(sorted(set(directed) & set(ordinary))),
            directed=self.keys(directed),
            votes=votes,
            gain=gain,
            closed=g.closed,
            cost=2 * a,
        )

    def keys(self, positions):
        return [self.ids[i] for i in positions]

    def run(self):
        cfg = self.cfg
        initial = self.order[: min(cfg.initial, cfg.budget)]
        self.inspect(initial, "initial")
        left = cfg.budget - len(initial)
        groups = self.build()
        while left and len(self.pool) < len(self.order):
            unseen = [i for i in self.order if i not in self.pool]
            active = [g for g in groups if not g.closed and any(self.valid[i] for i in g.anchors)]
            if not active or left == 1:
                page = unseen[: min(left, cfg.page)]
                self.inspect(page, "topic")
                turn = dict(ordinary=self.keys(page), cost=len(page))
            else:
                g = min(active, key=lambda g: (g.turns, len(g.members), g.number))
                turn = self.test(g, groups, unseen, min(cfg.page, left // 2, len(unseen)))
            self.history.append(turn)
            left -= turn["cost"]
            groups = self.build()
        result = self.display(groups)
        result["trace"] = dict(
            initial=self.keys(initial),
            eligible=self.eligible,
            screened=len(self.order),
            empty=not self.order,
            vector_scans=1 + sum("directed" in t for t in self.history),
            inspected=len(self.pool),
            charged=cfg.budget - left,
            exhausted=len(self.pool) == len(self.order),
            budget_stop=not left,
            turns=self.history,
            builds=self.builds,
            registry=[
                dict(
                    id=g.number,
                    phrase=g.phrase,
                    anchors=self.keys(g.anchors),
                    closed=g.closed,
                    turns=g.turns,
                )
                for g in self.registry.values()
            ],
        )
        from .validate import validate

        validate(result, self.db)
        return result

    def select(self, groups):
        limit = len(self.pool) if self.cfg.display is None else self.cfg.display
        chosen = {}
        visible = []
        priority = lambda g: (len(g.members) == 2, max(self.rank[i] for i in g.anchors), g.number)
        for g in sorted(groups, key=priority):
            if len(set(chosen).union(g.anchors)) <= limit:
                chosen.update(dict.fromkeys(g.anchors))
                visible.append(g)
        queues = [
            iter(sorted(g.members, key=lambda i: (-g.scores[i], self.rank[i]))) for g in visible
        ]
        while len(chosen) < limit:
            before = len(chosen)
            for queue in queues:
                pick = next((i for i in queue if i not in chosen), None)
                if pick is not None:
                    chosen[pick] = None
                if len(chosen) == limit:
                    break
            if len(chosen) == before:
                break
        for i in sorted(self.pool, key=self.rank.get):
            if len(chosen) == limit:
                break
            chosen[i] = None
        return list(chosen), visible

    def label(self, g):
        key = g.anchors[0]
        title = self.db.paper(key)["title"]
        spans = list(offsets(title))
        parts = g.phrase.split()
        for j in range(len(spans) - len(parts) + 1):
            segment = spans[j : j + len(parts)]
            if [s[0] for s in segment] == parts:
                lo, hi = segment[0][1], segment[-1][2]
                return title[lo:hi], dict(id=self.ids[key], field="title", start=lo, end=hi)
        raise ValueError("Unverifiable direction label")

    def display(self, groups):
        selected, visible = self.select(groups)
        selected_ids = set(self.keys(selected))
        papers = {}
        positions = {}
        edges = []
        for i in selected:
            if i not in self.pool or i not in self.rank:
                raise ValueError("Ineligible output ID")
            row = self.db.paper(i).copy()
            key = self.ids[i]
            refs = row.pop("refs")
            edges.extend([key, j] for j in refs if j in selected_ids)
            span = {}
            for field_name in ("title", "abstract"):
                for word, lo, hi in offsets(row[field_name]):
                    span.setdefault(word, dict(field=field_name, start=lo, end=hi))
            positions[i] = span
            papers[key] = dict(
                row,
                origins=self.origins[i],
                topic_rank=self.rank[i],
                cosine=float(self.cos[i]) if self.valid[i] else None,
                bm25=float(self.lex[i]),
                fusion=float(self.rrf[i]),
                groups=[],
            )

        result = []
        for g in visible:
            members = [i for i in selected if i in g.members]
            if not set(g.anchors).issubset(members):
                raise ValueError("Missing visible anchors")
            quality = {
                i: sum(self.peer(g.phrase, i, j) for j in members if j != i) / (len(members) - 1)
                for i in members
            }
            rep = min(members, key=lambda i: (-quality[i], self.rank[i]))
            evidence = {}
            for i in members:
                papers[self.ids[i]]["groups"].append(g.number)
                checks = []
                for j in g.anchors:
                    if j == i:
                        continue
                    common = sorted((self.words[i] & self.words[j]).difference(g.phrase.split()))
                    if len(common) < 2 or self.peer(g.phrase, i, j) < self.cfg.peer:
                        raise ValueError("Unsupported membership")
                    checks.append(
                        dict(
                            anchor=self.ids[j],
                            score=self.peer(g.phrase, i, j),
                            tokens=[
                                dict(term=w, paper=positions[i][w], anchor=positions[j][w])
                                for w in common
                            ],
                        )
                    )
                evidence[self.ids[i]] = dict(score=g.scores[i], peers=checks)
            label, source = self.label(g)
            result.append(
                dict(
                    id=g.number,
                    label=label,
                    label_source=source,
                    anchors=self.keys(g.anchors),
                    members=self.keys(members),
                    total=len(g.members),
                    tentative=len(members) == 2,
                    representative=self.ids[rep],
                    typicality=quality[rep],
                    evidence=evidence,
                    turns=g.turns,
                    closed=g.closed,
                    enrichment=g.enrichment,
                )
            )
        shared = []
        for a, b in combinations(visible, 2):
            first, second = a.members.intersection(selected), b.members.intersection(selected)
            if first & second:
                jac = jaccard(first, second)
                shared.append(
                    dict(
                        groups=[a.number, b.number],
                        papers=self.keys(sorted(first & second)),
                        jaccard=jac,
                        duplicate_warning=jac >= self.cfg.duplicate,
                    )
                )
        unassigned = {
            self.ids[i]: (
                "hidden_by_budget" if any(i in g.members for g in groups) else "unsupported"
            )
            for i in selected
            if not papers[self.ids[i]]["groups"]
        }
        warnings = []
        if not self.order:
            warnings.append("No eligible matches passed the topic screen.")
        elif not result:
            warnings.append("No supported directions fit the display.")
        if self.order and len(self.order) == self.eligible:
            warnings.append(
                "All eligible papers passed the topic screen. Check topic specificity and the semantic floor."
            )
        if self.pool and len(self.pool) == self.db.n:
            warnings.append(
                "Every indexed paper was inspected. Additional title phrases cannot be enriched against this same pool."
            )
        if len(self.registry) == self.cfg.capacity:
            warnings.append("Direction registry reached its configured limit.")
        if len(selected) < len(self.pool):
            warnings.append("The display limit hides some inspected papers.")
        return dict(
            topic=self.q,
            settings=asdict(self.cfg),
            papers=papers,
            directions=result,
            unassigned=unassigned,
            shared=shared,
            citations=edges,
            warnings=warnings,
        )
