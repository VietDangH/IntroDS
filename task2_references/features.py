"""Only pair feature extraction, with optional externally supplied annotations."""
import math
from time import perf_counter

import numpy as np

from .config import FEATURES
from .corpus import Snapshot
from .io import jsonl, tags
from .index import topk


class Annotations:
    """Optional c13/domain input. This module does not train any upstream task."""
    def __init__(self, path=None):
        self.rows = {}
        if path:
            for row in jsonl(path):
                key = (str(row["query_id"]), str(row["paper_id"]))
                if key in self.rows:
                    raise ValueError(f"Duplicate annotation: {key}")
                self.rows[key] = row

    def query_rows(self, query, snapshot, config):
        result = {}
        for key, row in self.rows.items():
            if key[0] != query.paper_id:
                continue
            required = {"as_of_year", "snapshot_fingerprint", "fit_until_year", "labels_until_year", "prediction_kind"}
            if not required <= row.keys():
                raise ValueError(f"Annotations need {sorted(required)}")
            if int(row["as_of_year"]) != query.year or row["snapshot_fingerprint"] != snapshot.fingerprint:
                raise ValueError("Annotation snapshot does not match the masked query graph")
            cutoff = min(query.year, config.train_end)
            if max(int(row["fit_until_year"]), int(row["labels_until_year"])) > cutoff:
                raise ValueError("Annotation uses future training data/labels")
            train = config.split(query.year) == "train"
            if row["prediction_kind"] != ("oof" if train else "heldout"):
                raise ValueError("Train annotations require OOF, validation/test require heldout")
            if train and str(row.get("fold_id")) not in {"0", "1", "2", "3", "4"}:
                raise ValueError("OOF annotations require fold_id 0..4")
            value = {"domains": tags(row.get("domain_tags"))}
            if row.get("seminal_probability") is not None:
                probability = float(row["seminal_probability"])
                if not 0 <= probability <= 1:
                    raise ValueError("seminal_probability must be in [0,1]")
                value["seminal_probability"] = probability
            result[key[1]] = value
        return result


class QueryContext:
    def __init__(self, corpus, index, query, config, annotations=None, draft_embeddings=None):
        self.corpus, self.index, self.query, self.config = corpus, index, query, config
        start = perf_counter()
        self.graph = Snapshot(corpus, query)
        self.snapshot_ms = 1000 * (perf_counter() - start)
        start = perf_counter()
        self.text = index.query(query, draft_embeddings)
        self.text_ids, self.lexical_top100, self.rrf = index.retrieve(self.text, self.graph.eligible, config)
        self.seeds = self.text_ids[:config.seed_k]
        self.anchors = self.text_ids[:config.anchor_k]
        self.seed_counts = np.zeros(len(corpus.ids), dtype=int)
        for seed in self.seeds:
            self.seed_counts[self.graph.refs(seed)] += 1
        self.seed_ppr = self.graph.ppr(self.seeds, np.ones(len(self.seeds)), config)
        available = self.graph.allowed & ((self.seed_counts >= config.min_shared_seeds) | (self.seed_ppr > 1e-12))
        available[self.text_ids] = False
        graph_ids = np.flatnonzero(available)
        order = np.lexsort((graph_ids, -self.seed_counts[graph_ids], -self.seed_ppr[graph_ids],
                            -(self.seed_counts[graph_ids] >= config.min_shared_seeds).astype(int)))
        self.graph_ids = graph_ids[order[:config.graph_k]].tolist()
        self.candidates = self.text_ids + self.graph_ids
        self.stage1_ms = 1000 * (perf_counter() - start)
        self.anchor_ppr = self.graph.ppr(self.anchors, np.ones(len(self.anchors)), config)
        self.citerank = self.graph.citerank(config)
        self.annotations = (annotations or Annotations()).query_rows(query, self.graph, config)
        self.query_domains = set(self.annotations.get(query.paper_id, {}).get("domains", []))
        self.domain_source = "annotation" if self.query_domains else "anchor_keywords"
        if not self.query_domains:
            votes = {}
            for anchor in self.anchors:
                weight = max(0, float(self.text.vector_scores[anchor]))
                for domain in self.domains(anchor):
                    votes[domain] = votes.get(domain, 0) + weight
            if votes:
                maximum = max(votes.values())
                self.query_domains = {d for d, weight in votes.items() if weight > 0 and weight >= maximum * 0.5}

    def domains(self, candidate):
        return set(self.annotations.get(self.corpus.ids[candidate], {}).get("domains") or
                   self.corpus.papers[candidate].keywords)

    def features(self, candidate):
        if not self.graph.allowed[candidate]:
            raise ValueError("Candidate is query itself or is from the future")
        paper = self.corpus.papers[candidate]
        supporting = [a for a in self.anchors if candidate in self.graph.refs(a)]
        if self.index.full is None:
            c4 = c5 = c6 = float("nan")
        else:
            c4 = float(self.index.full[candidate] @ self.text.full)
            c5 = float(self.index.method[candidate] @ self.text.problem)
            c6 = float(self.index.method[candidate] @ self.text.method)
        terms = self.index.full_lexical.terms(self.index.full_lexical.tfidf[candidate])
        a, b = self.query_domains, self.domains(candidate)
        jac = len(a & b) / len(a | b) if a | b else 0.0
        same_venue = bool(self.query.venue and paper.venue and self.query.venue.casefold() == paper.venue.casefold())
        seminal = self.annotations.get(paper.paper_id, {}).get("seminal_probability", float("nan"))
        gap = self.query.year - paper.year
        values = [
            float(self.text.bm25_feature[candidate]), float(self.text.tfidf_scores[candidate]),
            float(self.index.lsa[candidate] @ self.text.lsa), c4, c5, c6,
            len(self.text.terms & terms) / 15.0,
            sum(max(0.0, float(self.text.vector_scores[a])) for a in supporting),
            sum(1 / math.log1p(self.graph.out_degree[a]) for a in supporting),
            float(self.anchor_ppr[candidate]),
            float(np.mean([self.graph.common_citers(candidate, a) for a in self.anchors])) if self.anchors else 0.0,
            math.log(1e-8 + float(self.citerank[candidate])), float(seminal),
            float(self.graph.velocity[candidate]), math.log1p(gap), jac + 0.5 * same_venue, float(gap * gap),
        ]
        return dict(zip(FEATURES, values))
