"""Small offline integration run. Fitted text vectors here are only a test double for MiniLM."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

from e6.final import recommend
from e6.index import Recommender
from e6.prepare import degrees, lexical_index, load_papers
from f3.pipeline import run_pipeline
from f4.config import Config
from f4.dataset import draft_candidates
from f4.index import build_index
from f4.prepare import prepare
from f4.rerank import rank_draft
from .audit import audit
from .sample import build_sample


class DemoIndex:
    """Exercise the actual topic search with an in-memory 384-column hash projection."""
    postings = Recommender.postings

    def __init__(self, raw, folder):
        papers = load_papers(raw)
        path = folder / "demo.sqlite"
        lexical_index(path, papers)
        self.db = sqlite3.connect(path)
        self.ids, lengths = zip(*self.db.execute("SELECT id,length FROM docs ORDER BY id"))
        self.lengths = np.array(lengths)
        self.avg = self.lengths.mean()
        self.incoming = degrees(raw, papers)
        self.encoder = HashingVectorizer(n_features=384, alternate_sign=False)
        self.x = self.encoder.transform([t + " " + a for t, a, _ in papers.values()]).toarray()

    def close(self):
        self.db.close()


def run():
    with TemporaryDirectory() as td, threadpool_limits(limits=2):
        root = Path(td)
        raw = build_sample(root)
        checks = audit(raw)
        table, _ = run_pipeline(["--papers", str(raw / "papers_final.jsonl"),
                                 "--refs", str(raw / "references_final.jsonl"),
                                 "--outside", str(raw / "outside_papers.jsonl"),
                                 "--out_dir", str(root / "foundation"), "--embed_backend", "tfidf",
                                 "--k", "4", "--min_cluster", "2", "--min_cohort", "3"])
        top = table.dropna(subset=["S_seminal"]).nlargest(3, "S_seminal")
        prep, ix, out = [root / name for name in ("prepared", "index", "candidates")]
        prepare(raw, prep, Config(svd_dim=16), include_outside=False)
        build_index(prep, ix)
        topic = "Vision Transformer"
        draft = root / "draft.json"
        draft.write_text(json.dumps({"paperId": "unpublished", "title": topic,
                                     "abstract": "Image patch representation and attention",
                                     "year": 2023}), encoding="utf8")
        draft_candidates(prep, ix, draft, out)
        choices = rank_draft(out / "candidate_features.csv", limit=3)
        with closing(DemoIndex(raw, root)) as db:
            query = db.encoder.transform([topic]).toarray()[0]
            recommendations = recommend(db, topic, query, k=3)
        return {"corpus": "synthetic", "papers": checks["core"], "edges": checks["edges"],
                "foundation": top["paperId"].tolist(),
                "draft_anchor_baseline": [p["paperId"] for p in choices],
                "topic_hash_vector_demo": [p["paperId"] for p in recommendations]}
