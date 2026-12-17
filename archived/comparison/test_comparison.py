"""Offline invariants for the survey protocol and set selectors."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OldMethod"))

import numpy as np
from comparison import recommend
from comparison.legacy import Legacy
from comparison.prepare import divide, project, query
from comparison.recommend import greedy, memberships, predict
from literature_map.example import EXAMPLES, ExampleEncoder, workspace
from literature_map.index import Index, prepare
from literature_map.search import Settings, search


class Comparison(unittest.TestCase):
    def test_bridge_credit_and_coverage(self):
        group = SimpleNamespace(members={0, 1}, scores={0: 0.8, 1: 0.4})
        other = SimpleNamespace(members={0, 2}, scores={0: 0.7, 2: 0.7})
        mat = memberships([0, 1, 2, 3], [group, other])
        np.testing.assert_allclose(mat, [[0.5, 0.5], [0.5, 0], [0, 1], [0, 0]])
        self.assertTrue((mat.sum(axis=1) <= 1).all())
        ordered = greedy(list("abcd"), np.array([0.11, 0.10, 0.10, 0.05]), 3, mat, 0.2)
        self.assertEqual(ordered, [0, 1, 2])

    def test_facility_exact_greedy(self):
        ids = list("cab")
        sim = np.array([[1, 0.5, 0.1], [0.5, 1, 0.4], [0.1, 0.4, 1]])
        demand = np.array([0.5, 0.4, 0.1])
        r = np.array([0.6, 0.7, 0.4])

        def objective(items):
            return r[items].sum() + 5 * demand @ sim[:, items].max(axis=1)

        selected = []
        for i in greedy(ids, r, 3, facility=sim, demand=demand):
            self.assertEqual(
                i,
                min(
                    (j for j in range(3) if j not in selected),
                    key=lambda j: (-objective(selected + [j]), ids[j]),
                ),
            )
            selected.append(i)
        self.assertEqual(greedy(ids, np.ones(3), 4), [1, 2, 0])

    def test_labels_and_family_isolation(self):
        s = dict(
            papers_index={"x": 0, "y": 1},
            papers={"0": {"paperId": "x"}, "1": {"paperId": "y"}},
            taxo_tree={"a": {"x": {}}, "b": {"x": {}, "y": {}}},
        )
        paths, n = project(s)
        self.assertEqual((n, len(paths["x"]), len(paths["y"])), (2, 2, 1))
        self.assertEqual(query("A Survey of Transformers"), "Transformers")
        rec = {
            str(i): dict(title=title, query=query(title), gold={})
            for i, title in enumerate(
                ["A Survey of Graph Neural Networks", "Graph Neural Networks: A Survey", "Other"]
            )
        }
        divide(rec)
        self.assertEqual(rec["0"]["family"], rec["1"]["family"])
        self.assertEqual(rec["1"]["split"], "dev")
        self.assertNotEqual(rec["0"]["family"], rec["2"]["family"])

    def test_comparison_preserves_native_selection(self):
        cfg = Settings(**json.loads((EXAMPLES / "settings.json").read_text()))
        topic = "positional embeddings"
        with workspace() as dest:
            encoder = ExampleEncoder()
            prepare(EXAMPLES, dest / "db", encoder)
            with Index(dest / "db", encoder) as db:
                legacy = Legacy(db, EXAMPLES / "references_final.jsonl", set())
                with patch.object(recommend, "SETTINGS", replace(cfg, display=15)):
                    picks, screen, _ = predict(db, legacy, topic, "E1")
                    self.assertEqual(screen["positive"], 2)
                    for k, d in picks.items():
                        exact = list(search(db, topic, replace(cfg, display=k))["papers"])
                        self.assertEqual([db.ids[i] for i in d["Current"]], exact)
                        self.assertEqual(d["E1"], d["OldFinal"])
                        self.assertEqual(d["PairedE1"], d["PairedOld"])
                        for key in ("Combined", "NoGraph", "NoCoverage", "Current"):
                            self.assertTrue({db.ids[i] for i in d[key]} <= set(screen["paired"]))
                        for key in ("FixedCombined", "FixedCurrent", "OldFinal"):
                            self.assertTrue({db.ids[i] for i in d[key]} <= set(screen["ordinary"]))
                with patch.object(recommend, "SETTINGS", replace(cfg, display=15, floor=1.0)):
                    picks, screen, _ = predict(db, legacy, "unmatched token", "Light")
                    self.assertFalse(picks[15]["Current"])
                    self.assertEqual(picks[15]["Combined"], [])
                    self.assertEqual(picks[15]["OldFinal"], [])
                    self.assertGreater(len(picks[15]["Hybrid"]), 0)
