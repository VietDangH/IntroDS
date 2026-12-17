from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from literature_map.example import EXAMPLES, ExampleEncoder, workspace
from literature_map.index import Index, file_hash, offsets, prepare, tokens
from literature_map.report import render
from literature_map.search import Direction, Settings, compatible, search
from literature_map.validate import validate

TOPIC = "positional embeddings"
CFG = Settings(**json.loads((EXAMPLES / "settings.json").read_text()))


class MethodTests(TestCase):
    @classmethod
    def setUpClass(cls):
        root = cls.enterClassContext(workspace())
        enc = ExampleEncoder()
        prepare(EXAMPLES, root / "index", enc, batch_size=3)
        cls.db = cls.enterClassContext(Index(root / "index", enc))

    def run_map(self, **kwargs):
        return search(self.db, TOPIC, replace(CFG, **kwargs))

    def test_frozen_turns_and_exclusive_feedback(self):
        trace = self.run_map()["trace"]
        self.assertEqual(trace["initial"], list("abcd"))
        turns = trace["turns"]
        self.assertEqual([t["directed"][0] for t in turns], list("fei"))
        self.assertEqual([t["ordinary"][0] for t in turns], list("ghj"))
        self.assertEqual([t["gain"] for t in turns], [0, 1, 1])
        self.assertEqual([t["closed"] for t in turns], [True, False, False])
        self.assertEqual(turns[0]["votes"]["f"], [1, 2])
        self.assertEqual(turns[2]["feedback"], list("abe"))
        self.assertTrue(trace["budget_stop"])
        self.assertFalse(trace["exhausted"])

    def test_display_and_citations(self):
        v = self.run_map()
        a, b = v["directions"]
        self.assertEqual([a["label"], b["label"]], ["Rotary Scaling", "Relative Bias"])
        self.assertEqual(a["members"], list("abefi"))
        self.assertEqual(b["members"], list("cdf"))
        self.assertEqual([a["representative"], b["representative"]], ["a", "c"])
        self.assertAlmostEqual(a["typicality"], 0.7155931)
        self.assertAlmostEqual(b["typicality"], 0.6811862)
        self.assertEqual(v["shared"][0]["papers"], ["f"])
        self.assertAlmostEqual(v["shared"][0]["jaccard"], 1 / 7)
        self.assertEqual(v["unassigned"], {"g": "unsupported"})
        self.assertEqual(v["citations"], [list(x) for x in ("ab", "cd", "ea", "fa", "fc")])
        self.assertNotIn("Ω", json.dumps(v, ensure_ascii=False))
        self.assertFalse(v["papers"]["b"]["empty_references"])
        self.assertTrue(v["papers"]["d"]["empty_references"])

    def test_limits_preserve_visible_assignments(self):
        for limit in range(12):
            v = self.run_map(display=limit)
            self.assertEqual(len(v["papers"]), min(limit, 10))
            for g in v["directions"]:
                self.assertTrue(set(g["anchors"]) <= set(g["members"]))
                self.assertIn(g["representative"], g["members"])
                self.assertEqual(set(g["members"]), set(g["evidence"]))
                self.assertEqual(g["tentative"], len(g["members"]) == 2)
            self.assertEqual(v["trace"], self.run_map(display=None)["trace"])
        self.assertEqual(self.run_map(display=1)["unassigned"], {"a": "hidden_by_budget"})
        self.assertTrue(self.run_map(display=2)["directions"][0]["tentative"])

    def test_pages_overlap_charged_twice_inspected_once(self):
        v = self.run_map(budget=22, page=9, display=None)
        t = v["trace"]
        self.assertEqual((t["charged"], t["inspected"]), (22, 13))
        self.assertTrue(t["exhausted"] and t["budget_stop"])
        (first,) = t["turns"]
        self.assertEqual(set(first["ordinary"]), set(first["directed"]))
        self.assertEqual(first["gain"], 0)
        self.assertEqual(len(v["papers"]["e"]["origins"]), 2)

    def test_odd_budget_and_empty_screen(self):
        v = self.run_map(budget=5)
        self.assertEqual(v["trace"]["turns"], [dict(ordinary=["g"], cost=1)])
        self.assertEqual(len(v["trace"]["builds"]), 2)
        v = search(self.db, TOPIC, CFG, eligible_ids={"f", "Ω"})
        self.assertEqual(v["unassigned"], {"f": "unsupported"})
        v = search(self.db, TOPIC, CFG, eligible_ids=set())
        self.assertTrue(v["trace"]["exhausted"] and v["warnings"])
        self.assertFalse(v["papers"])
        self.assertEqual(v["trace"]["charged"], 0)

    def test_exact_path_and_boundaries(self):
        v = self.run_map(floor=1, budget=40, display=None)
        self.assertEqual(set(v["papers"]), set("abcdghjklm"))
        v = search(self.db, "scaling phase", replace(CFG, floor=1))
        self.assertFalse(v["papers"])  # a title followed by an abstract
        with patch.object(self.db.encoder, "query", return_value=np.zeros(16)):
            with self.assertRaises(ValueError):
                self.run_map()
        with self.assertRaises(ValueError):
            search(self.db, " – - ")

    def test_compatibility_requires_exclusive_anchors_and_strict_cutoff(self):
        a = Direction(1, "a b", (0, 1), 1, members={0, 1, 2})
        b = Direction(2, "c d", (1, 3), 1, members={1, 2, 3})
        self.assertFalse(compatible(a, b, 0.50))
        self.assertTrue(compatible(a, b, 0.51))
        b.members.add(0)
        self.assertFalse(compatible(a, b, 1))

    def test_config_and_safe_html(self):
        for key, value in (
            ("budget", 0),
            ("page", 1.5),
            ("carriers", 1),
            ("display", -1),
            ("peer", 0),
            ("floor", 2),
            ("duplicate", 1.01),
            ("frequency", 0),
        ):
            with self.assertRaises(ValueError):
                replace(CFG, **{key: value})
        v = self.run_map()
        v["topic"] = v["papers"]["a"]["title"] = '<script>alert("A&B")</script>'
        html = render(v)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_normalization_with_source_offsets(self):
        raw = "Straße e\u0301lan ﬃ３"
        spans = list(offsets(raw))
        self.assertEqual(tokens(raw), ["strasse", "élan", "ffi3"])
        self.assertEqual([raw[a:b] for _, a, b in spans], raw.split())
        self.assertEqual([t for t, _, _ in spans], tokens(raw))

    def test_fail_closed_on_bad_evidence_edges_or_charge(self):
        result = self.run_map()
        result["citations"].append(["a", "outside"])
        with self.assertRaisesRegex(ValueError, "references"):
            validate(result, self.db)
        result["citations"].pop()
        result["trace"]["turns"][0]["cost"] = 1
        with self.assertRaisesRegex(ValueError, "cost"):
            validate(result, self.db)
        result["trace"]["turns"][0]["cost"] = 2
        result["directions"][0]["evidence"]["a"]["peers"][0]["tokens"][0]["paper"]["end"] = 500
        with self.assertRaisesRegex(ValueError, "span"):
            validate(result, self.db)


class IndexTests(TestCase):
    def setUp(self):
        self.root = self.enterContext(workspace())
        self.path = self.root / "index"
        self.enc = ExampleEncoder()

    def test_exclusion_precedes_statistics_and_edges(self):
        original = [file_hash(p) for p in sorted(EXAMPLES.glob("*.jsonl"))]
        prepare(EXAMPLES, self.path, self.enc, exclude=["b", "m"])
        with Index(self.path, self.enc) as db:
            self.assertEqual(db.n, 11)
            self.assertNotIn("b", db.ids)
            self.assertNotIn("frequency", db.df)
            self.assertEqual(db.phrase_df("rotary scaling"), 1)
            self.assertEqual(db.paper(0)["refs"], [])
        self.assertEqual(original, [file_hash(p) for p in sorted(EXAMPLES.glob("*.jsonl"))])

    def test_resume_and_integrity(self):
        with patch.object(self.enc, "papers", side_effect=RuntimeError("interruption")):
            with self.assertRaises(RuntimeError):
                prepare(EXAMPLES, self.path, self.enc, batch_size=4)
        self.assertFalse((self.path / "manifest.json").exists())
        with self.assertRaises(ValueError):
            prepare(EXAMPLES, self.path, self.enc, resume=True, exclude=["a"])
        prepare(EXAMPLES, self.path, self.enc, batch_size=3, resume=True)
        with Index(self.path, self.enc) as db:
            self.assertEqual(search(db, TOPIC, CFG)["trace"]["charged"], 10)
        with self.assertRaises(ValueError):
            prepare(EXAMPLES, self.path, self.enc, resume=True)
        with patch.object(self.enc, "signature", {"revision": "different"}):
            with self.assertRaisesRegex(ValueError, "revision mismatch"):
                Index(self.path, self.enc)
        with (self.path / "papers.npy").open("ab") as f:
            f.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            Index(self.path, self.enc)

    def test_resume_skips_committed_batches_in_id_order(self):
        keys = [f"p{i:02}" for i in range(45)]
        with (self.root / "papers_final.jsonl").open("w") as docs, (
            self.root / "references_final.jsonl"
        ).open("w") as refs:
            for key in reversed(keys):
                print(json.dumps(dict(paperId=key, title="Document " + key)), file=docs)
                print(json.dumps(dict(paperId=key, references=[])), file=refs)
        calls = []

        def encode(rows):
            calls.extend(r["paperId"] for r in rows)
            return np.ones((len(rows), 16)), [True] * len(rows)

        def interrupt(done, n):
            self.assertEqual((done, n), (32, 45))
            raise RuntimeError("stopped after checkpoint")

        with patch.object(self.enc, "papers", side_effect=encode):
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                prepare(self.root, self.path, self.enc, batch_size=1, progress=interrupt)
            manifest = prepare(self.root, self.path, self.enc, batch_size=5, resume=True)
        self.assertEqual(calls, keys)
        self.assertEqual(manifest["truncated"], 45)

    def test_missing_vectors_are_lexical_only(self):
        def invalid(rows):
            return np.full((len(rows), 16), np.nan), [True] * len(rows)

        with patch.object(self.enc, "papers", side_effect=invalid):
            prepare(EXAMPLES, self.path, self.enc)
        with Index(self.path, self.enc) as db:
            v = search(db, TOPIC, CFG)
            self.assertEqual(v["trace"]["screened"], 10)
            self.assertTrue(v["directions"])
            self.assertIsNone(v["papers"]["a"]["cosine"])
            self.assertTrue(v["papers"]["a"]["truncated"])
            self.assertFalse(any("directed" in turn for turn in v["trace"]["turns"]))

    def test_invalid_sources_rejected(self):
        (self.root / "papers_final.jsonl").write_bytes(
            (EXAMPLES / "papers_final.jsonl").read_bytes()
        )
        refs = self.root / "references_final.jsonl"
        for i, data in enumerate(
            [
                "",
                '{"paperId":"x","references":[]}',
                '{"paperId":"a","references":["a"]}',
                '{"paperId":"a","references":["b","b"]}',
            ]
        ):
            refs.write_text(data)
            with self.assertRaises(ValueError):
                prepare(self.root, self.root / str(i), self.enc)
