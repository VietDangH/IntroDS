"""Offline checks for survey-based set metrics and matching."""

from itertools import product
import unittest

from comparison.metrics import score


class ScoreTests(unittest.TestCase):
    def test_overlap_unjudged_and_short_list(self):
        gold = {"a": ["x", "y", "z"], "b": ["x"], "c": ["w"]}
        self.assertEqual(
            score(["a", "b", "other"], gold, 5),
            {
                "hits": 2,
                "hit_rate": 2 / 5,
                "recall": 2 / 3,
                "paths": 3,
                "breadth": 3 / 4,
                "matched": 2,
                "spread": 2 / 4,
                "utility": 2 / 5,
                "unjudged": 1,
                "fill": 3 / 5,
                "support": 1 / 4,
            },
        )

    def test_one_paper_cannot_fill_two_directions(self):
        gold = {"a": ["u", "u", "v", "w"], "b": ["u"], "c": ["u"]}
        one = score(["a"], gold, 1)
        self.assertEqual((one["paths"], one["matched"], one["support"]), (3, 1, 0))
        all_three = score(list(gold), gold, 3)
        self.assertEqual(all_three["matched"], 2)
        self.assertEqual(all_three["support"], 1 / 3)
        self.assertEqual(all_three, score(list(reversed(gold)), gold, 3))

    def test_matching_against_exhaustive_assignments(self):
        paths = "xyz"
        choices = [[p for j, p in enumerate(paths) if mask & (1 << j)] for mask in range(1, 8)]
        for lists in product(choices, repeat=3):
            gold = dict(zip("abc", lists))
            # Each paper nominates a path. We can keep one nominee per
            # distinct path and drop any collisions to get a legal matching.
            expected = max(len(set(picks)) for picks in product(*lists))
            self.assertEqual(score(list(gold), gold, 3)["matched"], expected, gold)

    def test_empty_reference_and_empty_prediction(self):
        empty = score(["unlisted"], {}, 2)
        for key in ("recall", "breadth", "spread", "support"):
            self.assertIsNone(empty[key])
        self.assertEqual((empty["utility"], empty["unjudged"], empty["fill"]), (0, 1, 0.5))
        self.assertTrue(all(v == 0 for v in score([], {"p": ["x"]}, 3).values()))

    def test_invalid_input(self):
        for k in (0, -1, 1.0, True):
            with self.assertRaises(ValueError):
                score([], {}, k)
        for chosen in ("x", ["x", "x"], ["x", "y", "z"], [1], [" "]):
            with self.assertRaises(ValueError):
                score(chosen, {}, 2)
        for gold in ([], {"": ["x"]}, {"p": []}, {"p": "x"}, {"p": [""]}, {"p": [1]}):
            with self.assertRaises(ValueError):
                score([], gold, 1)


if __name__ == "__main__":
    unittest.main()
