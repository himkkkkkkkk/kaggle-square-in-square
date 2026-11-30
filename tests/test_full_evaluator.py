import math
import unittest
from unittest import mock

from full_evaluator import score_layouts


class FullEvaluatorTests(unittest.TestCase):
    def test_official_sum_and_missing_grid_penalty(self):
        with mock.patch("full_evaluator.PUZZLE_SIZES", (1, 2, 3)):
            report = score_layouts({
                "1": [[0, 0, 0]],
                "2": [[0, 0, 0], [1, 0, 0]],
            })
        expected = (2 / math.sqrt(2) - 1) + (2 / math.sqrt(3) - 1)
        self.assertAlmostEqual(report["total_score"], expected)
        self.assertEqual(report["valid_puzzles"], 2)
        self.assertEqual(report["puzzle_count"], 3)
        self.assertEqual(report["objective"], "official_sum_1_200")
        self.assertEqual(report["results"][2]["reason"], "missing")
        self.assertAlmostEqual(report["results"][2]["gap"], 2 / math.sqrt(3) - 1)

    def test_invalid_layout_receives_grid_penalty(self):
        with mock.patch("full_evaluator.PUZZLE_SIZES", (2,)):
            report = score_layouts({"2": [[0, 0, 0], [0, 0, 0]]})
        self.assertEqual(report["valid_puzzles"], 0)
        self.assertAlmostEqual(report["total_score"], 2 / math.sqrt(2) - 1)
        self.assertNotEqual(report["results"][0]["reason"], "missing")

    def test_n_outside_full_submission_is_rejected(self):
        with self.assertRaises(ValueError):
            score_layouts({"201": []})


if __name__ == "__main__":
    unittest.main()
