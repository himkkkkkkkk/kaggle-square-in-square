import tempfile
import unittest
from pathlib import Path

from contrastive_evolution.agent import ContrastiveAgent, parse_json_object
from contrastive_evolution.cases import CaseStore
from contrastive_evolution.run import parse_sizes
from contrastive_evolution.runner import ContrastiveRunner


class CaseStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = CaseStore(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, name, positive=None, failure="valid_no_improvement"):
        return self.store.add_case(
            parent_id="parent", role="default", n_set=[51], positive_kind=positive,
            failure=None if positive else failure, status="accepted" if positive else "rejected",
            score_delta=0.1 if positive else 0.0, hypothesis=name,
        )

    def test_retrieves_one_positive_and_four_diverse_negatives(self):
        self.add("positive", positive="global_improvement")
        for i, failure in enumerate(["timeout", "geometry_invalid", "valid_no_improvement", "compile_error", "zero_valid"]):
            self.add(f"negative-{i}", failure=failure)
        packet = self.store.retrieve("parent", [51], "default")
        self.assertIsNotNone(packet["positive"])
        self.assertEqual(len(packet["negatives"]), 4)
        self.assertEqual(len({x["failure"] for x in packet["negatives"]}), 4)

    def test_positive_is_not_replaced_by_novelty_without_evidence(self):
        self.add("negative", failure="silent_noop")
        packet = self.store.retrieve("parent", [51], "default")
        self.assertIsNone(packet["positive"])
        self.assertEqual(len(packet["negatives"]), 1)

    def test_lesson_confidence_and_contradiction_come_from_outcomes(self):
        lesson = self.store.record_lesson({"lesson": {
            "statement": "test rule", "scope": "test", "polarity": "positive"
        }}, "case-a")
        self.store.update_lesson_outcome(lesson["lesson_id"], True, "case-b")
        self.assertEqual(self.store.lessons[0]["status"], "supported")
        self.store.update_lesson_outcome(lesson["lesson_id"], False, "case-c")
        self.store.update_lesson_outcome(lesson["lesson_id"], False, "case-d")
        self.store.update_lesson_outcome(lesson["lesson_id"], False, "case-e")
        self.assertEqual(self.store.lessons[0]["status"], "contradicted")
        self.assertEqual(self.store.reliable_lessons(), [])


class AgentTests(unittest.TestCase):
    def test_mock_returns_unchanged_parent_and_testable_hypothesis(self):
        agent = ContrastiveAgent("mock", mock=True)
        generated = agent.generate("x = 1\n", {"results": []}, "default", {"negatives": []}, [], "contract")
        self.assertEqual(generated.source, "x = 1\n")
        self.assertIn("falsification_test", generated.analysis)

    def test_invalid_json_falls_back_without_silencing_content(self):
        value = parse_json_object("not json", {"approve": True})
        self.assertTrue(value["approve"])
        self.assertIn("not json", value["raw_response"])

    def test_partial_report_ignores_unevaluated_n_in_credit(self):
        previous = {"results": [{"n": 19, "gap": 0.2}, {"n": 51, "gap": 0.1}]}
        current = {"evaluated_n": [19], "results": [{"n": 19, "gap": 0.1}, {"n": 51, "gap": 9.0}]}
        self.assertEqual(ContrastiveRunner._per_n_gain(previous, current), {"19": 0.1})

    def test_size_parser(self):
        self.assertEqual(parse_sizes("51,19,51", False), [19, 51])
        self.assertEqual(len(parse_sizes("", True)), 200)
        with self.assertRaises(ValueError):
            parse_sizes("0", False)


if __name__ == "__main__":
    unittest.main()
