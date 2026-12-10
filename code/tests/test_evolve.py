from collections import Counter
import io
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import evolve
import full_evaluator

from evolve import (
    OFFSPRING_ROLES,
    extract_source,
    improved_sizes,
    compact_history,
    prune_population,
    request_source,
    sample_offspring_roles,
    screening_sizes,
    subset_score,
    summarize_runtime_stats,
    select_parents,
    select_target_references,
    source_distance,
    summary,
    validate_no_embedded_target,
    validate_source,
)


class EvolveTests(unittest.TestCase):
    def test_extracts_complete_source_from_markdown(self):
        self.assertEqual(extract_source("```python\nprint('ok')\n```"), "print('ok')\n")
        self.assertEqual(extract_source("print('ok')"), "print('ok')\n")

    def test_source_validation_only_checks_syntax(self):
        validate_source("pass\n" * 1000)
        with self.assertRaises(SyntaxError):
            validate_source("not valid python")

    def test_improved_sizes_requires_strict_valid_improvement(self):
        previous = {"results": [
            {"n": 5, "valid": True, "side_length": 3.0, "gap": 0.1},
            {"n": 10, "valid": True, "side_length": 4.0, "gap": 0.2},
        ]}
        candidate = {"results": [
            {"n": 5, "valid": True, "side_length": 2.9, "gap": 0.05},
            {"n": 10, "valid": True, "side_length": 4.0, "gap": 0.2},
        ]}
        self.assertEqual(improved_sizes(previous, candidate), {5})

    def test_target_references_expose_full_layouts_and_rotate(self):
        aim = {
            "5": {"s": 2.5, "sq": [[0.1, 0.2, 0.3]] * 5},
            "10": {"s": 3.0, "sq": [[0.4, 0.5, 0.6]] * 10},
            "11": {"s": 3.0, "sq": [[0.7, 0.8, 0.9]] * 11},
        }
        report = {"results": [
            {"n": 5, "side_length": 3.0, "gap": 0.2},
            {"n": 10, "side_length": 3.3, "gap": 0.1},
            {"n": 11, "side_length": 3.3, "gap": 0.05},
        ]}
        first = select_target_references(report, [], limit=2, aim=aim, generation=1, role_index=1)
        second = select_target_references(report, [], limit=2, aim=aim, generation=2, role_index=1)
        self.assertEqual(first[0]["n"], 5)
        self.assertEqual(first[1]["n"], 10)
        self.assertEqual(second[1]["n"], 11)
        self.assertEqual(first[0]["reference_layout"], aim["5"]["sq"])
        with self.assertRaisesRegex(ValueError, "parameterized construction"):
            validate_no_embedded_target("REFERENCE = " + repr(aim["5"]["sq"]), first)
        validate_no_embedded_target("def construct(n):\n    return [[0, 0, 0] for _ in range(n)]\n", first)

    def test_offspring_roles_are_balanced_shuffled_and_repeatable(self):
        first = sample_offspring_roles(9, random.Random(7))
        second = sample_offspring_roles(9, random.Random(7))
        self.assertEqual(first, second)
        self.assertEqual(first[0], "default")
        self.assertEqual(Counter(first[:4]), Counter({role: 1 for role in OFFSPRING_ROLES}))
        self.assertEqual(Counter(first[4:8]), Counter({role: 1 for role in OFFSPRING_ROLES}))
        self.assertEqual(len(first), 9)

    def test_source_distance_ignores_renaming_but_detects_new_structure(self):
        original = "def alpha(value):\n    return value + 1\n"
        renamed = "def beta(number):\n    return number + 1\n"
        structural = "def alpha(value):\n    for _ in range(value):\n        value += 1\n    return value\n"
        self.assertEqual(source_distance(original, renamed), 0.0)
        self.assertGreater(source_distance(original, structural), 0.0)

    def test_population_pruning_protects_incumbent_and_keeps_diversity(self):
        sources = [
            "def search(value):\n    return value\n",
            "def search(value):\n    return value + 1\n",
            "def search(value):\n    for _ in range(value):\n        value += 1\n    return value\n",
        ]
        population = [
            {"id": str(index), "source": source, "report": {"total_score": 0.1}}
            for index, source in enumerate(sources)
        ]
        retained = prune_population(population, 2, protected_id="1")
        self.assertEqual(len(retained), 2)
        self.assertIn("1", {entry["id"] for entry in retained})
        self.assertIn("2", {entry["id"] for entry in retained})

    def test_crossover_selects_two_structurally_distinct_parents(self):
        best_source = "def search(value):\n    return value + 1\n"
        other_source = "def search(value):\n    for _ in range(value):\n        value += 1\n    return value\n"
        population = [
            {"id": "best", "source": best_source, "report": {"total_score": 0.1}},
            {"id": "other", "source": other_source, "report": {"total_score": 0.2}},
        ]
        parents = select_parents(population, "crossover", "best", random.Random(3))
        self.assertEqual([parent["id"] for parent in parents], ["best", "other"])
        self.assertNotEqual(parents[0]["source"], parents[1]["source"])

    def test_crossover_prompt_contains_both_parent_programs(self):
        payload = json.dumps({"choices": [{"message": {"content": "print('hybrid')"}}]}).encode()
        response = io.BytesIO(payload)
        response.status = 200
        response.__enter__ = lambda: response
        response.__exit__ = lambda *args: None
        report = {"total_score": 0.1, "valid_puzzles": 1, "puzzle_count": 1, "results": []}
        references = [{"n": 5, "reference_side_length": 2.5, "remaining_side_gap": 0.2,
                       "reference_layout": [[0.1, 0.2, 0.3]] * 5}]
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), mock.patch(
            "evolve.urllib.request.urlopen", return_value=response
        ) as urlopen:
            source = request_source(
                "print('a')",
                report,
                [],
                "test-model",
                role="crossover",
                second_source="print('b')",
                second_report=report,
                parent_ids=["a", "b"],
                target_references=references,
            )
        self.assertEqual(source, "print('hybrid')\n")
        body = json.loads(urlopen.call_args.args[0].data)
        prompt = json.loads(body["messages"][1]["content"])
        self.assertEqual(prompt["role"], "crossover")
        self.assertEqual(prompt["parent_ids"], ["a", "b"])
        self.assertEqual(prompt["parent_a_source"], "print('a')")
        self.assertEqual(prompt["parent_b_source"], "print('b')")
        self.assertEqual(prompt["target_layout_references"], references)

    def test_screening_and_compact_feedback(self):
        report = {"results": [
            {"n": n, "gap": float(201 - n)} for n in range(1, 201)
        ]}
        first = screening_sizes(report, 1)
        second = screening_sizes(report, 2)
        self.assertEqual(len(first), 14)
        self.assertNotEqual(first, second)
        self.assertAlmostEqual(subset_score(report, first), sum(201 - n for n in first))
        events = [{"generation": 1, "score": 2.0, "skipped_n": list(range(200)), "feedback": "x" * 1000}]
        compact = compact_history(events)
        self.assertNotIn("skipped_n", compact[0])
        self.assertEqual(len(compact[0]["feedback"]), 500)

    def test_runtime_statistics_are_aggregated(self):
        stats = {
            "2": {"phases": {"novel": {"calls": 2, "valid": 1, "accepted": 1, "seconds": 0.5}},
                  "exceptions": [{"phase": "novel", "type": "ValueError", "message": "bad"}]},
            "3": {"phases": {"novel": {"calls": 3, "valid": 2, "accepted": 0, "seconds": 0.25}},
                  "exceptions": []},
        }
        summary_stats = summarize_runtime_stats(stats)
        self.assertEqual(summary_stats["reported_n"], 2)
        self.assertEqual(summary_stats["phases"]["novel"]["calls"], 5)
        self.assertEqual(summary_stats["phases"]["novel"]["accepted"], 1)
        self.assertEqual(summary_stats["exceptions"][0]["n"], 2)

    def test_timeout_and_all_later_n_receive_missing_grid_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            search = root / "search"
            search.mkdir()
            incumbents = search / "incumbents.json"
            starting = {
                "2": [[0, 0, 0], [1, 0, 0]],
                "3": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            }
            incumbents.write_text(json.dumps(starting))

            def fake_run(command, timeout, extra_env=None):
                if Path(command[1]).name == "full_evaluator.py":
                    report = full_evaluator.score_file(search / "result.json")
                    Path(command[-1]).write_text(json.dumps(report))
                    return True, "scored", False
                n = int(command[-1])
                if n == 2:
                    incumbents.write_text(json.dumps({"2": [[0, 0, 0], [0, 0, 0]]}))
                    return False, "timeout", True
                (search / "result.json").write_text(json.dumps({"1": [[0, 0, 0]]}))
                return True, "ok", False

            with mock.patch.object(evolve, "ROOT", root), mock.patch.object(
                evolve, "INCUMBENTS", incumbents
            ), mock.patch.object(evolve, "run_command", side_effect=fake_run):
                report, _ = evolve.evaluate_candidate(10, puzzle_sizes=[1, 2, 3])

            self.assertEqual(report["timeout_n"], 2)
            self.assertEqual(report["skipped_n"], [3])
            self.assertTrue(report["stopped_early"])
            self.assertEqual(json.loads((search / "result.json").read_text()), {"1": [[0, 0, 0]]})
            self.assertEqual(json.loads(incumbents.read_text()), starting)
            by_n = {item["n"]: item for item in report["results"]}
            self.assertTrue(by_n[1]["valid"])
            for n in (2, 3):
                self.assertFalse(by_n[n]["valid"])
                self.assertEqual(by_n[n]["reason"], "missing")
                self.assertAlmostEqual(by_n[n]["gap"], 2 / math.sqrt(n) - 1)

    def test_summary_limits_feedback_to_twenty_worst(self):
        results = [
            {"n": n, "valid": True, "gap": float(n), "weight": 1.0, "reason": "feasible", "target_side_length": 123}
            for n in range(30)
        ]
        report = {"total_score": 1.0, "valid_puzzles": 30, "puzzle_count": 30, "results": results}
        feedback = summary(report)
        self.assertEqual(len(feedback["worst_gaps"]), 20)
        self.assertEqual(feedback["worst_gaps"][0]["gap"], 29.0)
        self.assertNotIn("target_side_length", feedback["worst_gaps"][0])
        self.assertNotIn("weight", feedback["worst_gaps"][0])


if __name__ == "__main__":
    unittest.main()
