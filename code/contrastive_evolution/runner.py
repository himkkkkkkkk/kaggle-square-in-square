"""Isolated execution loop for case-driven program evolution."""

from __future__ import annotations

import json
import time
from pathlib import Path

import evolve
import full_evaluator

from .agent import ContrastiveAgent, compact_report
from .cases import CaseStore, source_summary, unified_diff


class ContrastiveRunner:
    def __init__(
        self,
        run_dir: Path,
        model: str,
        sizes: list[int],
        timeout: int = 600,
        mock: bool = False,
    ):
        self.code_root = Path(__file__).resolve().parents[1]
        self.project_root = self.code_root.parent
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir = self.run_dir / "candidates"
        self.candidates_dir.mkdir(exist_ok=True)
        self.store = CaseStore(self.run_dir)
        self.agent = ContrastiveAgent(model, mock=mock)
        self.sizes = sizes
        self.timeout = timeout
        self.mock = mock
        self.best_source = (self.code_root / "search/algorithm.py").read_text()
        initial_layouts = self.code_root / "search/incumbents.json"
        if not initial_layouts.exists():
            raise RuntimeError("search/incumbents.json is required as the initial layout archive")
        self.best_layouts_path = self.run_dir / "best_layouts.json"
        self.best_layouts_path.write_bytes(initial_layouts.read_bytes())
        self.best_source_path = self.run_dir / "best_algorithm.py"
        self.best_source_path.write_text(self.best_source)
        self.best_report: dict | None = None
        self.best_id = "initial"
        self.history_path = self.run_dir / "history.jsonl"

        # Reuse the original deterministic engine, but redirect every artifact.
        evolve.EVOLUTION = self.run_dir / "engine"
        evolve.BEST = self.best_source_path
        evolve.BEST_LAYOUTS = self.best_layouts_path
        evolve.HISTORY = self.run_dir / "legacy_engine_history.jsonl"
        evolve.POPULATION = self.run_dir / "legacy_population.json"

    def log_history(self, event: dict) -> None:
        with self.history_path.open("a") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def baseline(self, seed: int) -> dict:
        # The initial archive already contains all n. Certify it directly instead
        # of treating a deliberately partial search report as a full submission.
        report = full_evaluator.score_layouts(json.loads(self.best_layouts_path.read_text()))
        report.update({
            "stopped_early": False, "timeout_n": None, "skipped_n": [],
            "runtime_stats": {}, "evaluated_n": list(range(1, 201)),
            "seed": seed, "role": "baseline",
        })
        self.best_report = report
        (self.run_dir / "baseline_report.json").write_text(json.dumps(report, indent=2) + "\n")
        self.log_history({
            "generation": 0, "candidate": "initial", "score": report["total_score"],
            "valid": report["valid_puzzles"], "sizes": self.sizes,
        })
        print(f"[baseline] score={report['total_score']:.12f} valid={report['valid_puzzles']}/200 "
              f"sizes={self.sizes}", flush=True)
        return report

    @staticmethod
    def _per_n_gain(previous: dict, current: dict) -> dict[str, float]:
        old = {int(x["n"]): float(x["gap"]) for x in previous.get("results", [])}
        return {
            str(int(x["n"])): round(old[int(x["n"])] - float(x["gap"]), 12)
            for x in current.get("results", [])
            if (int(x["n"]) in set(current.get("evaluated_n", range(1, 201)))
                and abs(old[int(x["n"])] - float(x["gap"])) > 1e-12)
        }

    def run_candidate(self, generation: int, offspring: int, role: str, seed: int) -> dict:
        assert self.best_report is not None
        parent_source = self.best_source
        parent_report = self.best_report
        parent_id = self.best_id
        previous_score = float(parent_report["total_score"])
        candidate_path = self.candidates_dir / f"g{generation:04d}-c{offspring:02d}-{role}.py"
        started = time.monotonic()
        source = None
        analysis: dict = {}
        critic: dict = {}
        report = None
        output = ""
        evaluation_scope = "not_run"
        try:
            packet = self.store.retrieve(parent_id, self.sizes, role, ["algorithm.py"])
            generated = self.agent.generate(
                parent_source, parent_report, role, packet,
                self.store.reliable_lessons(), evolve.SYSTEM_PROMPT,
            )
            source = evolve.extract_source(generated.source)
            analysis, critic = generated.analysis, generated.critic
            candidate_path.write_text(source)
            candidate_path.with_suffix(".analysis.json").write_text(json.dumps({
                "analysis": analysis, "critic": critic,
                "positive_case": (generated.packet.get("positive") or {}).get("case_id"),
                "negative_cases": [x["case_id"] for x in generated.packet.get("negatives", [])],
            }, ensure_ascii=False, indent=2) + "\n")
            evolve.validate_source(source)
            if len(source) > evolve.MAX_SOURCE_CHARS:
                raise ValueError("candidate exceeds source length limit")
            exploration = {self.sizes[0]} if role in {"invent", "moonshot"} else set()
            report, output, workspace = execute_candidate(
                source, candidate_path, parent_source, parent_report,
                self.timeout, self.sizes, seed, role, exploration,
            )
            evaluation_scope = "screening"
            screen_score = evolve.subset_score(report, self.sizes)
            parent_screen_score = evolve.subset_score(parent_report, self.sizes)
            # A partial report contains missing-grid penalties by design. Only a
            # strict subset improvement may trigger the real full evaluation.
            if not report.get("stopped_early") and screen_score < parent_screen_score - 1e-12:
                report, full_output, workspace = execute_candidate(
                    source, candidate_path, parent_source, parent_report,
                    self.timeout, None, seed, role, exploration,
                )
                output = output + "\n" + full_output
                evaluation_scope = "full"
        except Exception as error:
            output = str(error)
            print(f"[candidate] generation={generation} offspring={offspring} failed={error}", flush=True)

        lesson = self.store.record_lesson(analysis, "pending") if analysis else None
        if report is None:
            accepted = False
            score_delta = 0.0
            per_n_gain = {}
            positive_kind = None
            failure = "compile_error" if source else "generation_error"
            status = "rejected"
            runtime_stats = {}
        else:
            score_delta = (parent_screen_score - screen_score if evaluation_scope == "screening"
                           else previous_score - float(report["total_score"]))
            per_n_gain = self._per_n_gain(parent_report, report)
            accepted = (evaluation_scope == "full" and score_delta > 1e-12
                        and report.get("valid_puzzles") == 200)
            local_gain = any(x > 1e-12 for x in per_n_gain.values())
            positive_kind = "global_improvement" if accepted else "local_improvement" if local_gain else None
            failure = None
            if not accepted and not local_gain:
                if report.get("stopped_early"):
                    failure = "timeout"
                elif evaluation_scope == "full" and report.get("valid_puzzles") != 200:
                    failure = "geometry_invalid"
                elif score_delta < -1e-12:
                    failure = "score_regression"
                else:
                    failure = "valid_no_improvement"
            status = "accepted" if accepted else "local_positive" if local_gain else "rejected"
            runtime_stats = evolve.summarize_runtime_stats(report.get("runtime_stats", {}))

        case = self.store.add_case(
            parent_id=parent_id,
            role=role,
            n_set=self.sizes,
            modules=["algorithm.py"],
            hypothesis=analysis.get("proposed_change", analysis.get("comparison", "")),
            analysis=analysis,
            critic=critic,
            source_summary=source_summary(source) if source else "",
            diff=unified_diff(parent_source, source) if source else "",
            status=status,
            positive_kind=positive_kind,
            failure=failure,
            score_delta=score_delta,
            per_n_gain=per_n_gain,
            result={
                "valid": report.get("valid_puzzles") if report else False,
                "runtime_stats": runtime_stats,
                "evaluation_scope": evaluation_scope,
            },
            candidate=str(candidate_path),
            output_tail=output[-2000:],
            elapsed=time.monotonic() - started,
        )
        if lesson:
            # Replace the provisional placeholder with the actual case ID.
            lesson["support_cases"] = [case["case_id"] if x == "pending" else x
                                           for x in lesson["support_cases"]]
            self.store.save_lessons()
            self.store.update_lesson_outcome(lesson["lesson_id"], bool(positive_kind), case["case_id"])

        if accepted:
            self.best_source = source
            self.best_report = report
            self.best_id = candidate_path.stem
            self.best_source_path.write_text(source)
            self.best_layouts_path.write_bytes((workspace / "search/incumbents.json").read_bytes())

        event = {
            "generation": generation,
            "offspring": offspring,
            "role": role,
            "parent_id": parent_id,
            "case_id": case["case_id"],
            "candidate": candidate_path.name,
            "status": status,
            "failure": failure,
            "score_delta": score_delta,
            "per_n_gain": per_n_gain,
            "score": self.best_report["total_score"],
            "accepted": accepted,
            "evaluation_scope": evaluation_scope,
            "elapsed": case["elapsed"],
        }
        self.log_history(event)
        print(f"[case] {case['case_id']} role={role} status={status} failure={failure} "
              f"score_delta={score_delta:+.12g} elapsed={case['elapsed']:.1f}s", flush=True)
        return event

    def review_lessons(self, generation: int) -> None:
        review = {
            "generation": generation,
            "lessons": self.store.lessons,
            "note": "Confidence is updated only from later executed outcomes; contradicted lessons are not retrieved.",
        }
        (self.run_dir / "lesson_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n")
        print(f"[meta-review] lessons={len(self.store.lessons)} "
              f"active={len(self.store.reliable_lessons(limit=1000))}", flush=True)


def execute_candidate(*args):
    # Late binding keeps the original engine easy to audit and test.
    return evolve.execute_isolated(*args)
