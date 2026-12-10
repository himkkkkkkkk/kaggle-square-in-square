"""Persistent case retrieval and evidence-backed lessons; no model training."""

from __future__ import annotations

import ast
import difflib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterable


def _atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def unified_diff(parent: str, child: str, limit: int = 12000) -> str:
    text = "\n".join(difflib.unified_diff(
        parent.splitlines(), child.splitlines(), fromfile="parent", tofile="candidate", n=3
    ))
    return text if len(text) <= limit else text[:limit] + "\n... [diff truncated]"


def source_summary(source: str, limit: int = 1200) -> str:
    try:
        tree = ast.parse(source)
        names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        return "top-level definitions: " + ", ".join(names[:50])
    except SyntaxError as error:
        return f"syntax error: {error}"
    finally:
        pass


class CaseStore:
    """JSONL case archive plus mutable, evidence-weighted lessons."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cases_path = self.run_dir / "cases.jsonl"
        self.lessons_path = self.run_dir / "lessons.json"
        self.cases: list[dict] = []
        if self.cases_path.exists():
            self.cases = [json.loads(line) for line in self.cases_path.read_text().splitlines() if line.strip()]
        self.lessons: list[dict] = []
        if self.lessons_path.exists():
            self.lessons = json.loads(self.lessons_path.read_text())
        self.sequence = len(self.cases)

    def add_case(self, **case) -> dict:
        self.sequence += 1
        case = {
            "case_id": f"case-{self.sequence:05d}",
            "created_at": time.time(),
            "modules": [],
            "n_set": [],
            "positive_kind": None,
            "failure": None,
            **case,
        }
        self.cases.append(case)
        with self.cases_path.open("a") as file:
            file.write(json.dumps(case, ensure_ascii=False) + "\n")
        return case

    @staticmethod
    def _similarity(case: dict, parent_id: str, n_set: set[int], role: str, modules: set[str]) -> float:
        score = 0.0
        if case.get("parent_id") == parent_id:
            score += 8.0
        overlap = n_set & {int(n) for n in case.get("n_set", [])}
        score += 5.0 * len(overlap)
        if case.get("role") == role:
            score += 2.0
        score += 2.0 * len(modules & set(case.get("modules", [])))
        # A known failure stage is more useful than an unclassified error.
        if case.get("failure"):
            score += 0.5
        return score

    def retrieve(
        self,
        parent_id: str,
        n_set: Iterable[int],
        role: str,
        modules: Iterable[str] = (),
        negative_limit: int = 4,
    ) -> dict:
        n_set = {int(n) for n in n_set}
        modules = set(modules)
        positives = [c for c in self.cases if c.get("positive_kind")]
        negatives = [c for c in self.cases if not c.get("positive_kind")]
        positives.sort(key=lambda c: (
            self._similarity(c, parent_id, n_set, role, modules),
            abs(float(c.get("score_delta", 0.0))),
            c.get("created_at", 0.0),
        ), reverse=True)
        positive = positives[0] if positives else None
        negatives.sort(key=lambda c: (
            self._similarity(c, parent_id, n_set, role, modules), c.get("created_at", 0.0)
        ), reverse=True)
        selected: list[dict] = []
        used_failures: Counter = Counter()
        # First pass favors different failure categories; second pass fills slots.
        for diverse in (True, False):
            for case in negatives:
                if case in selected:
                    continue
                failure = case.get("failure") or "unknown"
                if diverse and used_failures[failure]:
                    continue
                selected.append(case)
                used_failures[failure] += 1
                if len(selected) >= negative_limit:
                    break
            if len(selected) >= negative_limit:
                break
        return {"positive": positive, "negatives": selected}

    @staticmethod
    def case_card(case: dict, diff_limit: int = 3500) -> str:
        result = case.get("result", {})
        evidence = {
            "status": case.get("status"),
            "failure": case.get("failure"),
            "score_delta": case.get("score_delta"),
            "per_n_gain": case.get("per_n_gain", {}),
            "valid": result.get("valid"),
            "runtime_stats": result.get("runtime_stats", {}),
        }
        return json.dumps({
            "case_id": case.get("case_id"),
            "polarity": "positive" if case.get("positive_kind") else "negative",
            "positive_kind": case.get("positive_kind"),
            "role": case.get("role"),
            "n_set": case.get("n_set", []),
            "modules": case.get("modules", []),
            "hypothesis": case.get("hypothesis"),
            "source_summary": case.get("source_summary", ""),
            "diff_excerpt": case.get("diff", "")[:diff_limit],
            "evidence": evidence,
        }, ensure_ascii=False)

    def save_lessons(self) -> None:
        _atomic_json(self.lessons_path, self.lessons)

    def reliable_lessons(self, limit: int = 8) -> list[dict]:
        active = [x for x in self.lessons if x.get("status") not in {"retired", "contradicted"}]
        active.sort(key=lambda x: (x.get("confidence", 0), x.get("adopted_count", 0)), reverse=True)
        return active[:limit]

    def record_lesson(self, analysis: dict, case_id: str) -> dict | None:
        raw = analysis.get("lesson")
        if not isinstance(raw, dict) or not raw.get("statement"):
            return None
        statement = str(raw["statement"]).strip()
        existing = next((x for x in self.lessons if x["statement"] == statement), None)
        if existing is None:
            existing = {
                "lesson_id": f"lesson-{len(self.lessons) + 1:04d}",
                "statement": statement,
                "polarity": raw.get("polarity", "positive"),
                "scope": str(raw.get("scope", "unspecified")),
                "status": "provisional",
                "confidence": 0.5,
                "support_cases": [],
                "counter_cases": [],
                "adopted_count": 0,
                "adopted_success_count": 0,
            }
            self.lessons.append(existing)
        existing["support_cases"].append(case_id)
        _atomic_json(self.lessons_path, self.lessons)
        return existing

    def update_lesson_outcome(self, lesson_id: str | None, success: bool, case_id: str) -> None:
        if not lesson_id:
            return
        lesson = next((x for x in self.lessons if x["lesson_id"] == lesson_id), None)
        if lesson is None:
            return
        lesson["adopted_count"] += 1
        lesson["adopted_success_count"] += int(success)
        if success:
            lesson["support_cases"].append(case_id)
        else:
            lesson["counter_cases"].append(case_id)
        adopted = lesson["adopted_count"]
        lesson["confidence"] = round((lesson["adopted_success_count"] + 1.0) / (adopted + 2.0), 4)
        counters = len(lesson["counter_cases"])
        if counters >= 2 and lesson["confidence"] < 0.4:
            lesson["status"] = "contradicted"
        elif adopted >= 3 and lesson["confidence"] >= 0.7:
            lesson["status"] = "reliable"
        elif adopted >= 1:
            lesson["status"] = "supported"
        _atomic_json(self.lessons_path, self.lessons)

    def import_legacy_history(self, history_path: Path, snapshot_root: Path, limit: int = 40) -> int:
        """Import old accepted/rejected programs as evidence cards, not as truth rules."""
        history_path = Path(history_path)
        snapshot_root = Path(snapshot_root)
        events = [json.loads(x) for x in history_path.read_text().splitlines() if x.strip()]
        events = [x for x in events if x.get("kind") in {"search", "review"} and x.get("candidate")]
        accepted = [x for x in events if x.get("accepted")]
        rejected = [x for x in reversed(events) if not x.get("accepted")]
        positive_limit = min(len(accepted), max(1, limit // 5))
        selected = accepted[:positive_limit] + rejected[:max(0, limit - positive_limit)]
        candidate_paths = {
            Path(x["candidate"]).stem: snapshot_root / x["candidate"] for x in events
        }
        count = 0
        for event in selected[:limit]:
            source_path = snapshot_root / event["candidate"]
            if not source_path.exists():
                continue
            source = source_path.read_text()
            parent_ids = event.get("parents", [])
            parent_path = candidate_paths.get(parent_ids[0]) if parent_ids else None
            diff = ""
            if parent_path and parent_path.exists():
                diff = unified_diff(parent_path.read_text(), source)
            retained = event.get("retained_improvements", [])
            n_set = retained or event.get("target_reference_n", [])
            is_positive = bool(event.get("accepted") or retained)
            stopped = bool(event.get("stopped_early"))
            failure = None if is_positive else "timeout" if stopped else "valid_no_improvement"
            self.add_case(
                parent_id=parent_ids[0] if parent_ids else "legacy-unknown",
                role=event.get("role", "unknown"),
                n_set=n_set,
                modules=[],
                hypothesis="Imported historical candidate; treat its interpretation as provisional.",
                source_summary=source_summary(source),
                diff=diff,
                status="accepted" if event.get("accepted") else "rejected",
                positive_kind="global_improvement" if event.get("accepted") else "local_improvement" if retained else None,
                failure=failure,
                score_delta=0.0,
                per_n_gain={str(n): None for n in retained},
                result={"valid": event.get("valid"), "runtime_stats": {}},
                legacy_candidate=str(source_path),
            )
            count += 1
        return count
