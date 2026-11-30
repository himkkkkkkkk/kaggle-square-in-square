"""Run algorithm.py for every n in 1..1000, validate, export, and analyze."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
# Python puts the script directory, rather than the repository root, on sys.path.
# The controller itself needs evaluator and squares_metric during export/analysis.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALGORITHM = WORK / "algorithm.py"
RESULT = WORK / "result.json"
REPORT = WORK / "run_report.json"
PROGRESS = WORK / "progress.jsonl"
LOGS = WORK / "logs"


def grid_layout(n: int) -> list[list[float]]:
    width = math.isqrt(n - 1) + 1
    return [[i % width + 0.5, i // width + 0.5, 0.0] for i in range(n)]


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def evaluate(n: int, layout) -> dict:
    from evaluator import evaluate_layout

    result = evaluate_layout(n, layout)
    return {
        "n": n,
        "valid": result.valid,
        "side_length": float(result.side_length) if result.valid else None,
        "score": result.score,
        "reason": result.reason,
    }


def run_one(n: int, timeout: int) -> dict:
    env = os.environ.copy()
    env.pop("DEEPSEEK_API_KEY", None)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"

    LOGS.mkdir(exist_ok=True)
    log_path = LOGS / f"{n:04d}.log"
    started = time.monotonic()
    status = "ok"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, str(ALGORITHM), str(n)],
            cwd=WORK,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            returncode = process.wait()
            status = "timeout"
        if returncode and status == "ok":
            status = f"exit_{returncode}"

    layouts = load_json(RESULT, {})
    metric = evaluate(n, layouts.get(str(n), []))
    if not metric["valid"] and status == "ok":
        status = "invalid"
    event = {
        **metric,
        "status": status,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "log": str(log_path.relative_to(WORK)),
    }
    with PROGRESS.open("a") as file:
        file.write(json.dumps(event) + "\n")
    return event


def export_and_analyze(strict_rescore: bool = False) -> dict:
    import mpmath
    from evaluator import evaluate_layout
    from squares_metric.cli import write_details
    from squares_metric.scoring import (
        PuzzleResult,
        ScoreReport,
        grid_fallback_score,
        score_submission_file,
    )

    layouts = load_json(RESULT, {})
    original = {}
    fallback_n = []
    puzzles = []
    with (WORK / "submission.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("n", "square_id", "x", "y", "angle"))
        for n in range(1, 1001):
            layout = layouts.get(str(n), [])
            validated = evaluate_layout(n, layout)
            original[str(n)] = {
                "n": n,
                "valid": validated.valid,
                "side_length": float(validated.side_length) if validated.valid else None,
                "score": validated.score,
                "reason": validated.reason,
            }
            if validated.valid:
                puzzles.append(validated)
            else:
                # A plain grid is valid by construction. Certifying every touching
                # grid edge with mpmath is redundant and extremely expensive.
                fallback_n.append(n)
                width = math.isqrt(n - 1) + 1
                layout = grid_layout(n)
                puzzles.append(PuzzleResult(
                    n, True, grid_fallback_score(n), mpmath.mpf(width), "feasible (grid fallback)"
                ))
            for square_id, (x, y, angle) in enumerate(layout):
                writer.writerow((n, square_id, repr(x), repr(y), repr(angle)))

    (WORK / "pre_fallback_validation.json").write_text(json.dumps(original, indent=2) + "\n")
    report = (
        score_submission_file(WORK / "submission.csv")
        if strict_rescore
        else ScoreReport(sum(item.score for item in puzzles), tuple(puzzles))
    )
    write_details(WORK / "submission_details.csv", report.puzzles)

    groups = []
    for start in range(1, 1001, 100):
        puzzles = report.puzzles[start - 1:start + 99]
        groups.append({
            "range": f"{start}-{start + 99}",
            "score_sum": sum(item.score for item in puzzles),
            "score_mean": sum(item.score for item in puzzles) / len(puzzles),
            "score_max": max(item.score for item in puzzles),
            "valid": sum(item.valid for item in puzzles),
        })
    summary = {
        "total_score": report.total_score,
        "mean_score": report.total_score / 1000,
        "official_valid": sum(item.valid for item in report.puzzles),
        "original_valid": 1000 - len(fallback_n),
        "fallback_n": fallback_n,
        "worst_20": [
            {"n": item.n, "score": item.score, "side_length": float(item.side_length), "reason": item.reason}
            for item in sorted(report.puzzles, key=lambda item: item.score, reverse=True)[:20]
        ],
        "by_100": groups,
    }
    (WORK / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=10, help="hard wall-clock seconds per n")
    parser.add_argument("--start", type=int, default=1, help="first n to compute (default: 1)")
    parser.add_argument("--end", type=int, default=1000, help="last n to compute (default: 1000)")
    parser.add_argument("--no-resume", action="store_true", help="recompute every n, including valid saved results")
    parser.add_argument("--export-only", action="store_true", help="only rebuild CSV and analysis from result.json")
    parser.add_argument("--no-export", action="store_true", help="do not create the full 1..1000 CSV and analysis")
    parser.add_argument(
        "--strict-rescore", action="store_true",
        help="independently reparse and certify the final CSV (much slower for grid fallbacks)",
    )
    arguments = parser.parse_args()
    if not ALGORITHM.exists():
        parser.error(f"missing {ALGORITHM}")
    if not 1 <= arguments.start <= arguments.end <= 1000:
        parser.error("require 1 <= --start <= --end <= 1000")
    if arguments.timeout < 1:
        parser.error("--timeout must be at least 1 second")

    if not arguments.export_only:
        report = load_json(REPORT, {})
        for n in range(arguments.start, arguments.end + 1):
            previous = report.get(str(n), {})
            if not arguments.no_resume and previous.get("valid"):
                print(f"[resume] n={n} side={previous['side_length']:.12g}", flush=True)
                continue
            event = run_one(n, arguments.timeout)
            report[str(n)] = event
            REPORT.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"[result] n={n} status={event['status']} valid={event['valid']} "
                f"side={event['side_length']} score={event['score']:.9g} "
                f"elapsed={event['elapsed_seconds']:.2f}s",
                flush=True,
            )

    partial_run = arguments.start != 1 or arguments.end != 1000
    if arguments.no_export or (partial_run and not arguments.export_only):
        print(
            "[skip export] partial run or --no-export; use --export-only after all n are complete",
            flush=True,
        )
        return

    print("[export] validating 1..1000 and computing official-form scores", flush=True)
    summary = export_and_analyze(strict_rescore=arguments.strict_rescore)
    print(
        f"[done] total_score={summary['total_score']:.12f} "
        f"official_valid={summary['official_valid']}/1000 "
        f"original_valid={summary['original_valid']}/1000 "
        f"fallbacks={len(summary['fallback_n'])}",
        flush=True,
    )
    print(f"[done] summary={WORK / 'analysis_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
