"""Evaluate the current best algorithm on n=1..1000 with resumable sandbox runs."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import evolve
from evaluator import evaluate_layout


def grid_score(n: int) -> float:
    return math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


def score_archive(layouts: dict, end: int, forced_missing: set[int] | None = None) -> dict:
    forced_missing = forced_missing or set()
    results = []
    total = 0.0
    valid_count = 0
    for n in range(1, end + 1):
        raw = layouts.get(str(n)) if n not in forced_missing else None
        result = evaluate_layout(n, raw) if isinstance(raw, list) else None
        valid = result is not None and result.valid
        if valid:
            side = float(result.side_length)
            gap = max(0.0, side / math.sqrt(n) - 1.0)
            valid_count += 1
            reason = result.reason
        else:
            side = float(math.ceil(math.sqrt(n)))
            gap = grid_score(n)
            reason = "missing" if result is None else result.reason
        total += gap
        results.append({
            "n": n, "valid": valid, "side_length": side,
            "target_side_length": math.sqrt(n), "gap": gap, "reason": reason,
        })
    return {
        "objective": "official_sum_1_1000" if end == 1000 else f"official_sum_1_{end}",
        "total_score": total,
        "grid_baseline_score": sum(grid_score(n) for n in range(1, end + 1)),
        "valid_puzzles": valid_count,
        "puzzle_count": end,
        "results": results,
    }


def write_report(run_dir: Path, end: int) -> dict:
    layouts = json.loads((run_dir / "search/incumbents.json").read_text())
    forced = set()
    status_path = run_dir / "extended_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        forced = {int(n) for n, item in status.get("completed", {}).items() if item.get("timed_out")}
        if status.get("stopped") and status.get("stopped_n") is not None:
            forced.update(range(int(status["stopped_n"]), end + 1))
    report = score_archive(layouts, end, forced)
    (run_dir / "extended_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for lo, hi in [(1, 200), (201, 500), (501, end)]:
        if hi < lo:
            continue
        subset = report["results"][lo - 1:hi]
        print(f"[range {lo}..{hi}] score={sum(x['gap'] for x in subset):.9f} "
              f"valid={sum(x['valid'] for x in subset)}/{len(subset)}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parents[2]
    results_root = project_root / "results/contrastive_evolution"
    default_run = results_root / "run_20261204_020921"
    parser.add_argument("--source", type=Path, default=default_run / "best_algorithm.py")
    parser.add_argument("--layouts", type=Path, default=default_run / "best_layouts.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--start", type=int, default=201)
    parser.add_argument("--end", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=10, help="hard seconds per n")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-timeout", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--report-every", type=int, default=50)
    args = parser.parse_args()
    if not (1 <= args.start <= args.end <= 1000):
        parser.error("require 1 <= start <= end <= 1000")
    run_dir = args.run_dir or results_root / f"extended_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = run_dir.resolve()
    search = run_dir / "search"
    if run_dir.exists() and not args.resume and not args.score_only:
        parser.error(f"run directory exists; use --resume or a new --run-dir: {run_dir}")

    if args.score_only:
        if not search.joinpath("incumbents.json").exists():
            search.mkdir(parents=True, exist_ok=True)
            search.joinpath("incumbents.json").write_bytes(args.layouts.read_bytes())
        report = write_report(run_dir, args.end)
        print(f"[done] score={report['total_score']:.12f} valid={report['valid_puzzles']}/{args.end}")
        print(f"[done] report={run_dir / 'extended_report.json'}")
        return

    if not args.resume:
        evolve.prepare_workspace(run_dir, args.source.read_text(), args.layouts.read_bytes())
    elif not search.joinpath("incumbents.json").exists():
        parser.error("cannot resume: search/incumbents.json is missing")
    status_path = run_dir / "extended_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"completed": {}, "stopped": False}
    if status.get("stopped") and not args.continue_on_timeout:
        print("previous run stopped on timeout; use --continue-on-timeout to resume beyond it")
    else:
        print(f"[setup] source={args.source} n={args.start}..{args.end} "
              f"seed={args.seed} timeout={args.timeout}s run_dir={run_dir}", flush=True)
        for n in range(args.start, args.end + 1):
            if str(n) in status["completed"]:
                continue
            result_path = search / "result.json"
            stats_path = search / "stats.json"
            result_path.unlink(missing_ok=True)
            stats_path.unlink(missing_ok=True)
            env = {
                "SEARCH_SEED": str((args.seed * 1_000_003 + n) % (2**32)),
                "SEARCH_ROLE": "extended_eval",
                "SEARCH_COLD_START": "0",
            }
            started = time.monotonic()
            ok, output, timed_out = evolve.run_command(
                [sys.executable, str(run_dir / "run_search.py"), str(n)],
                args.timeout, env,
            )
            record = {
                "ok": bool(ok and result_path.exists()), "timed_out": timed_out,
                "seconds": time.monotonic() - started,
            }
            if stats_path.exists():
                try:
                    stats = json.loads(stats_path.read_text())
                    record.update({
                        "algorithm_elapsed": stats.get("elapsed"),
                        "accepted_improvements": stats.get("accepted_improvements", 0),
                        "exceptions": stats.get("exceptions", []),
                    })
                except json.JSONDecodeError:
                    record["exceptions"] = [{"type": "invalid_stats_json"}]
            if result_path.exists():
                try:
                    fragment = json.loads(result_path.read_text())
                    record["ok"] = record["ok"] and set(fragment) == {str(n)}
                except json.JSONDecodeError:
                    record["ok"] = False
            if not record["ok"]:
                record["output_tail"] = output[-2000:]
            status["completed"][str(n)] = record
            atomic_json(status_path, status)
            if n % 10 == 0 or not record["ok"]:
                print(f"[n={n}] ok={record['ok']} timeout={timed_out} "
                      f"elapsed={record['seconds']:.2f}s accepted={record.get('accepted_improvements', 0)} "
                      f"exceptions={len(record.get('exceptions', []))}", flush=True)
            if timed_out and not args.continue_on_timeout:
                status["stopped"] = True
                status["stopped_n"] = n
                atomic_json(status_path, status)
                print(f"[stop] timeout at n={n}; larger n receive missing-grid penalties", flush=True)
                break
            if args.report_every > 0 and n % args.report_every == 0:
                write_report(run_dir, args.end)

    report = write_report(run_dir, args.end)
    completed = len(status["completed"])
    exceptions = sum(len(x.get("exceptions", [])) for x in status["completed"].values())
    print(f"[done] score={report['total_score']:.12f} grid={report['grid_baseline_score']:.12f} "
          f"valid={report['valid_puzzles']}/{args.end} completed={completed} exceptions={exceptions}")
    print(f"[done] report={run_dir / 'extended_report.json'}")


if __name__ == "__main__":
    main()
