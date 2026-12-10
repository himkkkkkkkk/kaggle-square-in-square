"""Run positive/negative case-driven evolution without modifying the current champion."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .runner import ContrastiveRunner


def parse_sizes(text: str, full: bool) -> list[int]:
    if full:
        return list(range(1, 201))
    sizes = sorted({int(x.strip()) for x in text.split(",") if x.strip()})
    if not sizes or any(n < 1 or n > 200 for n in sizes):
        raise ValueError("--sizes must contain comma-separated integers in 1..200")
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--offspring", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=600, help="strict evaluator timeout in seconds")
    parser.add_argument("--sizes", default="19,51,104,200", help="search n subset; scoring still covers all incumbents")
    parser.add_argument("--full", action="store_true", help="search every n=1..200 instead of --sizes")
    parser.add_argument("--mock", action="store_true", help="offline no-API smoke test; generates unchanged parents")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--bootstrap", action="store_true", help="import the final snapshot's historical candidates")
    parser.add_argument("--bootstrap-limit", type=int, default=40)
    parser.add_argument("--review-every", type=int, default=5)
    args = parser.parse_args()
    if args.iterations < 0 or args.offspring < 1:
        parser.error("iterations must be >=0 and offspring must be >=1")
    sizes = parse_sizes(args.sizes, args.full)
    project_root = Path(__file__).resolve().parents[2]
    run_dir = args.run_dir or project_root / "results/contrastive_evolution" / time.strftime("run_%Y%m%d_%H%M%S")
    runner = ContrastiveRunner(run_dir, args.model, sizes, timeout=args.timeout, mock=args.mock)
    if args.bootstrap:
        history = (runner.project_root / "results/server/final_200_snapshot_20261130_170541" /
                   "evolution_full_200/history.jsonl")
        if not history.exists():
            parser.error(f"bootstrap history not found: {history}")
        count = runner.store.import_legacy_history(history, history.parent.parent, args.bootstrap_limit)
        print(f"[bootstrap] imported {count} historical positive/negative cases", flush=True)

    print(f"[setup] run_dir={runner.run_dir} model={args.model} mock={args.mock} "
          f"generations={args.iterations} offspring={args.offspring}", flush=True)
    runner.baseline(args.seed)
    roles = ("default", "invent", "repair", "moonshot")
    for generation in range(1, args.iterations + 1):
        print(f"\n{'=' * 18} contrastive generation {generation}/{args.iterations} {'=' * 18}", flush=True)
        for offspring in range(1, args.offspring + 1):
            role = roles[(offspring - 1) % len(roles)]
            seed = (args.seed + generation * 1009 + offspring * 97) % (2**31)
            runner.run_candidate(generation, offspring, role, seed)
        if args.review_every > 0 and generation % args.review_every == 0:
            runner.review_lessons(generation)

    positive = sum(bool(x.get("positive_kind")) for x in runner.store.cases)
    print(f"\n[done] best_score={runner.best_report['total_score']:.12f} "
          f"cases={len(runner.store.cases)} positive={positive} negative={len(runner.store.cases) - positive}")
    print(f"[done] best_algorithm={runner.best_source_path}")
    print(f"[done] best_layouts={runner.best_layouts_path}")
    print(f"[done] cases={runner.store.cases_path}")


if __name__ == "__main__":
    main()
