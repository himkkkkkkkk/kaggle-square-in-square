"""Plot composition and complexity for the server final-200 snapshot.

Run from the repository root:

    uv run --with matplotlib python code/analysis/plot_final_200_evolution.py

The snapshot contains a short early attempt and the main run through generation
61. Two additional generation-62 source files and one early generation-5 file
were saved without history events. They appear in the candidate scatter plot,
but never in the accepted-champion trajectory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

from plot_evolution import (
    PROJECT_ROOT,
    configure_fonts,
    line_count,
    write_minimal_complexity,
    write_minimal_composition,
)

DEFAULT_SNAPSHOT = PROJECT_ROOT / "results/server/final_200_snapshot_20261130_170541"
DEFAULT_INITIAL = (
    PROJECT_ROOT / "results/server/guided_200_snapshot_20261130_002604"
    / "evolution_full_200/best_algorithm.py"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "graphic"
MAIN_RUN = "1795970671989337745"


def load_history(snapshot: Path) -> list[dict]:
    path = snapshot / "evolution_full_200/history.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def plot_composition(snapshot: Path, initial: Path, output: Path, dpi: int) -> None:
    candidates = snapshot / "evolution_full_200/candidates"
    sources = {
        0: initial,
        3: candidates / f"{MAIN_RUN}-0003-03-moonshot.py",
        4: candidates / f"{MAIN_RUN}-0004-02-crossover.py",
        10: candidates / f"{MAIN_RUN}-review-0010.py",
        22: candidates / f"{MAIN_RUN}-0022-04-invent.py",
        45: candidates / f"{MAIN_RUN}-review-0045.py",
        46: candidates / f"{MAIN_RUN}-0046-03-crossover.py",
        60: candidates / f"{MAIN_RUN}-review-0060.py",
    }
    rows = {
        0: [
            ("base", "网格 / 行错相\n风车种子", 0.17),
            ("optimization", "shrink-relax\nL-BFGS-B", 0.20),
            ("residual", "接触簇旋转\n毁损重建", 0.20),
            ("bridge", "LP compact", 0.16),
            ("validation", "全局旋转\n严格认证", 0.27),
        ],
        3: [
            ("base", "对角混合构造\nmix seeds", 0.24),
            ("optimization", "penalty compact\nshrink-relax", 0.26),
            ("rotation", "全局旋转", 0.16),
            ("bridge", "阶段统计\n异常记录", 0.16),
            ("validation", "严格接受", 0.18),
        ],
        4: [
            ("base", "行错相 / 超网格\n风车 + mix", 0.21),
            ("targeted", "gap 种子", 0.13),
            ("optimization", "LP compact\nL-BFGS-B", 0.20),
            ("residual", "接触簇 / 重建\n角撤离", 0.23),
            ("validation", "严格认证", 0.23),
        ],
        10: [
            ("base", "多种结构种子\nmix + gap", 0.22),
            ("optimization", "LP + L-BFGS-B\npenalty compact", 0.24),
            ("residual", "邻域修复机制", 0.18),
            ("targeted", "代码审查压缩\n机制基本保持", 0.20),
            ("validation", "严格接受", 0.16),
        ],
        22: [
            ("base", "角三角 +\n旋转晶格", 0.22),
            ("rotation", "mix + gap\n结构种子", 0.17),
            ("optimization", "LP + L-BFGS-B\nshrink-relax", 0.22),
            ("residual", "接触簇 / 重建\n角撤离", 0.21),
            ("validation", "严格认证", 0.18),
        ],
        45: [
            ("base", "角晶格 + mix", 0.20),
            ("optimization", "penalty compact\nLP + L-BFGS-B", 0.25),
            ("residual", "邻域修复", 0.16),
            ("targeted", "再次代码压缩\n减少重复实现", 0.23),
            ("validation", "严格接受", 0.16),
        ],
        46: [
            ("base", "profile-frame\n+ 旋转晶格", 0.22),
            ("rotation", "mix + gap", 0.13),
            ("optimization", "LP + L-BFGS-B\nshrink-relax", 0.21),
            ("residual", "snap 网格修复\n+ 邻域修复", 0.25),
            ("validation", "严格认证", 0.19),
        ],
        60: [
            ("base", "profile-frame\n+ mix", 0.18),
            ("optimization", "penalty compact\nL-BFGS-B", 0.20),
            ("bridge", "LP compact\nangle_lp_search", 0.20),
            ("residual", "snap + 接触簇\n毁损重建", 0.22),
            ("validation", "全局旋转\n严格认证", 0.20),
        ],
    }

    write_minimal_composition(sources, rows, output, dpi)


def parse_candidate_name(path: Path) -> tuple[str, int, int | None]:
    match = re.match(r"(\d+)-(?:(\d{4})-(\d{2})-|review-(\d{4}))", path.stem)
    if not match:
        raise ValueError(f"unrecognized candidate filename: {path.name}")
    run_id, generation, offspring, review = match.groups()
    return run_id, int(generation or review), int(offspring) if offspring else None


def collect_points(snapshot: Path) -> tuple[list[dict], int, int]:
    history = [event for event in load_history(snapshot) if event.get("candidate")]
    by_candidate = {event["candidate"]: event for event in history}
    candidate_root = snapshot / "evolution_full_200/candidates"
    points = []
    for path in sorted(candidate_root.glob("*.py")):
        relative = str(path.relative_to(snapshot))
        event = by_candidate.get(relative)
        run_id, parsed_generation, parsed_offspring = parse_candidate_name(path)
        generation = int(event["generation"]) if event else parsed_generation
        offspring = (event.get("offspring") if event else parsed_offspring)
        slot = 2.5 if offspring is None else int(offspring)
        accepted = bool(event and event.get("accepted"))
        x = generation + (slot - 2.5) * 0.12
        if not accepted:
            x += random.Random(path.name).uniform(-0.035, 0.035)
        points.append({
            "x": x,
            "generation": generation,
            "lines": line_count(path),
            "accepted": accepted,
            "run_id": run_id,
            "name": path.name,
            "logged": event is not None,
        })
    missing = sum(not (snapshot / event["candidate"]).exists() for event in history)
    unlogged = sum(not point["logged"] for point in points)
    return points, missing, unlogged


def plot_complexity(snapshot: Path, initial: Path, output: Path, dpi: int) -> None:
    points, _, _ = collect_points(snapshot)
    scatter = [(point["x"], point["lines"]) for point in points]
    scatter.append((0, line_count(initial)))
    y_max = math.ceil(max(point["lines"] for point in points) * 1.08 / 250) * 250
    write_minimal_complexity(
        scatter, output, dpi, x_max=63, x_step=5, y_max=y_max, y_step=500,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--initial", type=Path, default=DEFAULT_INITIAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_fonts()

    composition = args.output_dir / "final_200_algorithm_composition.png"
    complexity = args.output_dir / "final_200_algorithm_complexity.png"
    plot_composition(args.snapshot, args.initial, composition, args.dpi)
    plot_complexity(args.snapshot, args.initial, complexity, args.dpi)
    print(f"wrote {composition}")
    print(f"wrote {complexity}")


if __name__ == "__main__":
    main()
