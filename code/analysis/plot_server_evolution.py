"""Plot 1129, Full-200 and Final-200 as one continuous server lineage.

Run from the repository root:

    uv run --with matplotlib python code/analysis/plot_server_evolution.py

Per the requested lineage, Final generation 0 immediately follows 1129
generation 26. Thus Final generations 0..62 map to unified generations 27..89.
Full-200 is an exact history prefix of Final-200 and is deduplicated, not added
again. Composition and complexity are emitted as two separate figures.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from plot_evolution import (
    PROJECT_ROOT,
    configure_fonts,
    line_count,
    write_minimal_complexity,
    write_minimal_composition,
)
from plot_final_200_evolution import (
    DEFAULT_INITIAL,
    MAIN_RUN,
    collect_points,
    parse_candidate_name,
)

SNAPSHOT_1129 = PROJECT_ROOT / "results/server/snapshot_20261129_001025"
FULL_200 = PROJECT_ROOT / "results/server/parallel_200_snapshot_20261130_132403"
FINAL_200 = PROJECT_ROOT / "results/server/final_200_snapshot_20261130_170541"
OUTPUT_DIR = PROJECT_ROOT / "graphic"
FINAL_OFFSET = 27


def read_history(snapshot: Path, evolution_dir: str) -> list[dict]:
    path = snapshot / evolution_dir / "history.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def collect_1129_points() -> tuple[list[dict], list[dict], int, int]:
    """Return all 1129 candidates, accepted events in order, and initial LOC."""
    history = read_history(SNAPSHOT_1129, "evolution")
    by_candidate = {event["candidate"]: event for event in history if event.get("candidate")}
    points = []
    for path in sorted((SNAPSHOT_1129 / "evolution/candidates").glob("*.py")):
        relative = str(path.relative_to(SNAPSHOT_1129))
        event = by_candidate.get(relative)
        _, parsed_generation, parsed_offspring = parse_candidate_name(path)
        generation = int(event["generation"]) if event else parsed_generation
        offspring = (event.get("offspring") if event else parsed_offspring)
        slot = 2.5 if offspring is None else int(offspring)
        accepted = bool(event and event.get("accepted"))
        x = generation + (slot - 2.5) * 0.12
        if not accepted:
            x += random.Random("1129/" + path.name).uniform(-0.035, 0.035)
        points.append({
            "x": x,
            "generation": generation,
            "lines": line_count(path),
            "accepted": accepted,
            "logged": event is not None,
            "name": path.name,
        })
    population = json.loads((SNAPSHOT_1129 / "evolution/population.json").read_text())
    initial = next(entry for entry in population if entry.get("id") == "initial")
    accepted = [
        next(point for point in points if point["name"] == Path(event["candidate"]).name)
        for event in history if event.get("accepted")
    ]
    unlogged = sum(not point["logged"] for point in points)
    return points, accepted, int(initial["source_lines"]), unlogged


def collect_unified_points() -> tuple[list[dict], list[dict], int, int, int]:
    old_points, old_accepted, initial_lines, old_unlogged = collect_1129_points()
    final_points, missing, unlogged = collect_points(FINAL_200)
    for point in final_points:
        point["x"] += FINAL_OFFSET
        point["generation"] += FINAL_OFFSET
    by_name = {point["name"]: point for point in final_points}
    final_accepted = [
        by_name[Path(event["candidate"]).name]
        for event in read_history(FINAL_200, "evolution_full_200")
        if event.get("run_id") == MAIN_RUN and event.get("accepted")
    ]
    return (
        old_points + final_points,
        old_accepted + final_accepted,
        initial_lines,
        missing,
        unlogged + old_unlogged,
    )


def composition_spec(final_initial: Path) -> tuple[dict, dict]:
    old = SNAPSHOT_1129 / "evolution/candidates"
    new = FINAL_200 / "evolution_full_200/candidates"
    sources = {
        1: old / "1795781244444485902-0001-04-moonshot.py",
        10: old / "1795781244444485902-review-0010.py",
        20: old / "1795781244444485902-review-0020.py",
        26: old / "1795781244444485902-0026-01-default.py",
        27: final_initial,
        31: new / f"{MAIN_RUN}-0004-02-crossover.py",
        37: new / f"{MAIN_RUN}-review-0010.py",
        49: new / f"{MAIN_RUN}-0022-04-invent.py",
        72: new / f"{MAIN_RUN}-review-0045.py",
        73: new / f"{MAIN_RUN}-0046-03-crossover.py",
        81: new / f"{MAIN_RUN}-0054-01-default.py",
        87: new / f"{MAIN_RUN}-review-0060.py",
    }
    rows = {
        1: [
            ("base", "对称搜索\n组合构造", 0.25),
            ("residual", "PBD 修复\n刚体簇移动", 0.25),
            ("optimization", "能量松弛\n局部优化", 0.28),
            ("validation", "全局旋转\n合法认证", 0.22),
        ],
        10: [
            ("base", "中心 / 角部\n组合构造", 0.22),
            ("targeted", "空位重插\nvacancy", 0.20),
            ("residual", "cluster move\nPBD / soft", 0.23),
            ("rotation", "L1 旋转", 0.14),
            ("optimization", "能量松弛", 0.21),
        ],
        20: [
            ("base", "斜层架 / 缺陷\noblique shelf", 0.24),
            ("targeted", "块级角打包", 0.16),
            ("residual", "刚体簇重组\n方向扰动", 0.22),
            ("optimization", "PBD + 直接松弛", 0.22),
            ("validation", "严格认证", 0.16),
        ],
        26: [
            ("base", "方向场 / 行模式\ngap 种子", 0.25),
            ("bridge", "LP compact\nangle-LP", 0.22),
            ("optimization", "shrink-relax\ngreedy angle", 0.25),
            ("residual", "接触角扰动", 0.14),
            ("validation", "全局旋转\n严格认证", 0.14),
        ],
        27: [
            ("base", "网格 / 行错相\n风车种子", 0.17),
            ("optimization", "shrink-relax\nL-BFGS-B", 0.20),
            ("residual", "接触簇旋转\n毁损重建", 0.20),
            ("bridge", "LP compact", 0.16),
            ("validation", "全局旋转\n严格认证", 0.27),
        ],
        31: [
            ("base", "行错相 / 超网格\n风车 + mix", 0.21),
            ("targeted", "gap 种子", 0.13),
            ("optimization", "LP compact\nL-BFGS-B", 0.20),
            ("residual", "接触簇 / 重建\n角撤离", 0.23),
            ("validation", "严格认证", 0.23),
        ],
        37: [
            ("base", "多种结构种子\nmix + gap", 0.22),
            ("optimization", "LP + L-BFGS-B\npenalty compact", 0.24),
            ("residual", "邻域修复机制", 0.18),
            ("targeted", "代码审查压缩\n机制基本保持", 0.20),
            ("validation", "严格接受", 0.16),
        ],
        49: [
            ("base", "角三角 +\n旋转晶格", 0.22),
            ("rotation", "mix + gap\n结构种子", 0.17),
            ("optimization", "LP + L-BFGS-B\nshrink-relax", 0.22),
            ("residual", "接触簇 / 重建\n角撤离", 0.21),
            ("validation", "严格认证", 0.18),
        ],
        72: [
            ("base", "角晶格 + mix", 0.20),
            ("optimization", "penalty compact\nLP + L-BFGS-B", 0.25),
            ("residual", "邻域修复", 0.16),
            ("targeted", "再次代码压缩\n减少重复实现", 0.23),
            ("validation", "严格接受", 0.16),
        ],
        73: [
            ("base", "profile-frame\n+ 旋转晶格", 0.22),
            ("rotation", "mix + gap", 0.13),
            ("optimization", "LP + L-BFGS-B\nshrink-relax", 0.21),
            ("residual", "snap 网格修复\n+ 邻域修复", 0.25),
            ("validation", "严格认证", 0.19),
        ],
        81: [
            ("base", "profile-frame\n+ mix", 0.18),
            ("optimization", "penalty compact\nL-BFGS-B", 0.20),
            ("bridge", "新增 angle-LP\n+ LP compact", 0.22),
            ("residual", "snap + 接触簇\n毁损重建", 0.21),
            ("validation", "全局旋转\n严格认证", 0.19),
        ],
        87: [
            ("base", "profile-frame\n+ mix", 0.18),
            ("optimization", "penalty compact\nL-BFGS-B", 0.20),
            ("bridge", "LP compact\nangle_lp_search", 0.20),
            ("residual", "snap + 接触簇\n毁损重建", 0.22),
            ("validation", "代码审查压缩\n严格认证", 0.20),
        ],
    }
    return sources, rows


def plot_composition(initial: Path, output: Path, dpi: int) -> None:
    sources, rows = composition_spec(initial)
    write_minimal_composition(sources, rows, output, dpi)


def plot_complexity(initial: Path, output: Path, dpi: int) -> None:
    points, _, old_initial_lines, _, _ = collect_unified_points()
    scatter = [(point["x"], point["lines"]) for point in points]
    scatter.extend([(0, old_initial_lines), (FINAL_OFFSET, line_count(initial))])
    y_max = math.ceil(max(point["lines"] for point in points) * 1.08 / 250) * 250
    write_minimal_complexity(
        scatter, output, dpi, x_max=91, x_step=10, y_max=y_max, y_step=500,
    )


def validate_snapshots() -> None:
    full_history = read_history(FULL_200, "evolution_full_200")
    final_history = read_history(FINAL_200, "evolution_full_200")
    if full_history != final_history[:len(full_history)]:
        raise ValueError("Full-200 history is not an exact prefix of Final-200 history")
    for event in full_history:
        relative = event.get("candidate")
        if not relative:
            continue
        old_path, new_path = FULL_200 / relative, FINAL_200 / relative
        if old_path.exists() and new_path.exists() and old_path.read_bytes() != new_path.read_bytes():
            raise ValueError(f"shared candidate differs between snapshots: {relative}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=DEFAULT_INITIAL,
                        help="Final generation-0 source")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=170)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    validate_snapshots()
    configure_fonts()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    composition = args.output_dir / "server_unified_algorithm_composition.png"
    complexity = args.output_dir / "server_unified_algorithm_complexity.png"
    plot_composition(args.initial, composition, args.dpi)
    plot_complexity(args.initial, complexity, args.dpi)
    print(f"wrote {composition}")
    print(f"wrote {complexity}")


if __name__ == "__main__":
    main()
