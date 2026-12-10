"""Plot algorithm composition and source complexity for the 20-generation run.

Run from the repository root (matplotlib is an ephemeral analysis dependency):

    uv run --with matplotlib python code/analysis/plot_evolution.py

The composition bands are structural schematics, not runtime or LOC proportions.
The complexity chart counts physical lines in every stored candidate file.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = PROJECT_ROOT / "results/contrastive_evolution/run_20261204_020921"
DEFAULT_INITIAL = PROJECT_ROOT / "code/search/algorithm.py"
DEFAULT_OUTPUT = PROJECT_ROOT / "graphic"

BACKGROUND = "#FAF9F5"
INK = "#203247"
MUTED = "#737A78"
GRID = "#DCDED9"
PALETTE = {
    "base": "#C8D5E3",
    "rotation": "#7E96B3",
    "targeted": "#E2AC3D",
    "bridge": "#B89B62",
    "residual": "#D77A4E",
    "optimization": "#294763",
    "validation": "#89A38F",
}


def configure_fonts() -> None:
    """Use an installed CJK font while keeping the script portable."""
    candidates = (
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    )
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = family
            break
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def load_events(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def champion_for_generation(events: list[dict], generation: int) -> dict | None:
    accepted = [
        event for event in events
        if event.get("generation") == generation and event.get("accepted")
    ]
    return accepted[-1] if accepted else None


def write_minimal_composition(
    sources: dict[int, Path],
    rows: dict[int, list[tuple[str, str, float]]],
    output: Path,
    dpi: int,
) -> None:
    """Render only generations, component bands, and the run-direction arrow."""
    count = len(sources)
    fig, ax = plt.subplots(figsize=(16, 1.02 * count + 1.1), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.25, count + 0.85)
    ax.axis("off")
    ax.annotate("", xy=(0.96, count + 0.35), xytext=(0.19, count + 0.35),
                arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "#A8AAA3"})
    ax.text(0.19, count + 0.48, "start of run", fontsize=11, color=MUTED)
    ax.text(0.96, count + 0.48, "end of run", fontsize=11, color=MUTED, ha="right")
    label_size = max(9.4, 11.5 - 0.20 * max(0, count - 7))
    for index, (generation, source) in enumerate(sources.items()):
        y = count - index
        ax.text(0.155, y + 0.08, f"gen {generation}", fontsize=18,
                fontweight="bold", color=INK, ha="right", va="center")
        ax.text(0.155, y - 0.20, f"{line_count(source):,} lines", fontsize=10.5,
                color=MUTED, ha="right", va="center")
        cursor = 0.19
        for color_key, label, width in rows[generation]:
            right = cursor + 0.77 * width
            ax.add_patch(Rectangle(
                (cursor, y - 0.30), right - cursor, 0.60,
                facecolor=PALETTE[color_key], edgecolor=BACKGROUND, linewidth=1.8,
            ))
            color = "#FFFFFF" if color_key in {"optimization", "residual"} else INK
            ax.text((cursor + right) / 2, y, label, fontsize=label_size,
                    color=color, ha="center", va="center", linespacing=1.25)
            cursor = right
    fig.savefig(output, dpi=dpi, facecolor=BACKGROUND, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def write_minimal_complexity(
    points: list[tuple[float, int]],
    output: Path,
    dpi: int,
    x_max: float,
    x_step: int,
    y_max: int,
    y_step: int = 500,
) -> None:
    """Render a plain candidate-LOC scatter plot, matching the reference style."""
    fig, ax = plt.subplots(figsize=(16, 9), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.scatter([point[0] for point in points], [point[1] for point in points],
               s=28, c="#34465B", alpha=0.52, edgecolors="none")
    ax.set_title("Program length in lines of Python", loc="left", fontsize=14,
                 fontweight="normal", color=MUTED, pad=48)
    ax.set_xlabel("Generation", fontsize=12, color=MUTED, labelpad=12)
    ax.set_xlim(-0.02 * x_max, x_max)
    ax.set_ylim(0, y_max)
    ax.xaxis.set_major_locator(MultipleLocator(x_step))
    ax.yaxis.set_major_locator(MultipleLocator(y_step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.13)
    fig.savefig(output, dpi=dpi, facecolor=BACKGROUND)
    plt.close(fig)


def plot_composition(run_dir: Path, initial: Path, output: Path, dpi: int) -> None:
    """Draw milestone champion components in the style of a horizontal timeline."""
    events = load_events(run_dir)
    milestones = [0, 1, 3, 4, 14, 18, 20]
    candidate_for_generation = {
        generation: champion_for_generation(events, generation)
        for generation in milestones if generation
    }

    # Widths are deliberately schematic. Labels describe mechanisms actually
    # present in the accepted source at each milestone.
    rows = {
        0: [
            ("base", "结构构造种子\nframe · chain · band", 0.30),
            ("optimization", "LP · L-BFGS-B\n局部优化", 0.38),
            ("validation", "严格认证\n保留 incumbent", 0.32),
        ],
        1: [
            ("base", "既有结构构造", 0.22),
            ("rotation", "旋转网格种子\nrotated_grid", 0.27),
            ("optimization", "额外 L-BFGS-B 入口\nLP · snap", 0.31),
            ("validation", "严格认证与\nincumbent 保留", 0.20),
        ],
        3: [
            ("base", "结构构造", 0.16),
            ("rotation", "旋转网格", 0.17),
            ("targeted", "行旋转种子\nrow_rotated", 0.23),
            ("bridge", "尺度 / 角度\n小间隙扫描", 0.18),
            ("optimization", "LP · L-BFGS-B\n严格接受", 0.26),
        ],
        4: [
            ("base", "结构构造", 0.14),
            ("rotation", "旋转网格\n+ 行旋转", 0.20),
            ("targeted", "小 n 定向种子\nsmall_gap", 0.25),
            ("optimization", "候选池调度\nLP · L-BFGS-B", 0.25),
            ("validation", "严格认证", 0.16),
        ],
        14: [
            ("base", "结构构造", 0.13),
            ("rotation", "旋转种子族", 0.16),
            ("targeted", "small_gap\n定向种子", 0.19),
            ("bridge", "bridge n\n专用候选入口", 0.21),
            ("optimization", "分层预算\nLP · L-BFGS-B", 0.19),
            ("validation", "严格接受", 0.12),
        ],
        18: [
            ("base", "结构构造", 0.11),
            ("rotation", "旋转 / 行旋转", 0.15),
            ("targeted", "small_gap\n+ bridge", 0.17),
            ("residual", "残差旋转网格\nresidual_rotated_grid", 0.25),
            ("optimization", "候选池与预算\nLP · L-BFGS-B", 0.20),
            ("validation", "严格接受", 0.12),
        ],
        20: [
            ("base", "结构构造", 0.11),
            ("rotation", "旋转 / 行旋转", 0.14),
            ("targeted", "small_gap\n+ bridge", 0.16),
            ("residual", "残差旋转网格", 0.20),
            ("optimization", "LP 优先入口\nL-BFGS-B 调度", 0.25),
            ("validation", "严格认证与\nincumbent 保留", 0.14),
        ],
    }

    sources = {
        generation: (
            initial if generation == 0
            else run_dir / "candidates" / candidate_for_generation[generation]["candidate"]
        )
        for generation in milestones
    }
    write_minimal_composition(sources, rows, output, dpi)


def plot_complexity(run_dir: Path, initial: Path, output: Path, dpi: int) -> None:
    events = [event for event in load_events(run_dir) if event.get("generation", 0) > 0]
    points = []
    for event in events:
        path = run_dir / "candidates" / event["candidate"]
        if not path.exists():
            continue
        generation = int(event["generation"])
        offspring = int(event["offspring"])
        # Spread the four offspring around each integer generation. Accepted
        # points remain deterministic so the champion path joins them exactly.
        x = generation + (offspring - 2.5) * 0.13
        if not event.get("accepted"):
            x += random.Random(event["candidate"]).uniform(-0.035, 0.035)
        points.append({
            "x": x,
            "generation": generation,
            "offspring": offspring,
            "lines": line_count(path),
            "accepted": bool(event.get("accepted")),
            "candidate": event["candidate"],
        })

    scatter = [(point["x"], point["lines"]) for point in points]
    scatter.append((0, line_count(initial)))
    write_minimal_complexity(
        scatter, output, dpi, x_max=21, x_step=1, y_max=1250, y_step=250,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--initial", type=Path, default=DEFAULT_INITIAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_fonts()

    composition = args.output_dir / "algorithm_composition_by_generation.png"
    complexity = args.output_dir / "algorithm_complexity_by_generation.png"
    plot_composition(args.run_dir, args.initial, composition, args.dpi)
    plot_complexity(args.run_dir, args.initial, complexity, args.dpi)
    print(f"wrote {composition}")
    print(f"wrote {complexity}")


if __name__ == "__main__":
    main()
