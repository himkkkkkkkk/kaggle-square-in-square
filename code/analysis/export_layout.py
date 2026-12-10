"""Export a strictly validated layout as a high-resolution PNG.

Default example (from the repository root):

    uv run --with matplotlib python code/analysis/export_layout.py

Custom input and puzzle:

    uv run --with matplotlib python code/analysis/export_layout.py \
      --input path/to/layouts.json --n 51 --output graphic/n51_layout.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from evaluator import evaluate_layout
from plot_evolution import BACKGROUND, INK, MUTED, PROJECT_ROOT, configure_fonts

DEFAULT_INPUT = PROJECT_ROOT / "code/search/incumbents.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "graphic/n51_layout.png"


def square_vertices(square: list[float] | tuple[float, float, float]) -> np.ndarray:
    """Return the four corners of a unit square from [x, y, angle]."""
    x, y, angle = map(float, square)
    local = np.array([
        [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5],
    ])
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return local @ rotation.T + np.array([x, y])


def export_layout(input_path: Path, n: int, output: Path, dpi: int, labels: bool) -> None:
    archive = json.loads(input_path.read_text(encoding="utf-8"))
    layout = archive.get(str(n))
    result = evaluate_layout(n, layout) if isinstance(layout, list) else None
    if result is None or not result.valid:
        reason = "missing" if result is None else result.reason
        raise ValueError(f"n={n} is not a strictly valid layout: {reason}")

    centers = np.asarray(layout, dtype=float)
    vertices = np.asarray([square_vertices(square) for square in layout])
    all_vertices = vertices.reshape(-1, 2)
    # Translate only the display coordinates. Pairwise geometry is unchanged.
    origin = all_vertices.min(axis=0)
    vertices -= origin
    centers = centers.copy()
    centers[:, :2] -= origin
    side = float(result.side_length)

    configure_fonts()
    fig, ax = plt.subplots(figsize=(10, 10), facecolor=BACKGROUND)
    ax.set_facecolor("#F4F5F1")
    fig.text(0.07, 0.955, f"n = {n}", fontsize=22,
             fontweight="normal", color=MUTED, va="top")
    fig.text(0.93, 0.95, f"L = {side:.9f}", fontsize=13,
             color=MUTED, ha="right", va="top")

    axis_color = "#B9CFE2"
    rotated_color = "#E5AE40"
    for index, (center, corners, square) in enumerate(zip(centers, vertices, layout), start=1):
        angle = float(square[2])
        axis_aligned = abs(math.sin(2 * angle)) < 1e-8
        color = axis_color if axis_aligned else rotated_color
        ax.add_patch(Polygon(
            corners, closed=True, facecolor=color, edgecolor=INK,
            linewidth=0.75, joinstyle="miter", zorder=3,
        ))
        if labels:
            ax.text(center[0], center[1], str(index), fontsize=6.7,
                    color=INK, ha="center", va="center", zorder=4)

    ax.add_patch(Rectangle(
        (0, 0), side, side, fill=False, edgecolor=INK, linewidth=2.0, zorder=5,
    ))
    ax.set_xlim(-0.18, side + 0.18)
    ax.set_ylim(-0.18, side + 0.18)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(0, math.floor(side) + 1, 1))
    ax.set_yticks(np.arange(0, math.floor(side) + 1, 1))
    ax.grid(color="#D9DDD7", linewidth=0.65, linestyle="--", zorder=0)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.075, right=0.95, top=0.88, bottom=0.07)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor=BACKGROUND)
    plt.close(fig)
    print(f"wrote {output}")
    print(f"n={n} valid={result.valid} side={result.side_length} squares={len(layout)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--n", type=int, default=51)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--no-labels", action="store_true")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    export_layout(args.input, args.n, args.output, args.dpi, not args.no_labels)


if __name__ == "__main__":
    main()
