"""Strict official-form sum scoring for every puzzle n=1..200."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parent
PUZZLE_SIZES = tuple(range(1, 201))


def score_layouts(layouts: Mapping[str, Sequence[Sequence[object]]]) -> dict[str, object]:
    """Return the unweighted sum of official per-n scores.

    Valid layouts use max(0, side / sqrt(n) - 1). Missing and invalid layouts
    receive the grid fallback score ceil(sqrt(n)) / sqrt(n) - 1.
    """
    allowed = {str(n) for n in PUZZLE_SIZES}
    extra = layouts.keys() - allowed
    if extra:
        raise ValueError(f"results contain n values outside 1..200: {sorted(extra, key=int)}")

    results = []
    total_score = 0.0
    for n in PUZZLE_SIZES:
        key = str(n)
        result = evaluate_layout(n, layouts[key]) if key in layouts else None
        valid = result is not None and result.valid
        target_side = math.sqrt(n)
        if valid:
            side = float(result.side_length)
            gap = float(result.score)
            reason = result.reason
        else:
            side = float(math.ceil(target_side))
            gap = side / target_side - 1.0
            reason = "missing" if result is None else result.reason
        total_score += gap
        results.append({
            "n": n,
            "valid": valid,
            "side_length": side,
            "target_side_length": target_side,
            "gap": gap,
            "reason": reason,
        })
    return {
        "total_score": total_score,
        "valid_puzzles": sum(item["valid"] for item in results),
        "puzzle_count": len(results),
        "objective": "official_sum_1_200",
        "results": results,
    }


def score_file(result_path: str | Path = ROOT / "search/result.json") -> dict[str, object]:
    return score_layouts(json.loads(Path(result_path).read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=ROOT / "search/result.json")
    parser.add_argument("--output", type=Path, help="also write the full JSON report here")
    arguments = parser.parse_args()
    report = score_file(arguments.results)
    if arguments.output:
        arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        f"total_score={report['total_score']:.12f} "
        f"valid={report['valid_puzzles']}/{report['puzzle_count']} "
        "objective=official_sum_1_200 (lower is better)"
    )


if __name__ == "__main__":
    main()
