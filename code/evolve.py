"""Population-based DeepSeek-guided evolution of search/algorithm.py."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import difflib
import json
import os
import random
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA = PROJECT_ROOT / "data"
ALGORITHM = ROOT / "search/algorithm.py"
INCUMBENTS = ROOT / "search/incumbents.json"
EVOLUTION = PROJECT_ROOT / "results/evolution_full_200"
BEST = EVOLUTION / "best_algorithm.py"
BEST_LAYOUTS = EVOLUTION / "best_layouts.json"
HISTORY = EVOLUTION / "history.jsonl"
POPULATION = EVOLUTION / "population.json"
AIM = DATA / "aim.json"
PER_N_BUDGET = 10
FULL_PUZZLES = list(range(1, 201))
MAX_LOG_BYTES = 2_000_000
MAX_SOURCE_CHARS = 100_000
SCREENING_TOP_N = 10
SCREENING_ROTATING_N = 4
OFFSPRING_ROLES = ("default", "crossover", "invent", "moonshot")
ROLE_INSTRUCTIONS = {
    "default": (
        "Improve the parent algorithm using its measured fitness and recent failures. "
        "Make a focused change that is likely to improve packing quality without sacrificing robustness."
    ),
    "crossover": (
        "Recombine parent A and parent B into one coherent hybrid algorithm. Identify complementary "
        "construction, search, repair, and certification ideas in both parents, then integrate the best "
        "compatible ideas into actual execution paths. Do not merely concatenate the programs, rename "
        "functions, or choose one parent verbatim. You may rewrite interfaces to make the hybrid clean."
    ),
    "invent": (
        "Create and actually use a new reusable primitive that is absent from the parent, such as a new "
        "construction, neighborhood, representation, constraint repair, or global-to-local operator. "
        "Integrate it into the search rather than leaving dead code. Seek new packing structures, not "
        "parameter-only tuning of the incumbent search."
    ),
    "moonshot": (
        "Make a high-risk, high-reward structural change. Explore a substantially different constructive "
        "or global search strategy, or a genuinely new hybrid, instead of only perturbing the previous "
        "best layouts or tuning constants. It is acceptable to replace much of the parent, but retain the "
        "strict validity, incumbent preservation, and per-n time-budget contracts."
    ),
}
ROLE_TEMPERATURES = {"default": 0.7, "crossover": 0.9, "invent": 1.0, "moonshot": 1.2}
SYSTEM_PROMPT = """You evolve Python algorithms for the Squares in Squares geometry task.
For every integer n from 1 through 200, place n non-overlapping unit squares in the
smallest possible axis-aligned square container. Each output square is [x, y, angle]: its center coordinates
and rotation in radians. Container side length is the largest span of all rotated vertices.

The algorithm runs as search/algorithm.py and must write search/result.json as
{n_string: [[x, y, angle], ...]}. It can resume from its own search/incumbents.json and
must save the best valid layout per n back to that file. Only search/ is writable.
search/result.json must contain exactly the single requested sys.argv[1] key, never all incumbents.
Write search/stats.json with per-phase calls, exceptions, valid seeds, accepted improvements,
elapsed seconds, and final best side. Use np.random.default_rng(int(os.environ.get('SEARCH_SEED', '0'))).
When SEARCH_COLD_START=1 for a selected n, ignore its cached layout for initialization but still
preserve valid incumbents when writing. Invent and moonshot candidates must reserve at least 35%
of their wall budget for genuinely new primitives before legacy local search.
Fitness is the unweighted sum over all 200 puzzles of max(0, side / sqrt(n) - 1);
lower is better. Missing, invalid, timed-out, and skipped layouts receive the grid penalty
ceil(sqrt(n)) / sqrt(n) - 1. The legacy puzzles.json subset and aim.json target sides
are not used by this objective. record.json and aim.json remain masked in the sandbox and
must never be read by generated algorithms. Selected aim layouts are shown only to you,
the LLM, as structural references. Analyze their row patterns, orientation fields,
symmetry, contacts, and reusable motifs, then write parameterized algorithms that can
approach those structures. Never copy, initialize from, perturb, or embed reference
coordinates. The independent seed starts from a grid and uses shrink-shake-relax with L-BFGS-B. Preserve a valid incumbent for every n and certify
every candidate. Each invocation receives one n in sys.argv[1] and has a hard 10-second
wall-clock budget; do not add resource loops or change that budget. Preserve other n values
when updating incumbents. Do not embed layout data in the source.
The objective always sums all n directly, without any puzzle-weight mechanism. Keep source under
100000 characters and avoid duplicated implementations or silent blanket exception handlers.
If one n exceeds the 10-second controller limit, that n and every larger n are not scored
from incumbents: they are treated as missing and receive the grid penalty. Improve the
actual search rather than the evaluator or reported score. Return only the
complete replacement Python source, without Markdown fences."""


def extract_source(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines[1:]).strip()
    return text + "\n"


def validate_source(source: str) -> None:
    compile(source, str(ALGORITHM), "exec")


def sample_offspring_roles(count: int, rng: random.Random) -> list[str]:
    """Sample balanced, shuffled role cycles; start with a conventional mutation."""
    if count < 0:
        raise ValueError("offspring count must be non-negative")
    roles = []
    while len(roles) < count:
        cycle = list(OFFSPRING_ROLES)
        rng.shuffle(cycle)
        if not roles:
            cycle.remove("default")
            cycle.insert(0, "default")
        roles.extend(cycle)
    return roles[:count]


def source_distance(left: str, right: str) -> float:
    """Return AST-shape distance in [0, 1], ignoring names and formatting."""
    def fingerprint(source: str) -> Counter:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return Counter(source.split())
        ignored = (ast.expr_context, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
        return Counter(type(node).__name__ for node in ast.walk(tree) if not isinstance(node, ignored))

    first, second = fingerprint(left), fingerprint(right)
    keys = first.keys() | second.keys()
    union = sum(max(first[key], second[key]) for key in keys)
    if not union:
        return 0.0
    intersection = sum(min(first[key], second[key]) for key in keys)
    return 1.0 - intersection / union


def prune_population(population: list[dict], max_size: int, protected_id: str | None = None) -> list[dict]:
    """Keep the incumbent and elites, then fill slots with diverse candidates."""
    if len(population) <= max_size:
        return population
    ranked = sorted(population, key=lambda entry: entry["report"]["total_score"])
    elite_count = max(1, max_size // 3)
    protected = next((entry for entry in ranked if entry["id"] == protected_id), None)
    selected = [protected] if protected is not None else []
    selected.extend(
        entry for entry in ranked if entry is not protected and len(selected) < elite_count
    )
    remaining = [entry for entry in ranked if entry not in selected]
    while remaining and len(selected) < max_size:
        def diversity(entry: dict) -> float:
            return min(source_distance(entry["source"], other["source"]) for other in selected)

        chosen = max(remaining, key=lambda entry: (diversity(entry), -entry["report"]["total_score"]))
        selected.append(chosen)
        remaining.remove(chosen)
    return sorted(selected, key=lambda entry: entry["report"]["total_score"])


def select_parents(
    population: list[dict], role: str, best_id: str, rng: random.Random
) -> list[dict]:
    """Select quality-aware parents while rewarding distance from the incumbent."""
    if not population:
        raise ValueError("cannot select parents from an empty population")
    ranked = sorted(population, key=lambda entry: entry["report"]["total_score"])
    best = next((entry for entry in population if entry["id"] == best_id), ranked[0])
    if role == "default" or len(population) == 1:
        return [best]
    if role == "crossover":
        alternatives = [entry for entry in ranked if entry["source"] != best["source"]]
        if not alternatives:
            return [best]
        weights = [
            (1.0 / (ranked.index(entry) + 1))
            * (0.2 + source_distance(best["source"], entry["source"]))
            for entry in alternatives
        ]
        return [best, rng.choices(alternatives, weights=weights, k=1)[0]]

    # Novel operators need not start from the current elite: a slightly worse but
    # structurally different program can contain useful genetic material.
    novelty_power = 2.0 if role == "moonshot" else 1.0
    weights = [
        (1.0 / (ranked.index(entry) + 1))
        * (0.05 + source_distance(best["source"], entry["source"])) ** novelty_power
        for entry in ranked
    ]
    return [rng.choices(ranked, weights=weights, k=1)[0]]


def save_population(population: list[dict]) -> None:
    metadata = []
    for entry in population:
        item = {key: value for key, value in entry.items() if key not in {"source", "report"}}
        item.update(
            score=entry["report"]["total_score"],
            valid=entry["report"]["valid_puzzles"],
            source_lines=len(entry["source"].splitlines()),
        )
        metadata.append(item)
    POPULATION.write_text(json.dumps(metadata, indent=2) + "\n")


def improved_sizes(previous: dict, candidate: dict) -> set[int]:
    old = {item["n"]: item for item in previous["results"]}
    return {
        item["n"]
        for item in candidate["results"]
        if item["valid"]
        and item["side_length"] < old[item["n"]]["side_length"] - 1e-12
    }


def print_source_diff(old: str, new: str) -> None:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "best", "candidate", lineterm=""))
    print("[candidate] source diff (first 200 lines):", flush=True)
    print("\n".join(lines[:201]) if lines else "  no source change", flush=True)


def print_report(report: dict, previous: dict | None = None) -> None:
    print(
        f"[score] total={report['total_score']:.12f} valid={report['valid_puzzles']}/{report['puzzle_count']}",
        flush=True,
    )
    if report.get("stopped_early"):
        print(f"[score] partial run: timeout_n={report['timeout_n']} skipped_n={report['skipped_n']}", flush=True)
    worst = sorted(report["results"], key=lambda item: item["gap"], reverse=True)[:5]
    for item in worst:
        print(
            f"  n={item['n']} gap={item['gap']:.9g} side={item['side_length']:.9g} "
            f"area_lower_bound={item['target_side_length']:.9g} valid={item['valid']} reason={item['reason']}",
            flush=True,
        )
    if previous:
        old = {item["n"]: item["gap"] for item in previous["results"]}
        changes = sorted(report["results"], key=lambda item: abs(item["gap"] - old[item["n"]]), reverse=True)[:5]
        print("[score] largest gap changes (candidate - best):", flush=True)
        for item in changes:
            print(f"  n={item['n']} delta={item['gap'] - old[item['n']]:+.9g}", flush=True)


def summary(report: dict) -> dict:
    results = sorted(report["results"], key=lambda item: item["gap"], reverse=True)
    worst = [
        {key: item[key] for key in ("n", "valid", "gap", "reason")}
        for item in results[:20]
    ]
    return {
        "total_score": report["total_score"],
        "valid_puzzles": report["valid_puzzles"],
        "puzzle_count": report["puzzle_count"],
        "worst_gaps": worst,
        "runtime": summarize_runtime_stats(report.get("runtime_stats", {})),
    }


def summarize_runtime_stats(runtime_stats: dict) -> dict:
    phases = {}
    exceptions = []
    for n, stat in runtime_stats.items():
        for phase, values in stat.get("phases", {}).items():
            aggregate = phases.setdefault(phase, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})
            for key in ("calls", "valid", "accepted"):
                aggregate[key] += int(values.get(key, 0))
            aggregate["seconds"] += float(values.get("seconds", 0.0))
        for error in stat.get("exceptions", [])[:3]:
            exceptions.append({
                "n": int(n), "phase": error.get("phase"),
                "type": error.get("type"), "message": str(error.get("message", ""))[:160],
            })
    ordered_phases = sorted(phases.items(), key=lambda item: item[1]["seconds"], reverse=True)[:20]
    return {
        "reported_n": len(runtime_stats),
        "phases": {name: values for name, values in ordered_phases},
        "exceptions": exceptions[:15],
    }


def compact_history(history: list[dict]) -> list[dict]:
    fields = (
        "generation", "offspring", "kind", "role", "accepted", "score", "valid",
        "timeout_n", "target_reference_n", "retained_improvements", "screening_n",
        "screening_score", "screening_best", "source_distance_from_parent",
    )
    compact = []
    for event in history[-6:]:
        item = {key: event.get(key) for key in fields if key in event}
        if event.get("feedback"):
            item["feedback"] = str(event["feedback"])[:500]
        compact.append(item)
    return compact


def screening_sizes(report: dict, generation: int) -> list[int]:
    ranked = sorted(report["results"], key=lambda item: item["gap"], reverse=True)
    fixed = [item["n"] for item in ranked[:SCREENING_TOP_N]]
    remaining = sorted(item["n"] for item in ranked if item["n"] not in fixed)
    if not remaining:
        return sorted(fixed)
    offset = (generation * SCREENING_ROTATING_N) % len(remaining)
    rotating = [remaining[(offset + index) % len(remaining)] for index in range(min(SCREENING_ROTATING_N, len(remaining)))]
    return sorted(set(fixed + rotating))


def subset_score(report: dict, sizes: list[int]) -> float:
    selected = set(sizes)
    return sum(item["gap"] for item in report["results"] if item["n"] in selected)


def select_target_references(
    report: dict,
    history: list[dict],
    limit: int = 3,
    aim: dict | None = None,
    generation: int = 1,
    role_index: int = 1,
) -> list[dict]:
    """Mix the largest official bottleneck with rotating aim structures."""
    aim = json.loads(AIM.read_text()) if aim is None else aim

    def make_reference(item: dict, reference: dict | None, aim_gap: float | None) -> dict:
        return {
            "n": item["n"],
            "current_side_length": item["side_length"],
            "official_score": item["gap"],
            "reference_side_length": reference["s"] if reference else None,
            "remaining_side_gap": aim_gap,
            "reference_layout": reference.get("sq") if reference else None,
            "instruction": (
                "Infer a parameterized construction from this reference."
                if reference else
                "No aim layout exists: prioritize this official-score bottleneck and invent a new construction."
            ),
        }

    # The first slot always addresses the largest actual fitness contribution,
    # including n values that have no aim entry.
    official = sorted(report["results"], key=lambda item: item["gap"], reverse=True)
    if not official:
        return []
    first = official[0]
    first_aim = aim.get(str(first["n"]))
    first_gap = (
        (first["side_length"] - float(first_aim["s"])) / float(first_aim["s"])
        if first_aim else None
    )
    selected = [make_reference(first, first_aim, first_gap)]

    candidates = []
    for item in official:
        reference = aim.get(str(item["n"]))
        if not reference or not reference.get("sq") or not 1 <= item["n"] <= 200:
            continue
        target_gap = (item["side_length"] - float(reference["s"])) / float(reference["s"])
        if target_gap > 1e-9 and item["n"] != first["n"]:
            candidates.append((target_gap, item, reference))
    candidates.sort(key=lambda entry: entry[0], reverse=True)
    if candidates:
        offset = (generation + role_index) % len(candidates)
        for index in range(len(candidates)):
            if len(selected) >= limit:
                break
            gap, item, reference = candidates[(offset + index) % len(candidates)]
            selected.append(make_reference(item, reference, gap))
    return selected


def validate_no_embedded_target(source: str, references: list[dict]) -> None:
    """Reject literal copies of reference coordinate rows in generated source."""
    if not references:
        return
    tree = ast.parse(source)
    source_rows = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.List, ast.Tuple)):
            continue
        for element in node.elts:
            try:
                row = ast.literal_eval(element)
            except (ValueError, TypeError, SyntaxError):
                continue
            if (
                isinstance(row, (list, tuple)) and len(row) == 3
                and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in row)
            ):
                source_rows.add(tuple(float(value) for value in row))
    for reference in references:
        layout = reference.get("reference_layout")
        if not layout:
            continue
        target_rows = {tuple(float(value) for value in row) for row in layout}
        matches = len(source_rows & target_rows)
        if matches >= min(4, len(target_rows)):
            raise ValueError(
                f"candidate embeds {matches} coordinate rows from aim n={reference['n']}; "
                "derive a parameterized construction instead"
            )


def request_source(
    source: str,
    report: dict,
    history: list[dict],
    model: str,
    review: bool = False,
    role: str = "default",
    second_source: str | None = None,
    second_report: dict | None = None,
    parent_ids: list[str] | None = None,
    target_references: list[dict] | None = None,
) -> str:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    task = (
        "Review and simplify the algorithm while preserving its search behavior and the per-n contract. "
        "Remove unused imports, dead code, duplicated helpers, redundant comments and unnecessary abstractions. "
        "Do not add features or merely rename everything. The regression score must not get worse and the "
        "replacement must have fewer source lines. Return only complete Python source."
        if review
        else ROLE_INSTRUCTIONS[role]
    )
    prompt = {
        "task": task,
        "role": "review" if review else role,
        "parent_ids": parent_ids or [],
        "parent_a_source": source,
        "parent_a_score": summary(report),
        "recent_attempts": compact_history(history),
    }
    if second_source is not None:
        prompt["parent_b_source"] = second_source
        prompt["parent_b_score"] = summary(second_report)
    if target_references and not review:
        prompt["target_layout_references"] = target_references
        prompt["reference_instructions"] = (
            "These complete aim layouts are structural references, not initialization data. "
            "Infer reusable geometric constructions and algorithmic parameters from them. "
            "Their decimal coordinates may be truncated and are not certified initialization data. "
            "Do not copy their coordinates, embed lookup tables, or locally perturb these layouts."
        )
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.2 if review else ROLE_TEMPERATURES[role],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(prompt)},
            ],
        }
    ).encode()
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    print(
        f"[llm] kind={'review' if review else role} parents={parent_ids or []} "
        f"reference_n={[item['n'] for item in target_references or []]} "
        f"POST {base_url}/chat/completions model={model} source_chars={len(source)} "
        f"parent_score={report['total_score']:.12f}",
        flush=True,
    )
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    ca_file = os.environ.get("SSL_CERT_FILE")
    system_ca = Path("/etc/ssl/certs/ca-certificates.crt")
    if ca_file is None and system_ca.exists():
        ca_file = str(system_ca)
    try:
        with urllib.request.urlopen(request, timeout=120, context=ssl.create_default_context(cafile=ca_file)) as response:
            payload = json.load(response)
        print(f"[llm] HTTP {response.status} usage={payload.get('usage', {})}", flush=True)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"DeepSeek HTTP {error.code}: {detail}") from error
    source = extract_source(payload["choices"][0]["message"]["content"])
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError(f"candidate source is {len(source)} chars; limit is {MAX_SOURCE_CHARS}")
    validate_no_embedded_target(source, target_references or [])
    print(f"[llm] received {len(source)} chars, {len(source.splitlines())} source lines", flush=True)
    return source


def run_command(
    command: list[str], timeout: int, extra_env: dict[str, str] | None = None
) -> tuple[bool, str, bool]:
    print(f"[run] timeout={timeout}s command={' '.join(command)}", flush=True)
    started = time.monotonic()
    with tempfile.TemporaryFile() as log:
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.communicate(timeout=timeout)
            ok = process.returncode == 0
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            ok = False
        log.seek(0, os.SEEK_END)
        size = log.tell()
        log.seek(max(0, size - MAX_LOG_BYTES))
        output = log.read().decode(errors="replace")
        if size > MAX_LOG_BYTES:
            output = f"[log truncated: kept last {MAX_LOG_BYTES} of {size} bytes]\n{output}"
    if timed_out:
        output = f"timeout after {timeout}s\n{output}"
    print(f"[run] ok={ok} exit={process.returncode} elapsed={time.monotonic() - started:.2f}s", flush=True)
    if output.strip():
        print(output.rstrip(), flush=True)
    return ok, output, timed_out


def evaluate_candidate(
    score_timeout: int,
    puzzle_sizes: list[int] | None = None,
    workspace: Path | None = None,
    seed: int = 42,
    role: str = "default",
    exploration_n: set[int] | None = None,
) -> tuple[dict | None, str]:
    workspace = ROOT if workspace is None else workspace
    search = workspace / "search"
    incumbents = search / "incumbents.json"
    result_path = search / "result.json"
    score_path = search / "score.json"
    stats_path = search / "stats.json"
    result_path.unlink(missing_ok=True)
    score_path.unlink(missing_ok=True)
    puzzles = sorted(puzzle_sizes or FULL_PUZZLES)
    starting = json.loads(incumbents.read_text()) if incumbents.exists() else {}
    layouts = {}
    runtime_stats = {}
    outputs = []
    timeout_n = None
    skipped = []
    exploration_n = exploration_n or set()
    for index, n in enumerate(puzzles):
        result_path.unlink(missing_ok=True)
        stats_path.unlink(missing_ok=True)
        print(f"[budget] workspace={workspace.name} n={n} hard_limit={PER_N_BUDGET}s", flush=True)
        extra_env = {
            "SEARCH_SEED": str((seed * 1_000_003 + n) % (2**32)),
            "SEARCH_ROLE": role,
            "SEARCH_COLD_START": "1" if n in exploration_n else "0",
        }
        ok, output, timed_out = run_command(
            [sys.executable, str(workspace / "run_search.py"), str(n)], PER_N_BUDGET, extra_env
        )
        outputs.append(output)
        outputs = outputs[-5:]
        if stats_path.exists():
            try:
                runtime_stats[str(n)] = json.loads(stats_path.read_text())
            except json.JSONDecodeError:
                runtime_stats[str(n)] = {"phases": {}, "exceptions": [{"type": "invalid_stats_json"}]}
        if timed_out:
            timeout_n = n
            remaining = puzzles[index:]
            skipped = remaining[1:]
            current = json.loads(incumbents.read_text()) if incumbents.exists() else {}
            for size in remaining:
                key = str(size)
                if key in starting:
                    current[key] = starting[key]
                else:
                    current.pop(key, None)
                layouts.pop(key, None)
            incumbents.write_text(json.dumps(current))
            message = (
                f"[timeout] workspace={workspace.name} n={n}; scoring it and {len(skipped)} "
                "later n as missing with the grid penalty"
            )
            print(message, flush=True)
            outputs.append(message)
            break
        if not ok:
            return None, "\n".join(outputs)
        fragment = json.loads(result_path.read_text())
        if set(fragment) != {str(n)}:
            return None, f"n={n} returned wrong result keys: {list(fragment)[:20]}"
        layouts.update(fragment)
    result_path.write_text(json.dumps(layouts))
    ok, score_output, _ = run_command(
        [sys.executable, str(workspace / "full_evaluator.py"), "--output", str(score_path)],
        score_timeout,
    )
    outputs.append(score_output)
    outputs = outputs[-5:]
    if not ok:
        return None, "\n".join(outputs)
    report = json.loads(score_path.read_text())
    report.update({
        "stopped_early": timeout_n is not None,
        "timeout_n": timeout_n,
        "skipped_n": skipped,
        "runtime_stats": runtime_stats,
        "evaluated_n": puzzles,
        "seed": seed,
        "role": role,
    })
    score_path.write_text(json.dumps(report, indent=2) + "\n")
    return report, "\n".join(outputs)


def prepare_workspace(workspace: Path, source: str, layouts: bytes) -> None:
    if workspace.exists():
        shutil.rmtree(workspace)
    search = workspace / "search"
    search.mkdir(parents=True)
    for name in ("run_search.py", "evaluator.py", "full_evaluator.py"):
        shutil.copy2(ROOT / name, workspace / name)
    for name in ("record.json", "aim.json", "puzzles.json", "weights.json"):
        shutil.copy2(DATA / name, workspace / name)
    shutil.copytree(ROOT / "squares_metric", workspace / "squares_metric")
    (search / "algorithm.py").write_text(source)
    # Candidates still replace only algorithm.py; shared module versions are
    # copied transactionally into every isolated workspace.
    for support in sorted((ROOT / "search").glob("packing_*.py")):
        shutil.copy2(support, search / support.name)
    (search / "incumbents.json").write_bytes(layouts)
    if (ROOT / "search/blocks.json").exists():
        shutil.copy2(ROOT / "search/blocks.json", search / "blocks.json")
    uid = os.environ.get("SEARCH_UNPRIVILEGED_UID")
    if uid is not None and os.geteuid() == 0:
        for path in [search, *search.iterdir()]:
            shutil.chown(path, user=int(uid), group=int(uid))


def execute_isolated(
    source: str,
    path: Path,
    parent_source: str,
    best_report: dict,
    score_timeout: int,
    puzzle_sizes: list[int] | None,
    seed: int,
    role: str,
    exploration_n: set[int],
) -> tuple[dict, str, Path]:
    workspace = EVOLUTION / "workspaces" / path.stem
    if not workspace.exists():
        prepare_workspace(workspace, source, BEST_LAYOUTS.read_bytes())
    path.write_text(source)
    print(f"[candidate] saved={path} workspace={workspace}", flush=True)
    print_source_diff(parent_source, source)
    validate_source(source)
    (workspace / "search/algorithm.py").write_text(source)
    report, output = evaluate_candidate(
        score_timeout, puzzle_sizes, workspace, seed, role, exploration_n
    )
    if report is None:
        raise RuntimeError(output[-4000:])
    print_report(report, best_report)
    return report, output, workspace


def execute_source(source: str, path: Path, best_report: dict, score_timeout: int) -> tuple[dict, str]:
    path.write_text(source)
    print(f"[candidate] saved to {path}", flush=True)
    print_source_diff(ALGORITHM.read_text(), source)
    validate_source(source)
    print("[compile] syntax OK; installing candidate", flush=True)
    ALGORITHM.write_text(source)
    report, output = evaluate_candidate(score_timeout)
    if report is None:
        raise RuntimeError(output[-4000:])
    print_report(report, best_report)
    return report, output


def append_history(event: dict) -> None:
    with HISTORY.open("a") as file:
        file.write(json.dumps(event) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--iterations", type=int, default=10, help="number of generations")
    parser.add_argument("--offspring", type=int, default=4, help="LLM-generated programs per generation")
    parser.add_argument("--population-size", type=int, default=12, help="elite plus diverse parent archive size")
    parser.add_argument("--workers", type=int, default=4, help="parallel offspring generation and evaluation workers")
    parser.add_argument("--seed", type=int, help="random seed for roles and genetic parent selection")
    parser.add_argument("--timeout", type=int, default=600, help="seconds allowed for final scoring")
    arguments = parser.parse_args()
    if not ALGORITHM.exists():
        parser.error("search/algorithm.py is missing")
    if arguments.offspring < 1:
        parser.error("--offspring must be at least 1")
    if arguments.population_size < 2:
        parser.error("--population-size must be at least 2")
    if arguments.workers < 1:
        parser.error("--workers must be at least 1")

    seed = arguments.seed if arguments.seed is not None else time.time_ns()
    rng = random.Random(seed)
    print(
        f"[setup] model={arguments.model} generations={arguments.iterations} "
        f"offspring={arguments.offspring} workers={arguments.workers} "
        f"population_size={arguments.population_size} seed={seed} "
        f"per_n_budget={PER_N_BUDGET}s score_timeout={arguments.timeout}s algorithm={ALGORITHM}",
        flush=True,
    )
    EVOLUTION.mkdir(exist_ok=True)
    (EVOLUTION / "candidates").mkdir(exist_ok=True)
    run_id = str(time.time_ns())
    best_source = ALGORITHM.read_text()
    if BEST_LAYOUTS.exists():
        INCUMBENTS.write_bytes(BEST_LAYOUTS.read_bytes())
        print(f"[setup] restored previous layouts from {BEST_LAYOUTS}", flush=True)
    best_report, output = evaluate_candidate(arguments.timeout)
    if best_report is None or not INCUMBENTS.exists():
        raise RuntimeError(f"initial algorithm failed or did not write incumbents:\n{output}")
    BEST.write_text(best_source)
    BEST_LAYOUTS.write_bytes(INCUMBENTS.read_bytes())
    print_report(best_report)
    best_score = best_report["total_score"]
    best_id = "initial"
    population = [{
        "id": best_id,
        "generation": 0,
        "offspring": 0,
        "role": "seed",
        "parents": [],
        "accepted": True,
        "candidate": str(BEST.relative_to(PROJECT_ROOT)),
        "source": best_source,
        "report": best_report,
    }]
    save_population(population)
    history = [{"iteration": 0, "generation": 0, "score": best_score, "valid": best_report["valid_puzzles"]}]
    append_history({"run_id": run_id, **history[0]})
    print(f"initial score={best_score:.12f}", flush=True)

    for iteration in range(1, arguments.iterations + 1):
        generation_started = time.monotonic()
        roles = sample_offspring_roles(arguments.offspring, rng)
        generation_improved = set()
        print(
            f"\n{'=' * 20} generation {iteration}/{arguments.iterations} roles={roles} {'=' * 20}",
            flush=True,
        )

        jobs = []
        for offspring, requested_role in enumerate(roles, 1):
            parents = select_parents(population, requested_role, best_id, rng)
            role = requested_role
            if role == "crossover" and len(parents) < 2:
                role = "default"
                parents = select_parents(population, role, best_id, rng)
            parent_ids = [parent["id"] for parent in parents]
            candidate_path = EVOLUTION / "candidates" / f"{run_id}-{iteration:04d}-{offspring:02d}-{role}.py"
            target_references = select_target_references(
                parents[0]["report"], history, generation=iteration, role_index=offspring
            )
            exploration_n = (
                {target_references[0]["n"]} if role in {"invent", "moonshot"} and target_references else set()
            )
            jobs.append({
                "offspring": offspring,
                "requested_role": requested_role,
                "role": role,
                "parents": parents,
                "parent_ids": parent_ids,
                "candidate_path": candidate_path,
                "target_references": target_references,
                "exploration_n": exploration_n,
                "seed": (seed + iteration * 1009 + offspring * 97) % (2**31),
            })
            print(
                f"[offspring] generation={iteration} index={offspring}/{len(roles)} role={role} "
                f"parents={parent_ids} reference_n={[x['n'] for x in target_references]} "
                f"cold_start={sorted(exploration_n)}",
                flush=True,
            )

        def run_offspring(job: dict) -> dict:
            started = time.monotonic()
            candidate_source = None
            screen_report = None
            screening = screening_sizes(best_report, iteration)
            try:
                parents = job["parents"]
                candidate_source = request_source(
                    parents[0]["source"], parents[0]["report"], history, arguments.model,
                    role=job["role"],
                    second_source=parents[1]["source"] if len(parents) > 1 else None,
                    second_report=parents[1]["report"] if len(parents) > 1 else None,
                    parent_ids=job["parent_ids"], target_references=job["target_references"],
                )
                screen_report, output, workspace = execute_isolated(
                    candidate_source, job["candidate_path"], parents[0]["source"], best_report,
                    arguments.timeout, screening, job["seed"], job["role"], job["exploration_n"],
                )
                screen_score = subset_score(screen_report, screening)
                screen_best = subset_score(best_report, screening)
                if screen_report["stopped_early"] or screen_score >= screen_best - 1e-12:
                    return {
                        **job, "candidate_source": candidate_source, "report": None,
                        "screen_report": screen_report, "screening_n": screening,
                        "screening_score": screen_score, "screening_best": screen_best,
                        "output": f"screening did not improve: {screen_score:.12g} >= {screen_best:.12g}; "
                                  f"runtime={summarize_runtime_stats(screen_report.get('runtime_stats', {}))}",
                        "elapsed": time.monotonic() - started,
                    }
                report, full_output, workspace = execute_isolated(
                    candidate_source, job["candidate_path"], parents[0]["source"], best_report,
                    arguments.timeout, None, job["seed"], job["role"], job["exploration_n"],
                )
                return {
                    **job, "candidate_source": candidate_source, "report": report,
                    "screen_report": screen_report, "screening_n": screening,
                    "screening_score": screen_score, "screening_best": screen_best,
                    "output": full_output, "workspace": workspace, "elapsed": time.monotonic() - started,
                }
            except Exception as error:
                print(f"[candidate] role={job['role']} failed: {error}", flush=True)
                return {
                    **job, "candidate_source": candidate_source, "report": None,
                    "screen_report": screen_report, "screening_n": screening,
                    "output": str(error), "elapsed": time.monotonic() - started,
                }

        # All parents and incumbents are frozen while independent workspaces run in parallel.
        with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
            results = list(executor.map(run_offspring, jobs))

        for result in results:
            offspring = result["offspring"]
            role = result["role"]
            parents = result["parents"]
            parent_ids = result["parent_ids"]
            candidate_path = result["candidate_path"]
            candidate_source = result["candidate_source"]
            target_references = result["target_references"]
            report = result["report"]
            screen_report = result.get("screen_report")
            output = result["output"]
            accepted = report is not None and report["total_score"] < best_score
            retained = improved_sizes(best_report, report) if accepted else set()
            generation_improved.update(retained)
            if accepted:
                best_source = candidate_source
                best_report = report
                best_score = report["total_score"]
                best_id = candidate_path.stem
                BEST.write_text(best_source)
                BEST_LAYOUTS.write_bytes((result["workspace"] / "search/incumbents.json").read_bytes())
            ALGORITHM.write_text(best_source)
            INCUMBENTS.write_bytes(BEST_LAYOUTS.read_bytes())

            if report is not None:
                population.append({
                    "id": candidate_path.stem,
                    "generation": iteration,
                    "offspring": offspring,
                    "role": role,
                    "requested_role": result["requested_role"],
                    "parents": parent_ids,
                    "accepted": accepted,
                    "candidate": str(candidate_path.relative_to(PROJECT_ROOT)),
                    "source": candidate_source,
                    "report": report,
                })
                population = prune_population(population, arguments.population_size, protected_id=best_id)

            event = {
                "run_id": run_id,
                "iteration": iteration,
                "generation": iteration,
                "offspring": offspring,
                "kind": "search",
                "role": role,
                "requested_role": result["requested_role"],
                "parents": parent_ids,
                "target_reference_n": [item["n"] for item in target_references],
                "candidate": str(candidate_path.relative_to(PROJECT_ROOT)),
                "accepted": accepted,
                "source_distance_from_parent": (
                    source_distance(parents[0]["source"], candidate_source)
                    if candidate_source is not None else None
                ),
                "retained_improvements": sorted(retained),
                "screening_n": result.get("screening_n"),
                "screening_score": result.get("screening_score"),
                "screening_best": result.get("screening_best"),
                "stopped_early": report.get("stopped_early", False) if report else bool(screen_report and screen_report["stopped_early"]),
                "timeout_n": report.get("timeout_n") if report else screen_report.get("timeout_n") if screen_report else None,
                "score": report["total_score"] if report else None,
                "valid": report["valid_puzzles"] if report else 0,
                "feedback": "" if report else output[-4000:],
                "elapsed": result["elapsed"],
            }
            history.append(event)
            append_history(event)
            reason = (
                "strict full-score improvement" if accepted
                else f"full score did not improve best={best_score:.12f}" if report
                else output[-500:]
            )
            print(
                f"[decision] role={role} accepted={accepted} reason={reason}; "
                f"elapsed={result['elapsed']:.2f}s",
                flush=True,
            )

        # The full objective is a direct sum with no puzzle-weight mechanism.
        population = prune_population(population, arguments.population_size, protected_id=best_id)
        save_population(population)
        print(
            f"[objective] official_sum_1_200 retained_improvements={sorted(generation_improved)}",
            flush=True,
        )

        if iteration % 5 == 0:
            print(f"\n{'=' * 24} code review after generation {iteration} {'=' * 24}", flush=True)
            review_path = EVOLUTION / "candidates" / f"{run_id}-review-{iteration:04d}.py"
            review_parent_id = best_id
            try:
                review_source = request_source(best_source, best_report, history, arguments.model, review=True)
                review_report, review_output = execute_source(
                    review_source, review_path, best_report, arguments.timeout
                )
            except Exception as error:
                review_report = None
                review_output = str(error)
                print(f"[review] failed: {error}", flush=True)

            old_lines = len(best_source.splitlines())
            new_lines = len(review_source.splitlines()) if review_report else old_lines
            review_accepted = (
                review_report is not None
                and new_lines < old_lines
                and review_report["total_score"] <= best_score + 1e-12
                and review_report["valid_puzzles"] >= best_report["valid_puzzles"]
            )
            if review_accepted:
                best_source = review_source
                best_report = review_report
                best_score = review_report["total_score"]
                best_id = review_path.stem
                BEST.write_text(best_source)
                BEST_LAYOUTS.write_bytes(INCUMBENTS.read_bytes())
                population.append({
                    "id": best_id,
                    "generation": iteration,
                    "offspring": 0,
                    "role": "review",
                    "parents": [review_parent_id],
                    "accepted": True,
                    "candidate": str(review_path.relative_to(PROJECT_ROOT)),
                    "source": best_source,
                    "report": best_report,
                })
                population = prune_population(
                    population, arguments.population_size, protected_id=best_id
                )
                save_population(population)
            else:
                ALGORITHM.write_text(best_source)
                INCUMBENTS.write_bytes(BEST_LAYOUTS.read_bytes())
            review_event = {
                "run_id": run_id,
                "iteration": iteration,
                "generation": iteration,
                "kind": "review",
                "role": "review",
                "parents": [review_parent_id],
                "candidate": str(review_path.relative_to(PROJECT_ROOT)),
                "accepted": review_accepted,
                "stopped_early": review_report.get("stopped_early", False) if review_report else False,
                "timeout_n": review_report.get("timeout_n") if review_report else None,
                "score": review_report["total_score"] if review_report else None,
                "valid": review_report["valid_puzzles"] if review_report else 0,
                "lines_before": old_lines,
                "lines_after": new_lines,
                "feedback": "" if review_report else review_output[-4000:],
            }
            history.append(review_event)
            append_history(review_event)
            print(
                f"[review] accepted={review_accepted} lines={old_lines}->{new_lines} "
                f"score={review_event['score']} best={best_score:.12f}",
                flush=True,
            )

        print(
            f"[generation] completed={iteration} best={best_score:.12f} "
            f"population={len(population)} elapsed={time.monotonic() - generation_started:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
