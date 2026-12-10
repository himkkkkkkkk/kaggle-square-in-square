"""Modular square-packing search entry point and strict acceptance policy."""
import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np

# Support both `python search/algorithm.py` and importlib-based unit tests.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import packing_core as _core
from packing_core import *
from packing_constructors import *
from packing_optimizers import *

# Backward-compatible patch point used by the original public tests.
def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    _core.cKDTree = cKDTree
    return _core.neighbor_pairs(layout, radius=radius, max_pairs=max_pairs)

INCUMBENTS = Path(__file__).with_name("incumbents.json")

RESULT = Path(__file__).with_name("result.json")

STATS_PATH = Path(__file__).with_name("stats.json")

SMALL_GAP_NS = frozenset((2, 3, 5, 6, 10, 11, 12, 17, 18, 19))

# Narrow set where a randomized target-side constructor is allowed to add
# at most one extra certified seed.  This includes the residual small gaps
# plus n=50, the only n that improved in the validated frame-gate contrast.
RANDOM_TARGET_NS = frozenset((5, 6, 10, 11, 12, 17, 18, 19, 50))

def rotated_grid_seed(n, rng, mode=0):
    """Generate a valid seed by rotating grid squares and expanding until disjoint."""
    try:
        base = center_layout(grid_layout(n))
    except Exception:
        return None
    if not isinstance(base, np.ndarray):
        base = np.asarray(base, dtype=float)
    if base.ndim != 2 or base.shape != (n, 3) or not np.all(np.isfinite(base)):
        return None
    centers = base[:, :2].copy()
    mean = centers.mean(axis=0)
    rel = centers - mean
    idx = np.arange(n)
    if mode == 0:
        ang = (idx % 2) * (math.pi / 4.0)
    elif mode == 1:
        ang = (idx % 2) * (-math.pi / 4.0)
    elif mode == 2:
        m = max(1, int(math.sqrt(n)))
        ang = ((idx // m) % 2) * (math.pi / 4.0)
    elif mode == 3:
        ang = (idx % 4) * (math.pi / 4.0)
    elif mode == 4:
        ang = (idx % 4) * (-math.pi / 4.0)
    else:
        choices = np.array([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0])
        ang = rng.choice(choices, size=n)
    for f in np.linspace(1.0, 4.0, 25):
        arr = np.column_stack([mean + rel * f, ang])
        try:
            arr = center_layout(wrap_angles(arr))
        except Exception:
            return None
        if is_overlap_free(arr, tol=1e-6):
            return arr
    return None

def row_rotated_seed(n, rng, variant=0):
    """Row-balanced constructor with alternating row shifts and small rotations.

    This is a compact, parameterized seed family for the small-n gaps.  It
    intentionally uses only row/column counts and angle/shift parameters; the
    expansion loop certifies separation before the seed is handed to a local
    optimizer.
    """
    try:
        if n < 4 or n > 28:
            return None
        m = math.isqrt(n)
        candidates = []
        for c in (m, m + 1, m + 2, m - 1):
            c = int(c)
            if 2 <= c <= n and c not in candidates:
                candidates.append(c)
        if not candidates:
            return None
        col_count = candidates[variant % len(candidates)]
        if variant % 2 == 0:
            counts = []
            rem = n
            while rem > 0:
                k = min(col_count, rem)
                counts.append(k)
                rem -= k
        else:
            rows = int(math.ceil(n / float(col_count)))
            base = n // rows
            extra = n % rows
            counts = [base + (1 if r < extra else 0) for r in range(rows)]
            counts = [k for k in counts if k > 0]
        if sum(counts) != n or not counts:
            return None

        theta_base = [math.pi / 12.0, math.pi / 10.0, math.pi / 8.0,
                      math.pi / 6.0, math.pi / 4.0][variant % 5]
        if variant % 2:
            theta_base = -theta_base
        xstep = [1.0, 0.92, 1.06, 0.86, 0.98][variant % 5]
        ystep = [1.0, 0.90, 0.82, 0.94, 0.86][variant % 5]
        shift_base = [0.0, 0.22, 0.35, 0.50, 0.18][variant % 5]
        if variant % 3 == 2:
            shift_base = -shift_base

        centers = []
        row_ids = []
        col_ids = []
        y = 0.0
        for r, k in enumerate(counts):
            if k <= 0:
                continue
            x0 = -0.5 * (k - 1) * xstep
            shift = shift_base if (r % 2) else 0.0
            if variant % 4 == 3:
                shift += 0.12 * ((r % 3) - 1)
            for j in range(k):
                centers.append([x0 + j * xstep + shift, y])
                row_ids.append(r)
                col_ids.append(j)
            y += ystep
        if len(centers) != n:
            return None
        centers = np.asarray(centers, dtype=float)
        centers -= centers.mean(axis=0)
        row_ids = np.asarray(row_ids, dtype=int)
        col_ids = np.asarray(col_ids, dtype=int)
        idx = np.arange(n)

        pattern = variant % 6
        if pattern == 0:
            ang = theta_base * np.where(row_ids % 2 == 0, 1.0, -1.0)
        elif pattern == 1:
            ang = theta_base * np.where(idx % 2 == 0, 1.0, -1.0)
        elif pattern == 2:
            ang = theta_base * np.where(row_ids % 2 == 0, 1.0, 0.0)
        elif pattern == 3:
            ang = theta_base * np.where(col_ids % 2 == 0, -1.0, 1.0)
        elif pattern == 4:
            choices = np.array([-theta_base, 0.0, theta_base])
            ang = rng.choice(choices, size=n)
        else:
            jitter = rng.uniform(-0.035, 0.035, size=n)
            ang = theta_base * np.where((row_ids + col_ids) % 2 == 0, 1.0, -1.0)
            ang = ang + jitter

        for f in np.linspace(0.82, 3.05, 57):
            arr = np.column_stack([centers * f, ang])
            try:
                arr = center_layout(wrap_angles(arr))
            except Exception as error:
                record_exception("row_rotated_seed_prepare", error)
                return None
            if arr.ndim == 2 and arr.shape == (n, 3) and is_overlap_free(arr, tol=1e-6):
                return arr
        return None
    except Exception as error:
        record_exception("row_rotated_seed", error)
        return None

def small_gap_seed(n, rng, variant=0):
    """Narrow row/column-shift seed family for the largest small-n gaps.

    Only active for a fixed tiny set of n.  The family is parameterized by
    integer row counts and a few angle/stagger choices; feasibility is always
    certified by is_overlap_free before the seed can be ingested.
    """
    try:
        if n not in SMALL_GAP_NS:
            return None
        m = math.isqrt(n)
        choices = []
        for c in (m, m + 1, max(1, m - 1), m + 2):
            c = int(c)
            if 1 <= c <= n and c not in choices:
                choices.append(c)
        if not choices:
            return None
        col_count = choices[variant % len(choices)]
        rows = int(math.ceil(n / float(col_count)))
        if variant % 3 == 0:
            counts = []
            rem = n
            while rem > 0:
                k = min(col_count, rem)
                counts.append(k)
                rem -= k
        else:
            base = n // rows
            extra = n % rows
            counts = [base + (1 if r < extra else 0) for r in range(rows)]
            counts = [k for k in counts if k > 0]
        if sum(counts) != n or not counts:
            return None

        theta = [math.pi / 12.0, -math.pi / 12.0,
                 math.pi / 8.0, -math.pi / 8.0,
                 math.pi / 6.0, -math.pi / 6.0,
                 math.pi / 4.0, -math.pi / 4.0][variant % 8]
        xstep = [1.0, 0.96, 1.04, 0.90, 1.08, 0.88][variant % 6]
        ystep = [1.0, 0.94, 1.06, 0.90, 1.08, 0.86][variant % 6]
        shift = [0.0, 0.50 * xstep, -0.50 * xstep,
                 0.35 * xstep, -0.35 * xstep, 0.22 * xstep][variant % 6]
        col_shift = [0.0, 0.18, -0.18, 0.32, -0.32][variant % 5]

        centers = []
        row_ids = []
        col_ids = []
        y = 0.0
        for r, k in enumerate(counts):
            if k <= 0:
                continue
            x0 = -0.5 * (k - 1) * xstep
            dx = shift if (r % 2) else 0.0
            if variant % 4 == 1:
                dx += 0.12 * ((r % 3) - 1)
            for j in range(k):
                x = x0 + j * xstep + dx + col_shift * ((j % 3) - 1)
                yy = y
                if variant % 5 == 2:
                    yy += 0.06 * ((j % 2) - 0.5)
                centers.append([x, yy])
                row_ids.append(r)
                col_ids.append(j)
            y += ystep
        if len(centers) != n:
            return None

        centers = np.asarray(centers, dtype=float)
        centers -= centers.mean(axis=0)
        row_ids = np.asarray(row_ids, dtype=int)
        col_ids = np.asarray(col_ids, dtype=int)
        idx = np.arange(n)

        mode = variant % 7
        if mode == 0:
            ang = theta * np.where(row_ids % 2 == 0, 1.0, -1.0)
        elif mode == 1:
            ang = theta * np.where(col_ids % 2 == 0, 1.0, -1.0)
        elif mode == 2:
            ang = theta * np.where((row_ids + col_ids) % 2 == 0, 1.0, -1.0)
        elif mode == 3:
            ang = theta * np.where(idx % 2 == 0, 1.0, -1.0)
        elif mode == 4:
            ang = theta * np.where(col_ids % 3 == 0, 1.0, -0.5)
        elif mode == 5:
            vals = np.array([-theta, 0.0, theta, 0.5 * theta])
            ang = rng.choice(vals, size=n)
        else:
            jitter = rng.uniform(-0.04, 0.04, size=n)
            ang = theta * np.where(row_ids % 2 == 0, 1.0, -1.0) + jitter

        for f in np.linspace(0.72, 3.20, 63):
            arr = np.column_stack([centers * f, ang])
            try:
                arr = center_layout(wrap_angles(arr))
            except Exception as error:
                record_exception("small_gap_seed_prepare", error)
                return None
            if (arr.ndim == 2 and arr.shape == (n, 3) and
                    np.all(np.isfinite(arr)) and
                    is_overlap_free(arr, tol=1e-6)):
                return arr
        return None
    except Exception as error:
        record_exception("small_gap_seed", error)
        return None

def _squares_intersect(x1, y1, a1, x2, y2, a2, tol=1e-8):
    """Separating-axis test for two rotated unit squares."""
    dx = x1 - x2
    dy = y1 - y2
    c1 = math.cos(a1)
    s1 = math.sin(a1)
    c2 = math.cos(a2)
    s2 = math.sin(a2)
    axes = ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2))
    for ax, ay in axes:
        r1 = 0.5 * (abs(ax * c1 + ay * s1) + abs(-ax * s1 + ay * c1))
        r2 = 0.5 * (abs(ax * c2 + ay * s2) + abs(-ax * s2 + ay * c2))
        if abs(dx * ax + dy * ay) >= r1 + r2 - tol:
            return False
    return True

def random_target_seed(n, rng, target_side, deadline):
    """Random sequential packing into a requested square side.

    This is a genuinely new primitive: it uses only the target side, random
    center/angle sampling, and the separating-axis test.  It never reads or
    derives coordinates from any cached reference layout.  A layout is
    returned only after both the random sampler and is_overlap_free certify it.
    """
    try:
        side = float(target_side)
        if n < 2 or side <= 0.0 or side < math.sqrt(n) - 1e-7:
            return None
        half = 0.5 * side
        if n <= 8:
            max_attempts, tries = 180, 220
        elif n <= 20:
            max_attempts, tries = 100, 180
        else:
            max_attempts, tries = 8, 260
        angle_choices = (
            0.0,
            math.pi / 12.0,
            -math.pi / 12.0,
            math.pi / 8.0,
            -math.pi / 8.0,
            math.pi / 6.0,
            -math.pi / 6.0,
            math.pi / 4.0,
            -math.pi / 4.0,
        )
        for attempt in range(max_attempts):
            if time.time() > deadline:
                break
            placed_layout = []
            failed = False
            for _ in range(n):
                if time.time() > deadline:
                    return None
                placed = None
                for t in range(tries):
                    if (t & 31) == 0 and time.time() > deadline:
                        return None
                    if t < len(angle_choices):
                        ang = angle_choices[t]
                    else:
                        ang = rng.uniform(0.0, math.pi / 2.0)
                    h = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
                    lim = half - h
                    if lim < -1e-12:
                        continue
                    if lim < 0.0:
                        lim = 0.0
                    x = rng.uniform(-lim, lim)
                    y = rng.uniform(-lim, lim)
                    clear = True
                    for xx, yy, aa in placed_layout:
                        if _squares_intersect(x, y, ang, xx, yy, aa, tol=1e-8):
                            clear = False
                            break
                    if clear:
                        placed = (x, y, ang)
                        break
                if placed is None:
                    failed = True
                    break
                placed_layout.append(placed)
            if failed or len(placed_layout) != n:
                continue
            arr = np.asarray(placed_layout, dtype=float)
            try:
                arr = center_layout(wrap_angles(arr))
            except Exception as error:
                record_exception("random_target_prepare", error)
                return None
            if (arr.ndim != 2 or arr.shape != (n, 3) or
                    not np.all(np.isfinite(arr))):
                continue
            if not is_overlap_free(arr, tol=1e-7):
                continue
            if layout_side(arr) <= side + 1e-5:
                return arr
        return None
    except Exception as error:
        record_exception("random_target_seed", error)
        return None

def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception as error:
        record_exception("load_incumbents", error)
    return {}

def _dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception as error:
        record_exception("dump_json_encode", error)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception as error:
        record_exception("dump_json_write", error)
        try:
            path.write_text(text)
        except Exception as error2:
            record_exception("dump_json_fallback", error2)

def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)
    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_state_prepare", error)
    res = certify_candidate(nv, arr) if arr is not None else None
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
            changed = True
        else:
            out_val = old
    else:
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out_val = center_layout(old_res[0]).tolist()
        else:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True
    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
            changed = True
        except Exception as error:
            record_exception("write_state_none", error)
            out_val = []
    if changed:
        _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    try:
        best = layout_side(out_val) if out_val else None
    except Exception:
        best = None
    STATS.update({"n": nv,
                  "seed": int(os.environ.get("SEARCH_SEED", "0")),
                  "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                  "best_side": best,
                  "final_best_side": best,
                  "valid_seeds": int(STATS.get("valid_seeds", 0)),
                  "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
                  "elapsed": time.time() - PROCESS_START})
    _dump_json(STATS_PATH, STATS)

def _valid_layout_for_n(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    return arr if is_overlap_free(arr, tol=1e-6) else None

def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cold = os.environ.get("SEARCH_COLD_START") == "1"
    STATS["n"] = n
    STATS["valid_seeds"] = 0
    STATS["accepted_improvements"] = 0
    STATS["novel_budget_fraction"] = NOVEL_FRACTION
    best_layout = None
    best_side = float("inf")
    if (not cold) and key in cache:
        res = certify_candidate(n, cache[key])
        if res is not None:
            best_layout, best_side = res[0], res[1]
    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        else:
            best_layout, best_side = g, layout_side(g)
    if n <= 1:
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n), cache)
        return
    root_int = math.isqrt(n)
    if root_int * root_int == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return
    alarm_set = False
    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = _valid_layout_for_n(n, best_layout)
            if arr is None:
                arr = center_layout(grid_layout(n))
            val = center_layout(arr).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update({"n": n, "elapsed": time.time() - PROCESS_START,
                          "best_side": layout_side(val) if val else None,
                          "final_best_side": layout_side(val) if val else None,
                          "valid_seeds": int(STATS.get("valid_seeds", 0)),
                          "accepted_improvements": int(STATS.get("accepted_improvements", 0))})
            _dump_json(STATS_PATH, STATS)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)
    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:
        record_exception("set_alarm", error)
        alarm_set = False
    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False
    try:
        for arr in incumbent_subset_seeds(n, cache):
            accept(arr)
    except Exception as error:
        record_exception("incumbent_subset_phase", error)
    try:
        if time_left() > 1.0:
            rot = best_global_rotation(best_layout, coarse=64 if n <= 160 else 42,
                                       fine=18 if n <= 160 else 12)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)
    seed_pool = []
    def ingest_seed(s, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            return None
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        if novel:
            st = phase_stats("novel_seed")
            st["calls"] += 1
            if is_overlap_free(arr, tol=1e-6):
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
            accept(arr)
        if len(seed_pool) < 120:
            seed_pool.append(arr.copy())
        return arr
    try:
        ingest_seed(best_layout, novel=False)
        ingest_seed(center_layout(grid_layout(n)), novel=False)
    except Exception as error:
        record_exception("initial_ingest", error)
    novel_deadline = PROCESS_START + NOVEL_FRACTION * WALL_BUDGET
    structured_hit = False
    rotated_pool = []
    gap_sweep_pool = []
    row_pool = []
    small_gap_pool = []
    random_target_pool = []
    try:
        for arr in generate_perfect_frame_seeds(n):
            before = best_side
            ingest_seed(arr, novel=True)
            structured_hit |= (is_overlap_free(arr, tol=1e-8) and
                               layout_side(arr) <= before + 2e-5)
    except Exception as error:
        record_exception("perfect_frame_phase", error)
    try:
        for arr in generate_extended_frame_seeds(n):
            before = best_side
            ingest_seed(arr, novel=True)
            structured_hit |= (is_overlap_free(arr, tol=1e-8) and
                               layout_side(arr) <= before + 2e-5)
    except Exception as error:
        record_exception("extended_frame_phase", error)
    try:
        for arr in generate_branched_band_seeds(n):
            before = best_side
            ingest_seed(arr, novel=True)
            structured_hit |= (is_overlap_free(arr, tol=1e-8) and
                               layout_side(arr) <= before + 2e-5)
    except Exception as error:
        record_exception("branched_band_phase", error)
    try:
        inflate_deadline = min(novel_deadline, time.time() + 0.70)
        for arr in generate_inflated_frame_seeds(n, inflate_deadline):
            before = best_side
            ingest_seed(arr, novel=True)
            structured_hit |= (is_overlap_free(arr, tol=1e-8) and
                               layout_side(arr) <= before + 2e-5)
    except Exception as error:
        record_exception("inflated_frame_phase", error)
    try:
        chain_deadline = min(novel_deadline, time.time() + 0.85)
        if not structured_hit:
            for arr in generate_diagonal_chain_seeds(n, chain_deadline):
                before = best_side
                ingest_seed(arr, novel=True)
                structured_hit |= (is_overlap_free(arr, tol=1e-8) and
                                   layout_side(arr) <= before + 2e-5)
    except Exception as error:
        record_exception("diagonal_chain_phase", error)
    try:
        # A certified hit that already matches the incumbent is not a reason
        # to skip the frame sweep when a visible normalized gap remains.  The
        # upper band keeps the extra sweep time-bounded to modest n, where the
        # existing frame generator has produced accepted sparse gains.
        if n <= 60:
            frame_gap_gate = best_side > 1.08 * math.sqrt(n)
        else:
            frame_gap_gate = (n <= 100 and best_side > 1.06 * math.sqrt(n))
        if (not structured_hit) or frame_gap_gate:
            for arr in generate_frame_seeds(n, rng, novel_deadline):
                ingest_seed(arr, novel=True)
    except Exception as error:
        record_exception("frame_phase", error)
    try:
        if 3 <= n <= 80 and time.time() < novel_deadline:
            rot_deadline = min(novel_deadline, time.time() + 0.55)
            for mode in range(6):
                if time.time() >= rot_deadline:
                    break
                arr = rotated_grid_seed(n, rng, mode)
                if arr is not None:
                    rotated_pool.append(arr)
                    ingest_seed(arr, novel=True)
    except Exception as error:
        record_exception("rotated_grid_phase", error)
    try:
        if 4 <= n <= 28 and time.time() < novel_deadline:
            row_deadline = min(novel_deadline, time.time() + 0.70)
            row_stat = phase_stats("row_rotated_generation")
            for variant in range(12):
                if time.time() >= row_deadline:
                    break
                row_stat["calls"] += 1
                arr = row_rotated_seed(n, rng, variant)
                if arr is None:
                    continue
                if is_overlap_free(arr, tol=1e-6):
                    row_stat["valid"] += 1
                got = ingest_seed(arr, novel=True)
                if got is not None and is_overlap_free(got, tol=1e-6):
                    if layout_side(got) < best_side * 1.55 + 1.0:
                        row_pool.append(got.copy())
                if len(row_pool) >= 8:
                    break
    except Exception as error:
        record_exception("row_rotated_phase", error)
    try:
        if n in SMALL_GAP_NS and time.time() < novel_deadline:
            sg_deadline = min(novel_deadline, time.time() + 0.45)
            sg_stat = phase_stats("small_gap_seed_family")
            for variant in range(18):
                if time.time() >= sg_deadline:
                    break
                sg_stat["calls"] += 1
                arr = small_gap_seed(n, rng, variant)
                if arr is None:
                    continue
                if is_overlap_free(arr, tol=1e-6):
                    sg_stat["valid"] += 1
                got = ingest_seed(arr, novel=True)
                if got is not None and is_overlap_free(got, tol=1e-6):
                    if layout_side(got) < best_side * 1.35 + 0.25:
                        small_gap_pool.append(got.copy())
                if len(small_gap_pool) >= 4:
                    break
    except Exception as error:
        record_exception("small_gap_seed_phase", error)
    # Focused small-n gap sweep: the largest remaining score gaps are at
    # small non-square n. Reuse the existing gap constructor with a bounded
    # extra scale/angle set, then allow at most one best new seed into LBFGS.
    try:
        if 4 <= n <= 15 and time.time() < novel_deadline:
            m = math.isqrt(n)
            r = n - m * m
            if r > 0 and m >= 2:
                sweep_deadline = min(novel_deadline, time.time() + 0.55)
                counts = gap_counts(r, m)
                extra_factors = (1.15, 1.22, 1.28, 1.36, 1.42, 1.50, 1.65, 1.82)
                extra_angles = (math.pi
