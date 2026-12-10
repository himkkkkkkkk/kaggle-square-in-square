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

# Fixed-side penalty search is focused on the sparse small-n residual gaps.
FIXED_SIDE_NS = frozenset(
    n for n in range(2, 33) if math.isqrt(n) * math.isqrt(n) != n
)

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

def _fixed_side_penalty(v, n, side):
    """Smooth-ish fixed-container penalty for n rotated unit squares."""
    arr = np.asarray(v, dtype=float).reshape(n, 3)
    x = arr[:, 0]
    y = arr[:, 1]
    th = arr[:, 2]
    c = np.cos(th)
    s = np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    bx = np.maximum(0.0, h - x) + np.maximum(0.0, x - (side - h))
    by = np.maximum(0.0, h - y) + np.maximum(0.0, y - (side - h))
    pen = float(np.dot(bx, bx) + np.dot(by, by))
    for i in range(n):
        xi = x[i]
        yi = y[i]
        ci = c[i]
        si = s[i]
        for j in range(i):
            dx = xi - x[j]
            dy = yi - y[j]
            cj = c[j]
            sj = s[j]
            best = None
            for ux, uy in ((ci, si), (-si, ci), (cj, sj), (-sj, cj)):
                ri = 0.5 * (abs(ci * ux + si * uy) +
                            abs(-si * ux + ci * uy))
                rj = 0.5 * (abs(cj * ux + sj * uy) +
                            abs(-sj * ux + cj * uy))
                val = ri + rj - abs(dx * ux + dy * uy)
                if best is None or val < best:
                    best = val
            if best is not None and best > 0.0:
                pen += best * best
    return pen

def _fixed_side_scale_layout(layout, side):
    """Scale and center a known layout inside a target fixed container."""
    try:
        arr = np.asarray(layout, dtype=float)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3:
        return None
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    minx = float(np.min(arr[:, 0] - h))
    maxx = float(np.max(arr[:, 0] + h))
    miny = float(np.min(arr[:, 1] - h))
    maxy = float(np.max(arr[:, 1] + h))
    width = maxx - minx
    height = maxy - miny
    current = max(width, height)
    if current <= 1e-12:
        return None
    factor = float(side) / current
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    out = arr.copy()
    out[:, 0] = (arr[:, 0] - cx) * factor + 0.5 * side
    out[:, 1] = (arr[:, 1] - cy) * factor + 0.5 * side
    return out

def _fixed_side_random_init(n, side, rng):
    """Random bounded start for fixed-side penalty search."""
    choices = np.array([0.0, math.pi / 4.0, -math.pi / 4.0,
                        math.pi / 6.0, -math.pi / 6.0,
                        math.pi / 12.0, -math.pi / 12.0,
                        math.pi / 8.0, -math.pi / 8.0])
    arr = np.empty((n, 3), dtype=float)
    for i in range(n):
        if i % 3 == 0:
            ang = float(rng.choice(choices))
        else:
            ang = float(rng.uniform(-math.pi / 4.0, math.pi / 4.0))
        h = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
        if side < 2.0 * h:
            return None
        arr[i, 0] = rng.uniform(h, side - h)
        arr[i, 1] = rng.uniform(h, side - h)
        arr[i, 2] = ang
    return arr

def fixed_side_pack_search(n, rng, layout, current_side, deadline):
    """Bounded fixed-container search for sparse small-n improvements.

    This is a genuinely new primitive: it minimizes a certified overlap and
    boundary penalty at deliberately smaller candidate container sides, using
    the incumbent only as a scaled initializer.  It accepts no candidate that
    fails the existing overlap-free certificate.
    """
    if n not in FIXED_SIDE_NS or current_side <= math.sqrt(n) + 1e-5:
        return None
    try:
        from scipy.optimize import minimize
    except ImportError as error:
        record_exception("fixed_side_scipy_import", error)
        return None

    stat = phase_stats("fixed_side_pack")
    least_side = current_side
    best_layout = None
    if n <= 12:
        fractions = (0.975, 0.950, 0.925, 0.900, 0.875, 0.850,
                     0.825, 0.800)
        max_trials = 3
        maxiter = 150
    else:
        fractions = (0.970, 0.940, 0.910, 0.880, 0.850)
        max_trials = 1
        maxiter = 100

    for frac in fractions:
        if time.time() >= deadline:
            break
        target_side = current_side * frac
        if target_side <= math.sqrt(n) + 1e-4:
            continue
        for trial in range(max_trials):
            if time.time() >= deadline:
                break
            if trial == 0:
                base = best_layout if best_layout is not None else layout
                init = _fixed_side_scale_layout(base, target_side)
            else:
                init = _fixed_side_random_init(n, target_side, rng)
            if init is None or not np.all(np.isfinite(init)):
                continue
            stat["calls"] += 1
            v0 = init.reshape(-1)
            bounds = []
            for _ in range(n):
                bounds.extend(((0.0, target_side),
                               (0.0, target_side),
                               (None, None)))
            try:
                res = minimize(
                    _fixed_side_penalty,
                    v0,
                    args=(n, target_side),
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={
                        "maxiter": maxiter,
                        "maxfun": maxiter * 12,
                        "ftol": 1e-9,
                        "gtol": 1e-7,
                    },
                )
            except Exception as error:
                record_exception("fixed_side_minimize", error)
                continue
            penalty = _fixed_side_penalty(res.x, n, target_side)
            if penalty > 1e-7:
                continue
            try:
                cand = center_layout(wrap_angles(res.x.reshape(n, 3)))
            except Exception as error:
                record_exception("fixed_side_prepare", error)
                continue
            if (cand.ndim != 2 or cand.shape != (n, 3) or
                    not np.all(np.isfinite(cand)) or
                    not is_overlap_free(cand, tol=1e-6)):
                continue
            stat["valid"] += 1
            cand_side = layout_side(cand)
            if cand_side < least_side - 1e-9:
                least_side = cand_side
                best_layout = cand.copy()
    return best_layout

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
        if 3 <=
