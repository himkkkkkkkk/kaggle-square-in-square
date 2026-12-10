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
DIRECT_SMALL_NS = frozenset((3, 5, 6, 7, 10, 11, 12, 13, 14, 15, 17, 18,
                             19, 20, 21, 22, 23, 24, 26, 27, 28))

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

def _direct_small_objective(z, n, weight):
    """Bounding-side objective with exact square-separation penalty."""
    arr = z.reshape(n, 3)
    x = arr[:, 0]
    y = arr[:, 1]
    ang = arr[:, 2]
    c = np.cos(ang)
    s = np.sin(ang)
    h = 0.5 * (np.abs(c) + np.abs(s))
    side = max(float(np.max(x + h) - np.min(x - h)),
               float(np.max(y + h) - np.min(y - h)))
    pen = 0.0
    for i in range(n):
        xi = x[i]
        yi = y[i]
        ci = c[i]
        si = s[i]
        for j in range(i + 1, n):
            dx = xi - x[j]
            dy = yi - y[j]
            cj = c[j]
            sj = s[j]
            max_g = -1.0e100
            for ex, ey in ((ci, si), (-si, ci), (cj, sj), (-sj, cj)):
                proj = abs(dx * ex + dy * ey)
                ri = 0.5 * (abs(ex * ci + ey * si) + abs(-ex * si + ey * ci))
                rj = 0.5 * (abs(ex * cj + ey * sj) + abs(-ex * sj + ey * cj))
                g = proj - ri - rj
                if g > max_g:
                    max_g = g
            if max_g < 0.0:
                pen += max_g * max_g
    return side + weight * pen

def _direct_small_finish(n, z):
    try:
        arr = np.asarray(z, dtype=float).reshape(n, 3)
        arr[:, 2] = wrap_angles(arr[:, 2])
        arr = center_layout(arr)
    except Exception as error:
        record_exception("direct_small_finish", error)
        return None
    if (arr.ndim == 2 and arr.shape == (n, 3) and
            np.all(np.isfinite(arr)) and is_overlap_free(arr, tol=1e-6)):
        res = certify_candidate(n, arr)
        return res[0] if res is not None else None
    centers = arr[:, :2].copy()
    angles = arr[:, 2].copy()
    mean = centers.mean(axis=0)
    for scale in (1.0005, 1.001, 1.002, 1.005, 1.01, 1.02, 1.05, 1.10, 1.20):
        cand = np.column_stack([mean + (centers - mean) * scale, angles])
        try:
            cand = center_layout(wrap_angles(cand))
        except Exception as error:
            record_exception("direct_small_finish_scale", error)
            continue
        if (cand.ndim == 2 and cand.shape == (n, 3) and
                np.all(np.isfinite(cand)) and is_overlap_free(cand, tol=1e-6)):
            res = certify_candidate(n, cand)
            if res is not None:
                return res[0]
    return None

def direct_small_pack(n, starts, rng, deadline, weight=120.0):
    """Bounded direct small-pack refinement.

    This is a genuinely new primitive: it directly minimizes the final
    axis-aligned bounding side plus an exact SAT overlap penalty.  It is only
    called for a narrow high-gap set of small n, uses short L-BFGS-B runs, and
    every returned layout is certified before it can be ingested.
    """
    if n not in DIRECT_SMALL_NS:
        return None
    if deadline is not None and time.time() >= deadline:
        return None
    try:
        from scipy.optimize import minimize
    except Exception as error:
        record_exception("direct_small_import", error)
        return None

    candidates = []
    for seed in starts:
        if seed is None:
            continue
        try:
            arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
        except Exception as error:
            record_exception("direct_small_prepare", error)
            continue
        if (arr.ndim == 2 and arr.shape == (n, 3) and
                np.all(np.isfinite(arr))):
            candidates.append(arr.copy())

    try:
        grid = center_layout(grid_layout(n))
        if isinstance(grid, np.ndarray) and grid.shape == (n, 3):
            for variant in range(3):
                if time.time() >= deadline:
                    break
                arr = grid.copy()
                if variant == 0:
                    ang = rng.uniform(-math.pi / 3.0, math.pi / 3.0, size=n)
                elif variant == 1:
                    ang = ((np.arange(n) % 2) * (math.pi / 4.0) +
                           rng.normal(0.0, 0.08, size=n))
                else:
                    vals = np.array([0.0, math.pi / 4.0, -math.pi / 4.0,
                                     math.pi / 6.0, -math.pi / 6.0])
                    ang = rng.choice(vals, size=n)
                centers = arr[:, :2].copy()
                mean = centers.mean(axis=0)
                candidates.append(np.column_stack(
                    [mean + (centers - mean) * 1.02, ang]))
    except Exception as error:
        record_exception("direct_small_random_starts", error)

    if not candidates:
        return None
    try:
        candidates.sort(key=lambda a: layout_side(a))
    except Exception as error:
        record_exception("direct_small_sort", error)

    best_arr = None
    best_side = float("inf")
    max_starts = 5 if n <= 15 else 3 if n <= 22 else 2
    for start in candidates[:max_starts]:
        if time.time() >= deadline:
            break
        z0 = start.reshape(-1).copy()
        for stage, w in enumerate((0.25 * weight, weight)):
            if time.time() >= deadline:
                break
            try:
                res = minimize(
                    lambda z: _direct_small_objective(z, n, w),
                    z0,
                    method="L-BFGS-B",
                    options={"maxiter": 38 if n <= 15 else 28,
                             "maxfun": 950 if n <= 15 else 720,
                             "ftol": 1e-10,
                             "gtol": 1e-6,
                             "maxls": 20})
            except Exception as error:
                record_exception("direct_small_minimize", error)
                break
            if res is None or res.x is None or not np.all(np.isfinite(res.x)):
                break
            z0 = res.x.copy()
            arr = _direct_small_finish(n, z0)
            if arr is None:
                continue
            try:
                side = layout_side(arr)
            except Exception as error:
                record_exception("direct_small_side", error)
                continue
            if side < best_side - 1e-12:
                res_cert = certify_candidate(n, arr)
                if res_cert is not None:
                    best_arr = res_cert[0]
                    best_side = res_cert[1]
        if best_arr is not None and best_side <= math.sqrt(n) * 1.02:
            break
    return best_arr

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
    def _watchdog(sign
