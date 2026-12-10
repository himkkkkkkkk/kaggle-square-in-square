import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import coo_matrix, vstack

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 6.20
HARD_BUDGET = 8.00
NOVEL_FRACTION = 0.42
MARGIN = 2.0e-6


# ----------------------------------------------------------------------------
# bookkeeping
# ----------------------------------------------------------------------------
def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


def tracked_phase(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            started = time.time()
            stat = phase_stats(name)
            stat["calls"] += 1
            try:
                out = fn(*args, **kwargs)
                if out is not None:
                    stat["valid"] += 1
                return out
            except Exception as error:  # noqa: BLE001 - recorded, not swallowed
                record_exception(name, error)
                return None
            finally:
                stat["seconds"] += time.time() - started

        wrapper.__name__ = name
        return wrapper

    return deco


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def geo_bounds(a):
    xy = a[:, :2]
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
            float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)))


def layout_side(layout):
    a = np.asarray(layout, dtype=float)
    if a.ndim != 2 or a.shape[1] < 3 or len(a) == 0:
        return 0.0
    mnx, mxx, mny, mxy = geo_bounds(a)
    return float(max(mxx - mnx, mxy - mny))


def center_layout(layout):
    a = np.asarray(layout, dtype=float).copy()
    if a.ndim != 2 or len(a) == 0:
        return a
    mnx, mxx, mny, mxy = geo_bounds(a)
    a[:, 0] -= 0.5 * (mnx + mxx)
    a[:, 1] -= 0.5 * (mny + mxy)
    return a


def wrap_angles(layout):
    a = np.asarray(layout, dtype=float).copy()
    if len(a):
        a[:, 2] = (a[:, 2] + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
    return a


def rotate_layout(layout, angle):
    a = np.asarray(layout, dtype=float).copy()
    if len(a) and abs(angle) > 1e-15:
        c, s = math.cos(angle), math.sin(angle)
        x, y = a[:, 0].copy(), a[:, 1].copy()
        a[:, 0] = c * x - s * y
        a[:, 1] = s * x + c * y
        a[:, 2] += angle
    return wrap_angles(center_layout(a))


def rotated_side(a, angle):
    c, s = math.cos(angle), math.sin(angle)
    xr = c * a[:, 0] - s * a[:, 1]
    yr = s * a[:, 0] + c * a[:, 1]
    th = a[:, 2] + angle
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


# ----------------------------------------------------------------------------
# pairwise separation machinery (exact separating-axis test)
# ----------------------------------------------------------------------------
def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (np.zeros((0, 4)), np.zeros((0, 4, 2)),
                np.zeros((0, 4)), np.zeros((0, 4)))
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c, s = np.cos(th), np.sin(th)
    axes = np.empty((P, 4, 2), dtype=float)
    axes[:, 0, 0] = c[first]
    axes[:, 0, 1] = s[first]
    axes[:, 1, 0] = -s[first]
    axes[:, 1, 1] = c[first]
    axes[:, 2, 0] = c[second]
    axes[:, 2, 1] = s[second]
    axes[:, 3, 0] = -s[second]
    axes[:, 3, 1] = c[second]
    dui = axes[:, :, 0] * c[first, None] + axes[:, :, 1] * s[first, None]
    dvi = axes[:, :, 0] * (-s[first, None]) + axes[:, :, 1] * c[first, None]
    duj = axes[:, :, 0] * c[second, None] + axes[:, :, 1] * s[second, None]
    dvj = axes[:, :, 0] * (-s[second, None]) + axes[:, :, 1] * c[second, None]
    H = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))
    delta = np.stack((x[first] - x[second], y[first] - y[second]), axis=1)
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    return np.abs(dot_d) - H, axes, dot_d, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    first, second = np.triu_indices(n, 1)
    sep = pair_data(a, first, second)[0]
    if sep.size == 0:
        return -1.0
    return float(np.max(np.maximum(0.0, -np.max(sep, axis=1))))


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:  # noqa: BLE001
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:  # noqa: BLE001
        record_exception("evaluate_layout", error)
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


# ----------------------------------------------------------------------------
# exact linear-programming compaction  (new primitive)
#
# Variables:  z = [x_0..x_{n-1}, y_0..y_{n-1}, L]
# For every pair we freeze one separating axis (the tightest one in the
# current configuration) which linearises |proj| >= H into a half-space.
# Satisfying a single axis for a pair *proves* the pair is disjoint, so any
# LP-feasible point is a certified overlap-free layout.
# ----------------------------------------------------------------------------
@tracked_phase("lp_min_side")
def lp_min_side(a, n, rng=None, randomize=0.0, Lmax=None):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return wrap_angles(center_layout(a))
    th = a[:, 2]
    c = np.cos(th)
    s = np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))

    first, second = np.triu_indices(n, 1)
    sep, axes, dot_d, H = pair_data(a, first, second)
    P = len(first)

    valid = sep >= -1e-9
    masked = np.where(valid, sep, np.inf)
    kaxis = np.argmin(masked, axis=1)
    bad = ~np.any(valid, axis=1)
    if np.any(bad):
        kaxis[bad] = np.argmax(sep[bad], axis=1)
    if rng is not None and randomize > 0.0:
        flip = rng.random(P) < float(randomize)
        if np.any(flip):
            kaxis[flip] = rng.integers(0, 4, size=int(np.sum(flip)))

    idx = np.arange(P)
    ax = axes[idx, kaxis, 0]
    ay = axes[idx, kaxis, 1]
    Hs = H[idx, kaxis]
    proj = dot_d[idx, kaxis]
    sg = np.where(proj >= 0.0, 1.0, -1.0)

    data = np.concatenate([-sg * ax, -sg * ay, sg * ax, sg * ay])
    rows1 = np.tile(np.arange(P), 4)
    cols1 = np.concatenate([first, first + n, second, second + n])
    A1 = coo_matrix((data, (rows1, cols1)), shape=(P, 2 * n + 1))
    b1 = -(Hs + MARGIN)

    C = 4 * n
    base = np.arange(n) * 4
    ii = np.arange(n)
    colidx = np.empty(C, dtype=int)
    coef = np.empty(C, dtype=float)
    coef[base] = 2.0
    colidx[base] = ii
    coef[base + 1] = -2.0
    colidx[base + 1] = ii
    coef[base + 2] = 2.0
    colidx[base + 2] = n + ii
    coef[base + 3] = -2.0
    colidx[base + 3] = n + ii
    rows2 = np.repeat(np.arange(C), 2)
    cols2 = np.empty(2 * C, dtype=int)
    vals2 = np.empty(2 * C, dtype=float)
    cols2[0::2] = colidx
    vals2[0::2] = coef
    cols2[1::2] = 2 * n
    vals2[1::2] = -1.0
    A2 = coo_matrix((vals2, (rows2, cols2)), shape=(C, 2 * n + 1))
    b2 = np.repeat(-2.0 * h, 4) - 2.0 * MARGIN

    A = vstack([A1, A2]).tocsr()
    b = np.concatenate([b1, b2])

    cobj = np.zeros(2 * n + 1)
    cobj[2 * n] = 1.0
    ub_l = None if Lmax is None else float(Lmax)
    bounds = [(None, None)] * (2 * n) + [(0.0, ub_l)]

    try:
        res = linprog(cobj, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    except Exception as error:  # noqa: BLE001
        record_exception("lp_linprog", error)
        return None
    if not res.success:
        return None
    z = res.x
    out = np.empty((n, 3), dtype=float)
    out[:, 0] = z[0:n]
    out[:, 1] = z[n:2 * n]
    out[:, 2] = th
    if not np.all(np.isfinite(out)):
        return None
    out = wrap_angles(center_layout(out))
    if max_overlap_layout(out) > 1e-7:
        return None
    return out


# ----------------------------------------------------------------------------
# seeds (axis aligned, valid by construction)
# ----------------------------------------------------------------------------
def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    return center_layout(arr)


def column_seed(n, w):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = max(1, min(int(w), int(n)))
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    return center_layout(arr)


def spiral_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n - 1) + 1
    cells = [(i, j) for i in range(k) for j in range(k)]
    cx = (k - 1) / 2.0
    cy = (k - 1) / 2.0
    if variant == 0:
        cells.sort(key=lambda ij: (abs(ij[0] - cx) + abs(ij[1] - cy), rng.random()))
    elif variant == 1:
        cells.sort(key=lambda ij: (max(abs(ij[0] - cx), abs(ij[1] - cy)), rng.random()))
    elif variant == 2:
        cells.sort(key=lambda ij: (-(abs(ij[0] - cx) + abs(ij[1] - cy)), rng.random()))
    else:
        rng.shuffle(cells)
    pts = [[i + 0.5, j + 0.5, 0.0] for i, j in cells[:n]]
    return center_layout(np.array(pts, dtype=float))


def perturb_layout(layout, rng, strength=0.12):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.15 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    a[:, 0] += rng.normal(0.0, strength * 0.015, size=n)
    a[:, 1] += rng.normal(0.0, strength * 0.015, size=n)
    return wrap_angles(center_layout(a))


# ----------------------------------------------------------------------------
# global rotation refinement (cheap, exact)
# ----------------------------------------------------------------------------
@tracked_phase("global_rotation")
def best_global_rotation(layout, coarse=48, fine=14):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(t)) for t in angles])
    imin = int(np.argmin(sides))
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[imin])
    best_val = float(sides[imin])
    try:
        res = minimize_scalar(lambda t: rotated_side(arr, float(t)),
                              bounds=(best_angle - span, best_angle + span),
                              method="bounded",
                              options={"xatol": 1e-13, "maxiter": 40})
        if float(res.fun) < best_val - 1e-13:
            best_val = float(res.fun)
            best_angle = float(res.x)
    except Exception as error:  # noqa: BLE001
        record_exception("rotation_scalar", error)
    for t in np.linspace(best_angle - span, best_angle + span, max(4, int(fine))):
        val = rotated_side(arr, float(t))
        if val < best_val - 1e-13:
            best_val = float(val)
            best_angle = float(t)
    return rotate_layout(arr, best_angle)


# ----------------------------------------------------------------------------
# move generator for the LP basin-hopping search
# ----------------------------------------------------------------------------
_DISCRETE_ANGLES = np.array([
    math.pi / 4.0, -math.pi / 4.0, math.pi / 8.0, -math.pi / 8.0,
    0.4636476090, -0.4636476090, 1.1071487178, -1.1071487178,
    0.30, -0.30, 0.15, -0.15,
])


def _rand_angle(rng):
    if rng.random() < 0.5:
        return float(_DISCRETE_ANGLES[int(rng.integers(len(_DISCRETE_ANGLES)))])
    return float(rng.normal(0.0, 0.22))


def make_move(a, n, rng):
    c = np.array(a, dtype=float, copy=True)
    mode = int(rng.integers(0, 7))
    if mode == 0:
        k = max(1, n // 10)
        idx = rng.choice(n, size=min(k, n), replace=False)
        c[idx, 2] += _rand_angle(rng)
    elif mode == 1:
        c[:, 2] += _rand_angle(rng)
    elif mode == 2:
        k = max(1, n // 2)
        idx = rng.choice(n, size=min(k, n), replace=False)
        c[idx, 2] = _rand_angle(rng)
    elif mode == 3:
        f = 1.0 - rng.uniform(0.002, 0.035)
        c[:, :2] *= f
    elif mode == 4:
        c[:, :2] += rng.normal(0.0, 0.012, size=(n, 2))
    elif mode == 5:
        k = max(1, n // 4)
        idx = rng.choice(n, size=min(k, n), replace=False)
        c[idx, 2] += _rand_angle(rng)
        c[:, :2] += rng.normal(0.0, 0.005, size=(n, 2))
    else:
        k = max(1, n // 3)
        idx = rng.choice(n, size=min(k, n), replace=False)
        c[idx, 2] = 0.0
        c[:, :2] += rng.normal(0.0, 0.008, size=(n, 2))
    return wrap_angles(c)


@tracked_phase("basin_hop")
def basin_hop(n, rng, seeds, deadline, accept_fn, max_fails=30):
    best = None
    best_side = float("inf")
    for s in seeds:
        if s is None:
            continue
        arr = np.asarray(s, dtype=float)
        if arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            continue
        if not is_overlap_free(arr, tol=1e-6):
            continue
        sd = layout_side(arr)
        if sd < best_side:
            best = center_layout(wrap_angles(arr.copy()))
            best_side = sd
    if best is None:
        return None
    for s in seeds[:3]:
        if time.time() > deadline or time_left() < 0.15:
            break
        r = lp_min_side(s, n, rng, randomize=0.0)
        if r is not None:
            sd = layout_side(r)
            if sd < best_side - 1e-9:
                best, best_side = r, sd

    cur = best.copy()
    cur_side = best_side
    fails = 0
    while time.time() < deadline and time_left() > 0.14:
        cand = make_move(cur, n, rng)
        r = lp_min_side(cand, n, rng, randomize=0.30 if rng.random() < 0.35 else 0.0)
        if r is None:
            fails += 1
            if fails > max_fails:
                break
            continue
        sd = layout_side(r)
        if sd < cur_side - 1e-9:
            cur, cur_side = r, sd
            fails = 0
            if sd < best_side - 1e-9:
                best, best_side = r, sd
                accept_fn(r)
        elif sd < cur_side * 1.02 and rng.random() < 0.30:
            cur, cur_side = r, sd
            fails = 0
        else:
            fails += 1
            if fails > max_fails:
                cur = best.copy()
                cur_side = best_side
                fails = 0
                shake = make_move(best, n, rng)
                rr = lp_min_side(shake, n, rng, randomize=0.5)
                if rr is not None and layout_side(rr) < cur_side * 1.05:
                    cur, cur_side = rr, layout_side(rr)
    return best


# ----------------------------------------------------------------------------
# persistence
# ----------------------------------------------------------------------------
def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception as error:  # noqa: BLE001
        record_exception("load_incumbents", error)
    return {}


def _dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception as error:  # noqa: BLE001
        record_exception("dump_encode", error)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception as error:  # noqa: BLE001
        record_exception("dump_write", error)
        try:
            path.write_text(text)
        except Exception as error2:  # noqa: BLE001
            record_exception("dump_write_fallback", error2)


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)
    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:  # noqa: BLE001
        record_exception("write_prepare", error)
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
            except Exception as error:  # noqa: BLE001
                record_exception("write_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True
    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
            changed = True
        except Exception as error:  # noqa: BLE001
            record_exception("write_none", error)
            out_val = []
    if changed:
        _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    try:
        best = layout_side(out_val) if out_val else None
    except Exception:  # noqa: BLE001
        best = None
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": best,
        "final_best_side": best,
        "valid_seeds": int(STATS.get("valid_seeds", 0)),
        "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
        "elapsed": time.time() - PROCESS_START,
    })
    _dump_json(STATS_PATH, STATS)


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------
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

    if n <= 2:
        write_state(n, best_layout, cache)
        return
    root = math.isqrt(n)
    if root * root == n:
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
        except Exception:  # noqa: BLE001
            pass
        try:
            try:
                arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            except Exception:  # noqa: BLE001
                arr = center_layout(grid_layout(n))
            if arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
                arr = center_layout(grid_layout(n))
            val = center_layout(arr).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update({
                "n": n, "elapsed": time.time() - PROCESS_START,
                "best_side": layout_side(val) if val else None,
                "final_best_side": layout_side(val) if val else None,
                "valid_seeds": int(STATS.get("valid_seeds", 0)),
                "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
            })
            _dump_json(STATS_PATH, STATS)
        except Exception as error:  # noqa: BLE001
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:  # noqa: BLE001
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
        except Exception:  # noqa: BLE001
            return False
        if arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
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

    def ingest_seed(s, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:  # noqa: BLE001
            return None
        if arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        if novel:
            st = phase_stats("novel_seed")
            st["calls"] += 1
            if is_overlap_free(arr, tol=1e-6):
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
            accept(arr)
        return arr

    try:
        seeds = [best_layout.copy(), center_layout(grid_layout(n))]
        for v in range(3):
            seeds.append(spiral_seed(n, rng, v))
        w0 = math.isqrt(n)
        for w in (w0, w0 + 1, max(1, w0 - 1)):
            seeds.append(column_seed(n, w))
        seeds.append(perturb_layout(best_layout, rng, 0.18))
    except Exception as error:  # noqa: BLE001
        record_exception("seed_build", error)
        seeds = [best_layout.copy(), center_layout(grid_layout(n))]

    for s in seeds:
        if s is not None and np.asarray(s).shape == (n, 3):
            ingest_seed(s, novel=True)

    novel_deadline = PROCESS_START + NOVEL_FRACTION * WALL_BUDGET
    try:
        if time.time() < novel_deadline - 0.05:
            basin_hop(n, rng, seeds, novel_deadline, accept,
                      max_fails=34 if n <= 60 else 26 if n <= 130 else 18)
    except Exception as error:  # noqa: BLE001
        record_exception("novel_phase", error)

    try:
        if time_left() > 0.6:
            rot = best_global_rotation(best_layout,
                                       coarse=64 if n <= 160 else 40,
                                       fine=18 if n <= 160 else 10)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:  # noqa: BLE001
        record_exception("mid_rotation", error)

    legacy_deadline = PROCESS_START + 0.90 * WALL_BUDGET
    try:
        if time.time() < legacy_deadline - 0.05:
            lseeds = [best_layout.copy()]
            for _ in range(2):
                lseeds.append(perturb_layout(best_layout, rng, 0.22))
            lseeds.append(spiral_seed(n, rng, 3))
            lseeds.append(column_seed(n, max(1, math.isqrt(n) - 1)))
            basin_hop(n, rng, lseeds, legacy_deadline, accept,
                      max_fails=30 if n <= 60 else 22 if n <= 130 else 14)
    except Exception as error:  # noqa: BLE001
        record_exception("legacy_phase", error)

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(best_layout,
                                       coarse=128 if n <= 180 else 64,
                                       fine=30 if n <= 180 else 12)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:  # noqa: BLE001
        record_exception("final_rotation", error)

    try:
        if time_left() > 0.25:
            r = lp_min_side(best_layout, n, rng, randomize=0.0)
            if r is not None and layout_side(r) < best_side - 1e-12:
                accept(r)
    except Exception as error:  # noqa: BLE001
        record_exception("final_lp", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:  # noqa: BLE001
            record_exception("clear_alarm", error)

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        final = center_layout(res[0]) if res is not None else g
    else:
        final = center_layout(res[0])
    write_state(n, final, cache)


def main():
    try:
        run_algorithm()
    except Exception as error:  # noqa: BLE001
        record_exception("run_algorithm", error)
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            key = str(n)
            old = cache.get(key)
            old_res = certify_candidate(n, old) if isinstance(old, list) else None
            if old_res is not None:
                final = center_layout(old_res[0])
            else:
                g = center_layout(grid_layout(n))
                gr = certify_candidate(n, g)
                final = center_layout(gr[0]) if gr is not None else g
            write_state(n, final, cache)
        except Exception as error2:  # noqa: BLE001
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
