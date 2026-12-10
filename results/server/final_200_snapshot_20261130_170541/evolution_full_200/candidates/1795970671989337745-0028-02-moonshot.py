import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 8.2
HARD_BUDGET = 9.6


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 50:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


def geo_bounds(a):
    xy = a[:, :2]
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)),
        float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)),
        float(np.max(xy[:, 1] + h)),
    )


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


def best_global_rotation(layout, coarse=64, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [
        i for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(
        best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True
    ):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
    return center_layout(arr)


def neighbor_pairs(layout, radius=1.55, max_pairs=300000):
    n = len(layout)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.triu_indices(n, 1)


def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4, 2), dtype=float),
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4), dtype=float),
        )
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c = np.cos(th)
    s = np.sin(th)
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
    first, second = neighbor_pairs(a)
    if len(first) == 0:
        return -1.0
    sep, _, _, _ = pair_data(a, first, second)
    max_sep = np.max(sep, axis=1)
    overlap = np.maximum(0.0, -max_sep)
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) != n
        or not np.all(np.isfinite(arr))
    ):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def core_centers(theta, P, Q):
    c, s = math.cos(theta), math.sin(theta)
    i = np.arange(P)[:, None]
    j = np.arange(Q)[None, :]
    x = i * c - j * s
    y = i * s + j * c
    return np.stack([x.ravel(), y.ravel()], axis=1)


def axis_overlap_mask(axis_xy, core_centers, theta, margin=1e-7):
    if len(axis_xy) == 0 or len(core_centers) == 0:
        return np.ones(len(axis_xy), dtype=bool)
    c, s = math.cos(theta), math.sin(theta)
    Cval = 0.5 * (1.0 + abs(c) + abs(s)) + margin
    dx = axis_xy[:, 0][:, None] - core_centers[:, 0][None, :]
    dy = axis_xy[:, 1][:, None] - core_centers[:, 1][None, :]
    du = dx * c + dy * s
    dv = -dx * s + dy * c
    maxval = np.maximum(np.maximum(np.abs(dx), np.abs(dy)),
                        np.maximum(np.abs(du), np.abs(dv)))
    return np.all(maxval >= Cval, axis=1)


def build_hybrid_from_core(n, L, theta, P, Q, centers, h, placement=0, ox=0.0, oy=0.0):
    C = len(centers)
    if C >= n:
        best_layout = None
        best_side = float('inf')
        for cx, cy in [(0.0, 0.0), (centers[:, 0].mean(), centers[:, 1].mean())]:
            score = np.maximum(np.abs(centers[:, 0] - cx),
                               np.abs(centers[:, 1] - cy)) + h
            idx = np.argsort(score)[:n]
            sel = centers[idx]
            min_x = np.min(sel[:, 0] - h)
            max_x = np.max(sel[:, 0] + h)
            min_y = np.min(sel[:, 1] - h)
            max_y = np.max(sel[:, 1] + h)
            side = max(max_x - min_x, max_y - min_y)
            if side < best_side:
                best_side = side
                arr = np.column_stack([sel[:, 0], sel[:, 1], np.full(n, theta)])
                best_layout = wrap_angles(center_layout(arr))
        if best_side <= L + 1e-7 and best_layout is not None:
            return best_layout
        return None

    min_x = centers[:, 0].min() - h
    max_x = centers[:, 0].max() + h
    min_y = centers[:, 1].min() - h
    max_y = centers[:, 1].max() + h
    core_width = max_x - min_x
    core_height = max_y - min_y
    if core_width > L + 1e-9 or core_height > L + 1e-9:
        return None
    core_center_x = 0.5 * (min_x + max_x)
    core_center_y = 0.5 * (min_y + max_y)
    extra_x = 0.5 * (L - core_width)
    extra_y = 0.5 * (L - core_height)
    if placement == 0:
        sx, sy = 0.0, 0.0
    elif placement == 1:
        sx, sy = -extra_x, -extra_y
    elif placement == 2:
        sx, sy = extra_x, extra_y
    elif placement == 3:
        sx, sy = -extra_x, extra_y
    elif placement == 4:
        sx, sy = extra_x, -extra_y
    elif placement == 5:
        sx, sy = 0.0, -extra_y
    elif placement == 6:
        sx, sy = 0.0, extra_y
    elif placement == 7:
        sx, sy = -extra_x, 0.0
    elif placement == 8:
        sx, sy = extra_x, 0.0
    else:
        sx, sy = 0.0, 0.0
    tx = sx - core_center_x
    ty = sy - core_center_y
    core_centers_shift = centers + np.array([tx, ty])

    x_min = -L / 2 + 0.5
    x_max = L / 2 - 0.5
    y_min = -L / 2 + 0.5
    y_max = L / 2 - 0.5
    if x_min > x_max or y_min > y_max:
        return None
    kx_min = int(math.ceil(x_min - ox - 1e-9))
    kx_max = int(math.floor(x_max - ox + 1e-9))
    ky_min = int(math.ceil(y_min - oy - 1e-9))
    ky_max = int(math.floor(y_max - oy + 1e-9))
    if kx_min > kx_max or ky_min > ky_max:
        return None
    xs = ox + np.arange(kx_min, kx_max + 1)
    ys = oy + np.arange(ky_min, ky_max + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    axis_xy = np.stack([X.ravel(), Y.ravel()], axis=1)
    if len(axis_xy) == 0:
        return None
    valid_mask = axis_overlap_mask(axis_xy, core_centers_shift, theta, margin=1e-7)
    valid_axis = axis_xy[valid_mask]
    if C + len(valid_axis) < n:
        return None
    all_centers = np.vstack([core_centers_shift, valid_axis])
    all_angles = np.concatenate([np.full(C, theta), np.zeros(len(valid_axis))])
    all_half = np.concatenate([np.full(C, h), np.full(len(valid_axis), 0.5)])
    best_layout = None
    best_side = float('inf')
    score_centers = [
        (0.0, 0.0),
        (all_centers[:, 0].mean(), all_centers[:, 1].mean()),
        (sx, sy),
    ]
    for cx, cy in score_centers:
        score = np.maximum(np.abs(all_centers[:, 0] - cx),
                           np.abs(all_centers[:, 1] - cy)) + all_half
        idx = np.argsort(score)[:n]
        sel_centers = all_centers[idx]
        sel_angles = all_angles[idx]
        sel_half = all_half[idx]
        min_xs = np.min(sel_centers[:, 0] - sel_half)
        max_xs = np.max(sel_centers[:, 0] + sel_half)
        min_ys = np.min(sel_centers[:, 1] - sel_half)
        max_ys = np.max(sel_centers[:, 1] + sel_half)
        side = max(max_xs - min_xs, max_ys - min_ys)
        if side < best_side:
            best_side = side
            arr = np.column_stack([sel_centers[:, 0], sel_centers[:, 1], sel_angles])
            best_layout = wrap_angles(center_layout(arr))
    if best_side <= L + 1e-7 and best_layout is not None:
        return best_layout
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
    res = certify_candidate(nv, layout)
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            cache[key] = center_layout(arr).tolist()
    else:
        if key not in cache:
            g = center_layout(grid_layout(nv))
            cache[key] = g.tolist()
    _dump_json(INCUMBENTS, cache)
    out_val = cache.get(key)
    if out_val is None:
        out_val = center_layout(grid_layout(nv)).tolist()
        cache[key] = out_val
    _dump_json(RESULT, {key: out_val})
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": layout_side(out_val) if out_val else None,
        "elapsed": time.time() - PROCESS_START,
    })
    _dump_json(STATS_PATH, STATS)


def generate_hybrid_templates(n, best_side):
    maxP = int(math.ceil(math.sqrt(n))) + 2
    thetas = [0.1, 0.2, 0.3, 0.358, 0.4, 0.45, 0.5, 0.55, 0.6, 0.6435, 0.7, 0.7854]
    templates = []
    for theta in thetas:
        c, s = math.cos(theta), math.sin(theta)
        h = 0.5 * (abs(c) + abs(s))
        for P in range(1, maxP + 1):
            for Q in range(1, maxP + 1):
                C = P * Q
                if C > n or C == 0:
                    continue
                centers = core_centers(theta, P, Q)
                min_x = centers[:, 0].min() - h
                max_x = centers[:, 0].max() + h
                min_y = centers[:, 1].min() - h
                max_y = centers[:, 1].max() + h
                L_core = max(max_x - min_x, max_y - min_y)
                if L_core < best_side - 1e-6:
                    templates.append((theta, P, Q, L_core, centers, h, C))
    templates.sort(key=lambda t: (-t[6], t[3]))
    return templates


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))

    cold = os.environ.get("SEARCH_COLD_START") == "1"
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

    write_state(n, best_layout, cache)

    if n <= 1:
        return best_layout
    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return best_layout

    def accept(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-10:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            if best_layout is not None:
                arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
                if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)):
                    val = arr.tolist()
                else:
                    val = center_layout(grid_layout(n)).tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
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

    stat_pr = phase_stats("pure_rotated")
    stat_pr["calls"] += 1
    t0 = time.time()
    maxP = int(math.ceil(math.sqrt(n))) + 2
    thetas = [0.1, 0.2, 0.3, 0.358, 0.4, 0.45, 0.5, 0.55, 0.6, 0.6435, 0.7, 0.7854]
    for theta in thetas:
        if time_left() < 1.5:
            break
        c, s = math.cos(theta), math.sin(theta)
        h = 0.5 * (abs(c) + abs(s))
        for P in range(1, maxP + 1):
            if time_left() < 1.5:
                break
            for Q in range(1, maxP + 1):
                C = P * Q
                if C < n:
                    continue
                if C > n + 2 * maxP:
                    continue
                centers = core_centers(theta, P, Q)
                for cx, cy in [(0.0, 0.0), (centers[:, 0].mean(), centers[:, 1].mean())]:
                    score = np.maximum(np.abs(centers[:, 0] - cx),
                                       np.abs(centers[:, 1] - cy)) + h
                    idx = np.argsort(score)[:n]
                    sel = centers[idx]
                    min_x = np.min(sel[:, 0] - h)
                    max_x = np.max(sel[:, 0] + h)
                    min_y = np.min(sel[:, 1] - h)
                    max_y = np.max(sel[:, 1] + h)
                    side = max(max_x - min_x, max_y - min_y)
                    if side < best_side - 1e-9:
                        arr = np.column_stack([sel[:, 0], sel[:, 1], np.full(n, theta)])
                        arr = wrap_angles(center_layout(arr))
                        if accept(arr):
                            stat_pr["accepted"] += 1
                if time_left() < 1.5:
                    break
    stat_pr["seconds"] += time.time() - t0

    stat_hyb = phase_stats("hybrid_search")
    stat_hyb["calls"] += 1
    t_hyb = time.time()
    templates = generate_hybrid_templates(n, best_side)
    low = math.sqrt(n) * 1.0
    high = best_side
    for it in range(12):
        if time_left() < 1.0:
            break
        mid = 0.5 * (low + high)
        if mid >= high - 1e-6:
            break
        found = False
        tested = 0
        for theta, P, Q, L_core, centers, h, C in templates:
            if L_core >= mid - 1e-7:
                continue
            if time_left() < 0.8:
                break
            if tested >= 60:
                break
            for placement, ox, oy in [
                (0, 0.0, 0.0),
                (0, 0.5, 0.5),
                (1, 0.0, 0.0),
                (2, 0.0, 0.0),
            ]:
                layout = build_hybrid_from_core(
                    n, mid, theta, P, Q, centers, h, placement, ox, oy
                )
                if layout is not None:
                    res = certify_candidate(n, layout)
                    if res is not None:
                        side = res[1]
                        if side < high - 1e-9:
                            best_layout, best_side = res[0], res[1]
                            high = side
                            found = True
                            stat_hyb["accepted"] += 1
                            break
                if found:
                    break
            tested += 1
            if found:
                break
        if not found:
            low = mid
    stat_hyb["seconds"] += time.time() - t_hyb

    if time_left() > 0.5:
        try:
            rot = best_global_rotation(best_layout,
                                       coarse=48 if n <= 200 else 32,
                                       fine=12)
            if layout_side(rot) < best_side - 1e-10:
                if accept(rot):
                    phase_stats("final_rotation")["accepted"] += 1
        except Exception as error:
            record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    write_state(n, best_layout, cache)
    return best_layout


def main():
    try:
        run_algorithm()
    except Exception as error:
        record_exception("run_algorithm", error)
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            write_state(n, center_layout(grid_layout(n)), cache)
        except Exception as error2:
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
