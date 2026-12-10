import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

PROCESS_START = time.time()
WALL_BUDGET = 6.8
HARD_BUDGET = 8.6

STATS = {
    "phases": {},
    "exceptions": [],
    "valid_seeds": 0,
    "accepted_improvements": 0,
    "final_best_side": None,
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 40:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:220],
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


def best_global_rotation(layout, coarse=40, fine=12):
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
    for idx in minima[:min(len(minima), 6)]:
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
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=1.55, max_pairs=280000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray")
    except Exception as error:
        record_exception("neighbor_pairs", error)
        return np.array([], dtype=int), np.array([], dtype=int)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (np.zeros((0, 4), dtype=float),
                np.zeros((0, 4, 2), dtype=float),
                np.zeros((0, 4), dtype=float),
                np.zeros((0, 4), dtype=float))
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
    sep = np.abs(dot_d) - H
    return sep, axes, dot_d, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    if n <= 300:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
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
    except Exception as error:
        record_exception("certify_parse", error)
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n
            or not np.all(np.isfinite(arr))):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:
        record_exception("certify_eval", error)
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def _batch_sep(cx, cy, cth, a):
    if len(a) == 0:
        return np.zeros((len(cx), 0), dtype=float)
    cj = np.cos(a[:, 2])[None, :]
    sj = np.sin(a[:, 2])[None, :]
    ujx, ujy = cj, sj
    vjx, vjy = -sj, cj
    ci = np.cos(cth)[:, None]
    si = np.sin(cth)[:, None]
    uix, uiy = ci, si
    vix, viy = -si, ci
    dx = cx[:, None] - a[None, :, 0]
    dy = cy[:, None] - a[None, :, 1]
    t1 = np.abs(dx * uix + dy * uiy) - (
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy)))
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy)))
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy)))
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy)))
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def build_triangles(S, t):
    tris = []
    for i in range(t):
        ln = t - i
        y = S * 0.5 - 0.5 - i
        for j in range(ln):
            x = -S * 0.5 + 0.5 + j
            tris.append([x, y, 0.0])
    for i in range(t):
        ln = t - i
        y = -S * 0.5 + 0.5 + i
        for j in range(ln):
            x = S * 0.5 - 0.5 - j
            tris.append([x, y, 0.0])
    return np.asarray(tris, dtype=float)


def triangle_lattice_seed(n, rng, t, theta, phase, max_side):
    if t < 1:
        return None
    tri_total = t * (t + 1)
    m = n - tri_total
    if m < 0:
        return None

    sqrt_n = math.sqrt(n)
    low = max(sqrt_n * 1.00001, t + 0.51)
    high = min(float(max_side), math.ceil(sqrt_n) - 1e-7)
    if high <= low + 2e-5:
        return None

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    h = 0.5 * (abs(cos_t) + abs(sin_t))
    step = 1.0025
    M = int(math.ceil(high / step)) + 4
    rr = np.arange(-M, M + 1, dtype=float)
    U, V = np.meshgrid(rr, rr)
    base_x = (step * (U * cos_t - V * sin_t) + float(phase[0])).ravel()
    base_y = (step * (U * sin_t + V * cos_t) + float(phase[1])).ravel()
    bound_margin = S_margin = 0.0

    def attempt(S):
        nonlocal bound_margin
        tri = build_triangles(S, t)
        if len(tri) and max_overlap_layout(tri) > 2e-7:
            return None
        if m == 0:
            arr = center_layout(wrap_angles(tri))
            if is_overlap_free(arr, tol=1e-7):
                return arr
            return None

        lim = S * 0.5 - h
        mask = (np.abs(base_x) <= lim + 1e-9) & (np.abs(base_y) <= lim + 1e-9)
        if not np.any(mask):
            return None
        cx = base_x[mask]
        cy = base_y[mask]
        if len(cx) < m:
            return None

        sep = _batch_sep(cx, cy, np.full(len(cx), theta, dtype=float), tri)
        if sep.shape[1] > 0:
            keep = np.min(sep, axis=1) >= -2e-8
            cx = cx[keep]
            cy = cy[keep]
        if len(cx) < m:
            return None

        key = np.abs(cx - cy) + 2e-4 * np.abs(cx + cy)
        order = np.argsort(key)
        sel = order[:m]
        rot = np.column_stack((cx[sel], cy[sel], np.full(m, theta)))
        arr = np.vstack([tri, rot])
        arr = center_layout(wrap_angles(arr))
        if is_overlap_free(arr, tol=1e-7):
            return arr
        return None

    n_samples = 26
    prev_S = low
    best = None
    best_S = None
    for i in range(n_samples):
        if time_left() < 1.15:
            break
        S = low + (high - low) * i / max(1, n_samples - 1)
        arr = attempt(S)
        if arr is not None:
            best = arr
            best_S = S
            # Refine between previous failed sample and this successful sample.
            lo = prev_S
            hi = S
            for _ in range(8):
                if time_left() < 1.05:
                    break
                mid = 0.5 * (lo + hi)
                mid_arr = attempt(mid)
                if mid_arr is not None:
                    hi = mid
                    best = mid_arr
                    best_S = mid
                else:
                    lo = mid
            break
        prev_S = S

    if best is None:
        return None
    if layout_side(best) >= max_side - 1e-9:
        return None
    return best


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
            record_exception("dump_json_write2", error2)


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)

    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_parse", error)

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
        if key not in cache:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_fallback", error)
                out_val = []
            cache[key] = out_val
            changed = True
        else:
            out_val = cache.get(key)

    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
            changed = True
        except Exception:
            out_val = []

    if changed:
        _dump_json(INCUMBENTS, cache)

    _dump_json(RESULT, {key: out_val})

    STATS["n"] = nv
    STATS["seed"] = int(os.environ.get("SEARCH_SEED", "0"))
    STATS["cold_start"] = os.environ.get("SEARCH_COLD_START") == "1"
    STATS["elapsed"] = time.time() - PROCESS_START
    STATS["final_best_side"] = layout_side(out_val) if out_val else None
    _dump_json(STATS_PATH, STATS)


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

    if not cold and key in cache:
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
        except Exception:
            pass
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if (arr.ndim == 2 and arr.shape == (n, 3)
                    and np.all(np.isfinite(arr))
                    and is_overlap_free(arr, tol=1e-6)):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS["elapsed"] = time.time() - PROCESS_START
            STATS["final_best_side"] = layout_side(val)
            _dump_json(STATS_PATH, STATS)
        except Exception:
            pass
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:
        record_exception("watchdog_setup", error)
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
        phase_stats("accept")["calls"] += 1
        if cand is None:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        arr, side, _ = res
        if side < best_side - 1e-10:
            best_layout, best_side = arr, side
            phase_stats("accept")["accepted"] += 1
            STATS["accepted_improvements"] += 1
            return True
        return False

    # A cheap global orientation improvement on the incumbent.
    if time_left() > 4.9 and n <= 320:
        started = time.time()
        stat = phase_stats("global_rotation")
        stat["calls"] += 1
        try:
            rot = best_global_rotation(best_layout, coarse=48, fine=14)
            if layout_side(rot) < best_side - 1e-12 and is_overlap_free(rot, tol=1e-7):
                accept(rot)
                stat["valid"] += 1
                stat["accepted"] += 1
        except Exception as error:
            record_exception("global_rotation", error)
        finally:
            stat["seconds"] += time.time() - started

    ceil_s = math.ceil(math.sqrt(n))
    max_side = min(best_side, float(ceil_s)) - 1e-5
    if max_side <= math.sqrt(n) + 1e-5:
        final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
        res = certify_candidate(n, final)
        write_state(n, final if res is not None else best_layout, cache)
        if alarm_set:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            except Exception:
                pass
        return

    base_t = max(1, int(round(math.sqrt(max(1.0, n) / 1.5))))
    tset = {1, 2, 3, base_t - 1, base_t, base_t + 1, base_t + 2}
    for tt in range(1, min(5, int(math.sqrt(n)) + 1)):
        tset.add(tt)
    tvals = [t for t in tset if t >= 1 and t * (t + 1) <= n]
    tvals = sorted(tvals, key=lambda t: (abs(t - base_t), -t))[:6]

    thetas = [math.pi / 4.0, math.pi / 8.0, math.pi / 6.0, 0.30]
    phases = [(0.0, 0.0), (0.5, 0.5), (0.25, 0.75)]

    seed_stat = phase_stats("triangle_lattice_seed")
    best_new = None

    for t in tvals:
        if time_left() < 1.85:
            break
        for theta in thetas:
            if time_left() < 1.75:
                break
            for phase in phases:
                if time_left() < 1.65:
                    break
                started = time.time()
                seed_stat["calls"] += 1
                try:
                    arr = triangle_lattice_seed(
                        n, rng, t, theta, phase, max_side
                    )
                except Exception as error:
                    record_exception("triangle_lattice_seed", error)
                    arr = None
                finally:
                    seed_stat["seconds"] += time.time() - started

                if arr is None:
                    continue

                seed_stat["valid"] += 1
                STATS["valid_seeds"] += 1
                if best_new is None or layout_side(arr) < layout_side(best_new) - 1e-12:
                    best_new = center_layout(wrap_angles(arr))

                if accept(arr):
                    if time_left() > 3.0 and n <= 300:
                        rot_started = time.time()
                        rot_stat = phase_stats("global_rotation")
                        rot_stat["calls"] += 1
                        try:
                            rot = best_global_rotation(best_layout, coarse=36, fine=10)
                            if (layout_side(rot) < best_side - 1e-12
                                    and is_overlap_free(rot, tol=1e-7)):
                                accept(rot)
                                rot_stat["valid"] += 1
                                rot_stat["accepted"] += 1
                        except Exception as error:
                            record_exception("global_rotation_after_seed", error)
                        finally:
                            rot_stat["seconds"] += time.time() - rot_started
                    max_side = min(best_side, float(ceil_s)) - 1e-5
                    if max_side <= math.sqrt(n) + 1e-5:
                        break
            if time_left() < 1.55:
                break
        if time_left() < 1.45:
            break

    if best_new is not None and time_left() > 1.25:
        rot_started = time.time()
        rot_stat = phase_stats("global_rotation")
        rot_stat["calls"] += 1
        try:
            rot = best_global_rotation(best_new, coarse=40, fine=12)
            if layout_side(rot) < best_side - 1e-12 and is_overlap_free(rot, tol=1e-7):
                accept(rot)
                rot_stat["valid"] += 1
                rot_stat["accepted"] += 1
        except Exception as error:
            record_exception("global_rotation_final_seed", error)
        finally:
            rot_stat["seconds"] += time.time() - rot_started

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is not None:
        final = center_layout(res[0])
    else:
        final = center_layout(grid_layout(n))

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    write_state(n, final, cache)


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
