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

STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 6.80
HARD_BUDGET = 8.35


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


def tracked_phase(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            started = time.time()
            st = phase_stats(name)
            st["calls"] += 1
            try:
                out = fn(*args, **kwargs)
                if out is not None:
                    st["valid"] += 1
                return out
            except Exception as error:
                record_exception(name, error)
                return None
            finally:
                st["seconds"] += time.time() - started

        wrapper.__name__ = name
        return wrapper

    return deco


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
        a[:, 2] = (a[:, 2] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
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
    return float(
        max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h))
    )


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=48, fine=14):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(10, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[: min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 36},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        if s_ref < best_val - 1e-13:
            best_val, best_angle = s_ref, a_ref
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine))):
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
    first, second = np.triu_indices(n, 1)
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
        record_exception("certify_prepare", error)
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:
        record_exception("certify_evaluator", error)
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
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy))
    )
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy))
    )
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy))
    )
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy))
    )
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def _candidate_fit(cand_arr, chosen):
    c = np.asarray(cand_arr, dtype=float)
    if c.ndim != 2 or len(c) == 0:
        return np.zeros(0, dtype=bool)
    if len(chosen) == 0:
        return np.ones(len(c), dtype=bool)
    sep = _batch_sep(c[:, 0], c[:, 1], c[:, 2], np.asarray(chosen, dtype=float))
    if sep.ndim != 2 or sep.shape[1] == 0:
        return np.ones(len(c), dtype=bool)
    return np.min(sep, axis=1) >= -1e-7


def _corner_cells_for_leg(leg, sx, sy, half):
    cells = []
    leg = int(max(0, leg))
    for i in range(leg):
        for j in range(leg - i):
            x = sx * (half - 0.5 - float(i))
            y = sy * (half - 0.5 - float(j))
            if abs(x) + 0.5 <= half + 1e-9 and abs(y) + 0.5 <= half + 1e-9:
                cells.append([float(x), float(y), 0.0])
    return cells


@tracked_phase("diag_lattice_build")
def build_diag_lattice_at_L(n, L, legs, theta, P, Q, ox, oy, order, fill_mode):
    half = 0.5 * float(L)
    if half < 0.5:
        return None
    chosen = []
    signs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    for leg, (sx, sy) in zip(legs, signs):
        if len(chosen) >= n:
            break
        cells = _corner_cells_for_leg(int(leg), sx, sy, half)
        if not cells:
            continue
        arr = np.asarray(cells, dtype=float)
        chosen_arr = np.asarray(chosen, dtype=float) if chosen else np.zeros((0, 3))
        valid = _candidate_fit(arr, chosen_arr)
        for idx in np.nonzero(valid)[0]:
            if len(chosen) >= n:
                break
            chosen.append([float(arr[idx, 0]), float(arr[idx, 1]), 0.0])
    if len(chosen) >= n:
        return center_layout(wrap_angles(np.asarray(chosen[:n], dtype=float)))

    cth = math.cos(float(theta))
    sth = math.sin(float(theta))
    h = 0.5 * (abs(cth) + abs(sth))
    rot = []
    iP = int(max(0, P))
    iQ = int(max(0, Q))
    for a in range(-iP, iP + 1):
        for b in range(-iQ, iQ + 1):
            x = float(ox) + a * cth - b * sth
            y = float(oy) + a * sth + b * cth
            if abs(x) + h <= half + 1e-9 and abs(y) + h <= half + 1e-9:
                rot.append(
                    [
                        x,
                        y,
                        float(theta),
                        float(a * a + b * b),
                        abs(y - x),
                        float(x * x + y * y),
                    ]
                )
    if rot:
        ra = np.asarray(rot, dtype=float)
        if order == 0:
            key = ra[:, 3]
        elif order == 1:
            key = -ra[:, 3]
        elif order == 2:
            key = ra[:, 4]
        elif order == 3:
            key = -ra[:, 4]
        elif order == 4:
            key = ra[:, 5]
        else:
            key = -ra[:, 5]
        cand = ra[np.argsort(key), :3]
        chosen_arr = np.asarray(chosen, dtype=float) if chosen else np.zeros((0, 3))
        valid = _candidate_fit(cand, chosen_arr)
        for idx in np.nonzero(valid)[0]:
            if len(chosen) >= n:
                break
            chosen.append(
                [float(cand[idx, 0]), float(cand[idx, 1]), float(cand[idx, 2])]
            )
    if len(chosen) >= n:
        return center_layout(wrap_angles(np.asarray(chosen[:n], dtype=float)))

    base = -half + 0.5
    imax = int(math.floor(L - 1.0 + 1e-9))
    fill = []
    for i in range(imax + 1):
        x = base + float(i)
        if abs(x) + 0.5 > half + 1e-9:
            continue
        for j in range(imax + 1):
            y = base + float(j)
            if abs(y) + 0.5 > half + 1e-9:
                continue
            if fill_mode == 0:
                score = x * x + y * y
            elif fill_mode == 1:
                score = -(x * x + y * y)
            elif fill_mode == 2:
                score = abs(x) + abs(y)
            else:
                score = -(abs(x) + abs(y))
            fill.append([x, y, 0.0, float(score)])
    if fill:
        fa = np.asarray(fill, dtype=float)
        fa = fa[np.argsort(fa[:, 3])]
        chosen_arr = np.asarray(chosen, dtype=float) if chosen else np.zeros((0, 3))
        valid = _candidate_fit(fa[:, :3], chosen_arr)
        for idx in np.nonzero(valid)[0]:
            if len(chosen) >= n:
                break
            chosen.append([float(fa[idx, 0]), float(fa[idx, 1]), 0.0])
    if len(chosen) == n:
        arr = center_layout(wrap_angles(np.asarray(chosen, dtype=float)))
        if np.all(np.isfinite(arr)):
            return arr
    return None


def random_template(n, root, rng):
    base = max(1, int(round(root)) - int(rng.integers(1, 4)))
    kind = int(rng.integers(0, 5))
    legs = [0, 0, 0, 0]
    if kind <= 2:
        pair = [(0, 2), (1, 3)][int(rng.integers(0, 2))]
        a = max(1, base + int(rng.integers(-1, 3)))
        b = max(0, int(rng.integers(0, 3)))
        legs[pair[0]] = a
        legs[pair[1]] = max(1, a + int(rng.integers(-1, 2)))
        other = [i for i in range(4) if i not in pair]
        legs[other[0]] = b
        legs[other[1]] = max(0, b + int(rng.integers(-1, 2)))
    elif kind == 3:
        a = max(1, base - 1 + int(rng.integers(0, 3)))
        for i in range(4):
            legs[i] = max(0, a + int(rng.integers(-1, 2)))
    else:
        idx = int(rng.integers(0, 4))
        a = max(1, base + int(rng.integers(0, 4)))
        legs[idx] = a
        for i in range(4):
            if i != idx:
                legs[i] = max(0, int(rng.integers(0, 3)))

    def cell_count(v):
        return v * (v + 1) // 2

    total = sum(cell_count(v) for v in legs)
    while total > n + 2:
        idx = max(range(4), key=lambda i: legs[i])
        if legs[idx] <= 0:
            break
        legs[idx] -= 1
        total = sum(cell_count(v) for v in legs)
    while total < max(3, int(0.25 * n)) and max(legs) < int(root) + 4:
        legs[int(rng.integers(0, 4))] += 1
        total = sum(cell_count(v) for v in legs)

    thetas = [0.436, 0.5626, math.pi / 8.0, math.pi / 6.0, 0.35, 0.65, 0.25, 0.75, 0.52, 0.39]
    theta = float(thetas[int(rng.integers(0, len(thetas)))])
    if rng.random() < 0.5:
        theta += float(rng.normal(0.0, 0.04))
    theta = max(0.05, min(1.30, theta))

    P = max(2, int(round(root)) + 3 + int(rng.integers(-2, 4)))
    Q = max(1, int(round(0.22 * root)) + 1 + int(rng.integers(-1, 4)))
    if rng.random() < 0.25:
        Q = max(2, P - 2)

    offs = [
        (0.0, 0.0),
        (0.5, 0.5),
        (0.25, 0.25),
        (-0.25, -0.25),
        (0.5, 0.0),
        (0.0, 0.5),
        (-0.5, -0.5),
        (0.25, -0.25),
    ]
    ox, oy = offs[int(rng.integers(0, len(offs)))]
    if rng.random() < 0.5:
        ox += float(rng.normal(0.0, 0.08))
        oy += float(rng.normal(0.0, 0.08))
    order = int(rng.integers(0, 6))
    fill = int(rng.integers(0, 4))
    return (
        tuple(int(max(0, v)) for v in legs),
        theta,
        int(P),
        int(Q),
        float(ox),
        float(oy),
        int(order),
        int(fill),
    )


def structural_search(n, best_side, rng, deadline):
    root = math.sqrt(max(1.0, float(n)))
    best = None
    best_s = float(best_side)
    seeds = []
    initial_best = float(best_side)
    signs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))

    def process(legs, theta, P, Q, ox, oy, order, fill):
        nonlocal best, best_s
        if time.time() >= deadline:
            return
        hi0 = best_s
        arr0 = build_diag_lattice_at_L(n, hi0, legs, theta, P, Q, ox, oy, order, fill)
        if arr0 is None:
            hi0 = best_s * 1.12
            arr0 = build_diag_lattice_at_L(
                n, hi0, legs, theta, P, Q, ox, oy, order, fill
            )
        if arr0 is None:
            return
        s0 = layout_side(arr0)
        if s0 < best_s - 1e-9:
            best = arr0
            best_s = s0
        if s0 < initial_best * 1.15 and len(seeds) < 10:
            seeds.append(arr0)
        lo = root
        hi = min(s0, best_s) if s0 < best_s else best_s
        for _ in range(8):
            if time.time() >= deadline or hi - lo < 1e-4:
                break
            mid = 0.5 * (lo + hi)
            arr = build_diag_lattice_at_L(
                n, mid, legs, theta, P, Q, ox, oy, order, fill
            )
            if arr is not None:
                s = layout_side(arr)
                if s < best_s - 1e-9:
                    best = arr
                    best_s = s
                if s < initial_best * 1.15 and len(seeds) < 10:
                    seeds.append(arr)
                hi = min(hi, s)
            else:
                lo = mid

    base = int(round(root))
    for pair in ((0, 2), (1, 3)):
        for a in range(max(1, base - 3), base + 1):
            for b in (0, 1):
                for da in (0, 1):
                    legs = [b, b, b, b]
                    legs[pair[0]] = a
                    legs[pair[1]] = max(1, a + da)

                    def cc(v):
                        return v * (v + 1) // 2

                    while sum(cc(v) for v in legs) > n + 2:
                        idx = max(range(4), key=lambda i: legs[i])
                        if legs[idx] <= 0:
                            break
                        legs[idx] -= 1
                    for th in (0.436, 0.5626):
                        if time.time() >= deadline:
                            break
                        process(
                            tuple(int(max(0, v)) for v in legs),
                            float(th),
                            base + 3,
                            max(2, int(round(0.25 * root)) + 1),
                            0.0,
                            0.0,
                            2,
                            0,
                        )

    attempts = 0
    max_attempts = 70 if n <= 120 else 50
    while time.time() < deadline and attempts < max_attempts:
        attempts += 1
        legs, theta, P, Q, ox, oy, order, fill = random_template(n, root, rng)
        process(legs, theta, P, Q, ox, oy, order, fill)

    if seeds:
        seeds.sort(key=lambda z: layout_side(z))
        out = []
        last = None
        for arr in seeds:
            s = layout_side(arr)
            if last is None or s < last - 1e-9:
                out.append(arr)
                last = s
        seeds = out[:8]
    return best, best_s, seeds


def clamp_to_square(a, L):
    a = np.asarray(a, dtype=float).copy()
    if len(a) == 0:
        return a
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    half = 0.5 * float(L)
    if np.any(h > half + 1e-12):
        return None
    lo = -half + h
    hi = half - h
    np.clip(a[:, 0], lo, hi, out=a[:, 0])
    np.clip(a[:, 1], lo, hi, out=a[:, 1])
    return a


@tracked_phase("shrink_relax")
def shrink_relax(base, target, rng, max_iter=72, heat=0.0, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(np.asarray(base, dtype=float))
    if len(a) == 0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15 or target <= 0.0:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= target / cur
        a = center_layout(a)
    for it in range(int(max_iter)):
        if time_left() < 0.04:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        if heat > 0.0 and it % 4 == 0:
            k = max(1, min(len(a) // 20, len(a)))
            idx = rng.choice(len(a), size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)
        first, second = np.triu_indices(len(a), 1)
        if len(first) == 0:
            return center_layout(wrap_angles(a))
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            return center_layout(wrap_angles(a))
        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.5)
        f1 = first[ids]
        f2 = second[ids]
        disp = np.zeros((len(a), 2), dtype=float)
        for d in range(2):
            disp[:, d] = np.bincount(
                f1, weights=0.5 * delta * v[:, d], minlength=len(a)
            ) - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a))
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(
            f2, minlength=len(a)
        )
        disp /= np.maximum(deg, 1)[:, None]
        step = 0.65 + 0.20 * rng.random()
        a[:, :2] += step * disp
        if it % 10 == 0:
            a[:, 0] += rng.normal(0.0, 0.0015, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0015, size=len(a))
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=5e-7):
        return center_layout(wrap_angles(a))
    return None


def perturb_layout(layout, rng, strength=0.10):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.12 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 1:
        k2 = max(1, min(n, max(1, int(0.06 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, strength * 0.035, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.035, size=len(idx2))
    return wrap_angles(center_layout(a))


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
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": best,
            "final_best_side": best,
            "valid_seeds": int(STATS.get("valid_seeds", 0)),
            "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
            "elapsed": time.time() - PROCESS_START,
        }
    )
    _dump_json(STATS_PATH, STATS)


def _valid_layout_for_n(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr, tol=1e-6):
        return None
    return arr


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

    if n <= 1 or math.isqrt(n) * math.isqrt(n) == n:
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n), cache)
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
            STATS.update(
                {
                    "n": n,
                    "elapsed": time.time() - PROCESS_START,
                    "best_side": layout_side(val) if val else None,
                    "final_best_side": layout_side(val) if val else None,
                    "valid_seeds": int(STATS.get("valid_seeds", 0)),
                    "accepted_improvements": int(
                        STATS.get("accepted_improvements", 0)
                    ),
                }
            )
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
        st = phase_stats("accept")
        st["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("accept_prepare", error)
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
            st["accepted"] += 1
            STATS["accepted_improvements"] = (
                int(STATS.get("accepted_improvements", 0)) + 1
            )
            return True
        return False

    try:
        rot = best_global_rotation(
            best_layout, coarse=64 if n <= 160 else 42, fine=18 if n <= 160 else 12
        )
        accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    new_deadline = PROCESS_START + 0.40 * WALL_BUDGET
    seeds = []
    try:
        cand, s, seeds = structural_search(
            n, best_side, rng, min(new_deadline, time.time() + 2.9)
        )
        if cand is not None:
            accept(cand)
        for sd in seeds[:8]:
            if layout_side(sd) < best_side:
                accept(sd)
    except Exception as error:
        record_exception("structural_search_phase", error)

    try:
        if time_left() > 1.3:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 36,
                fine=16 if n <= 160 else 8,
            )
            accept(rot)
    except Exception as error:
        record_exception("post_structural_rotation", error)

    base_pool = [best_layout.copy()]
    for sd in seeds:
        if len(base_pool) < 8:
            base_pool.append(sd.copy())

    fracs = [0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.30, 0.40, 0.52, 0.65, 0.78, 0.90]
    max_attempts = 42 if n <= 120 else 30
    attempt = 0
    while time_left() > 0.82 and attempt < max_attempts:
        attempt += 1
        if attempt % 3 == 0 and len(base_pool) > 1:
            base = base_pool[int(rng.integers(0, len(base_pool)))].copy()
        else:
            base = best_layout.copy()
        if attempt % 4 == 0:
            base = perturb_layout(base, rng, 0.04 + 0.10 * rng.random())

        low = math.sqrt(float(n))
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-10:
            target = best_side - gap * frac
        else:
            target = best_side * 0.9995
        if target <= low:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        stop_at = time.time() + max(0.25, min(0.72, time_left() * 0.30))
        if n <= 80:
            heat = 0.010 if attempt % 2 == 0 else 0.005 if attempt % 3 == 0 else 0.0
        else:
            heat = 0.006 if attempt % 3 == 0 else 0.0
        iters = 74 if n <= 120 else 54
        cand = shrink_relax(
            base, target, rng, max_iter=iters, heat=heat, stop_at=stop_at
        )
        if cand is None or not is_overlap_free(cand, tol=5e-7):
            if time_left() < 0.55:
                break
            continue
        if n <= 175 and time_left() > 0.45:
            try:
                crot = best_global_rotation(
                    cand, coarse=24 if n <= 120 else 18, fine=6
                )
                if layout_side(crot) < layout_side(cand) - 1e-12:
                    cand = crot
            except Exception as error:
                record_exception("attempt_rotation", error)
        accepted_now = accept(cand)
        if accepted_now and time_left() > 1.2:
            try:
                crot = best_global_rotation(
                    best_layout, coarse=28 if n <= 140 else 20, fine=8
                )
                accept(crot)
            except Exception as error:
                record_exception("accepted_rotation", error)
        if time_left() < 0.62:
            break

    try:
        if time_left() > 0.25:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 180 else 64,
                fine=32 if n <= 180 else 14,
            )
            accept(rot)
    except Exception as error:
        record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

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
    except Exception as error:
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
        except Exception as error2:
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
