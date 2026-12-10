import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

PROCESS_START = time.time()
WALL_BUDGET = 7.55
HARD_BUDGET = 9.15
NEW_FRACTION = 0.38
NEW_END = PROCESS_START + NEW_FRACTION * WALL_BUDGET

STATS = {"phases": {}, "exceptions": []}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stat(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def add_phase(name, valid=False, accepted=False, seconds=0.0):
    st = phase_stat(name)
    st["calls"] += 1
    if valid:
        st["valid"] += 1
    if accepted:
        st["accepted"] += 1
    st["seconds"] += float(seconds)


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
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


def best_global_rotation(layout, coarse=48, fine=12):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(10, int(coarse))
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
                options={"xatol": 1e-13, "maxiter": 36},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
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
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 260:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception as error:
        record_exception("neighbor_tree", error)
        pairs = None
    if pairs is None or len(pairs) == 0:
        return np.triu_indices(n, 1)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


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


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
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
        record_exception("certify_prepare", error)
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
    except Exception as error:
        record_exception("certify_evaluate", error)
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def corner_points(L, Ks):
    half = 0.5 * float(L)
    axis = np.zeros((0, 3), dtype=float)
    order = sorted(range(4), key=lambda c: -int(Ks[c]))
    for corner in order:
        K = int(Ks[corner])
        if K <= 0:
            continue
        block = []
        for i in range(K):
            for j in range(K - i):
                if corner == 0:
                    x = -half + 0.5 + i
                    y = half - 0.5 - j
                elif corner == 1:
                    x = half - 0.5 - i
                    y = half - 0.5 - j
                elif corner == 2:
                    x = half - 0.5 - i
                    y = -half + 0.5 + j
                else:
                    x = -half + 0.5 + i
                    y = -half + 0.5 + j
                if abs(x) + 0.5 <= half + 1e-9 and abs(y) + 0.5 <= half + 1e-9:
                    block.append([x, y, 0.0])
        if not block:
            continue
        arr = np.asarray(block, dtype=float)
        if len(axis):
            sep = _batch_sep(arr[:, 0], arr[:, 1], arr[:, 2], axis)
            keep = np.min(sep, axis=1) >= -1e-7
            arr = arr[keep]
        if len(arr):
            axis = np.vstack([axis, arr])
    return axis


def lattice_candidates(L, phi, sa, sb):
    half = 0.5 * float(L)
    c, s = math.cos(phi), math.sin(phi)
    h = 0.5 * (abs(c) + abs(s))
    ox = sa * c - sb * s
    oy = sa * s + sb * c
    N = int(math.ceil(L)) + 3
    ii = np.arange(-N, N + 1, dtype=float)
    I, J = np.meshgrid(ii, ii, indexing="ij")
    X = ox + I * c - J * s
    Y = oy + I * s + J * c
    inside = (np.abs(X) + h <= half + 1e-9) & (np.abs(Y) + h <= half + 1e-9)
    return X[inside], Y[inside]


def build_staircase(n, L, Ks, phi, sa, sb, sel_mode):
    t0 = time.time()
    stat = phase_stat("staircase_build")
    stat["calls"] += 1
    try:
        if L <= 0.5 or not np.isfinite(L):
            return None
        axis = corner_points(L, Ks)
        if len(axis) > n:
            return None
        need = n - len(axis)
        if need > 0:
            X, Y = lattice_candidates(L, phi, sa, sb)
            if len(X) == 0:
                return None
            if len(axis):
                sep = _batch_sep(X, Y, np.full(len(X), phi), axis)
                keep = np.min(sep, axis=1) >= -1e-7
                X = X[keep]
                Y = Y[keep]
            if len(X) < need:
                return None
            if sel_mode == 0:
                score = X * X + Y * Y
            elif sel_mode == 1:
                score = np.abs(X - Y) + 0.02 * (X * X + Y * Y)
            elif sel_mode == 2:
                score = -np.maximum(np.abs(X), np.abs(Y))
            elif sel_mode == 3:
                score = -np.abs(X + Y) + 0.02 * (X * X + Y * Y)
            elif sel_mode == 4:
                score = -(X - Y)
            elif sel_mode == 5:
                score = (X - Y)
            else:
                score = X * X + Y * Y
            order = np.argsort(score)[:need]
            rots = np.column_stack([
                X[order], Y[order], np.full(need, phi, dtype=float)
            ])
            arr = np.vstack([axis, rots]) if len(axis) else rots
        else:
            arr = axis
        if len(arr) != n or not np.all(np.isfinite(arr)):
            return None
        arr = center_layout(wrap_angles(arr))
        if layout_side(arr) > L + 1e-5:
            return None
        stat["valid"] += 1
        return arr
    except Exception as error:
        record_exception("build_staircase", error)
        return None
    finally:
        stat["seconds"] += time.time() - t0


def auto_staircase(n, Ks, phi, sa, sb, sel_mode, max_iter=8):
    t0 = time.time()
    stat = phase_stat("staircase_auto")
    stat["calls"] += 1
    try:
        kmax = max(Ks) if Ks else 1.0
        low = max(1.0, math.sqrt(max(1, n)), float(kmax))
        hi = low + 0.65 + max(1.0, 0.18 * math.sqrt(max(1, n)))
        cand = None
        for _ in range(4):
            cand = build_staircase(n, hi, Ks, phi, sa, sb, sel_mode)
            if cand is not None:
                break
            hi += max(1.0, 0.22 * math.sqrt(max(1, n)))
        if cand is None:
            return None
        best = cand
        for _ in range(int(max_iter)):
            mid = 0.5 * (low + hi)
            cand = build_staircase(n, mid, Ks, phi, sa, sb, sel_mode)
            if cand is not None:
                hi = mid
                best = cand
            else:
                low = mid
        stat["valid"] += 1
        return best
    finally:
        stat["seconds"] += time.time() - t0


def make_templates(n, rng):
    base = max(0, math.isqrt(max(1, n)) - 1)
    phis = [
        math.pi / 4.0, 0.45, 0.55, 0.35, 0.65,
        0.25, 0.75, 0.0, 0.15, 0.85, 0.40, 0.60,
    ]
    shifts = [
        (0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5),
        (0.5, 0.25), (0.25, 0.5), (0.25, 0.25), (0.75, 0.25),
    ]
    sels = [1, 0, 2, 3, 4, 5]

    head = []
    for d in (0, -1, 1):
        k = max(0, base + d)
        for small in (1, 0, 2):
            head.append((k, small, k, small, math.pi / 4.0, 0.5, 0.0, 1))
            head.append((k, small, k, small, math.pi / 4.0, 0.5, 0.5, 1))
            head.append((k, small, k, small, 0.45, 0.5, 0.0, 1))
            head.append((k, small, k, small, 0.55, 0.5, 0.0, 1))
    for d0, d1 in [(-1, 0), (0, -1), (-1, 1), (0, 0), (-2, 0), (0, -2), (-2, 1), (-1, 2)]:
        k0 = max(0, base + d0)
        k2 = max(0, base + d1)
        for small in (1, 0):
            head.append((k0, small, k2, small, 0.45, 0.5, 0.0, 1))
            head.append((k0, small, k2, small, 0.55, 0.5, 0.0, 1))
            head.append((k0, small, k2, small, 0.45, 0.0, 0.0, 1))
            head.append((k0, small, k2, small, math.pi / 4.0, 0.5, 0.0, 1))

    tail = []
    ks = [max(0, base + d) for d in range(-3, 4)]
    for k0 in ks:
        for k2 in ks:
            if abs(k0 - k2) > 2:
                continue
            for small in (0, 1, 2):
                for phi in phis:
                    for sa, sb in shifts:
                        for sel in sels[:3]:
                            tail.append((k0, small, k2, small, phi, sa, sb, sel))
    rng.shuffle(tail)

    seen = set()
    out = []
    for t in head + tail:
        key = (
            t[0], t[1], t[2], t[3], round(float(t[4]), 6),
            round(float(t[5]), 3), round(float(t[6]), 3), int(t[7])
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= 5000:
            break
    return out


def generate_staircase_seeds(n, rng, deadline):
    t0 = time.time()
    stat = phase_stat("staircase_generation")
    stat["calls"] += 1
    templates = make_templates(n, rng)
    base = max(0, math.isqrt(max(1, n)) - 1)
    pool = []
    best_seed = None
    best_seed_side = float("inf")
    idx = 0
    tries = 0
    try:
        while time.time() < deadline and time_left() > 0.65:
            if idx < len(templates):
                ks0, ks1, ks2, ks3, phi, sa, sb, sel = templates[idx]
                idx += 1
            else:
                k0 = max(0, base + int(rng.integers(-3, 4)))
                k2 = max(0, base + int(rng.integers(-3, 4)))
                small = int(rng.integers(0, 3))
                phi = float(rng.uniform(0.0, math.pi / 2.0))
                sa = float(rng.choice([0.0, 0.25, 0.5, 0.75]))
                sb = float(rng.choice([0.0, 0.25, 0.5, 0.75]))
                sel = int(rng.integers(0, 6))
                ks0, ks1, ks2, ks3 = k0, small, k2, small
            tries += 1
            Ks = (int(ks0), int(ks1), int(ks2), int(ks3))
            axis_est = sum(K * (K + 1) // 2 for K in Ks)
            if axis_est > n + 40:
                continue
            cand = auto_staircase(n, Ks, float(phi), float(sa), float(sb), int(sel))
            if cand is None:
                continue
            s = layout_side(cand)
            if s < best_seed_side - 1e-10:
                best_seed_side = s
                best_seed = cand
            if len(pool) < 28:
                pool.append((s, cand))
            else:
                j = max(range(len(pool)), key=lambda ii: pool[ii][0])
                if s < pool[j][0]:
                    pool[j] = (s, cand)
        pool.sort(key=lambda item: item[0])
        stat["valid"] += 1 if best_seed is not None else 0
        return pool, best_seed
    finally:
        stat["seconds"] += time.time() - t0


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


def shrink_relax(base, target, rng, max_iter=80, heat=0.0, stop_at=None):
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
        if time_left() < 0.03:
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
        first, second = neighbor_pairs(a, radius=1.55, max_pairs=250000)
        if len(first) == 0:
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            continue
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            continue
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
            disp[:, d] = (
                np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=len(a))
                - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a))
            )
        deg = (
            np.bincount(f1, minlength=len(a))
            + np.bincount(f2, minlength=len(a))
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


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0:3 * n:3]
    y = z[1:3 * n:3]
    th = z[2:3 * n:3]
    c = np.cos(th)
    s = np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    dh = 0.5 * (-np.sign(c) * s + np.sign(s) * c)

    half_L = 0.5 * float(L)
    v1 = np.maximum(0.0, h + x - half_L)
    v2 = np.maximum(0.0, h - x - half_L)
    v3 = np.maximum(0.0, h + y - half_L)
    v4 = np.maximum(0.0, h - y - half_L)
    F = rho_fit * float((v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4).sum())
    gx = rho_fit * 2.0 * (v1 - v2)
    gy = rho_fit * 2.0 * (v3 - v4)
    gth = rho_fit * 2.0 * (v1 + v2 + v3 + v4) * dh

    P = len(first)
    if P > 0:
        ci = c[first]
        si = s[first]
        cj = c[second]
        sj = s[second]
        dx = x[first] - x[second]
        dy = y[first] - y[second]

        uix, uiy = ci, si
        vix, viy = -si, ci
        ujx, ujy = cj, sj
        vjx, vjy = -sj, cj

        pr0 = dx * uix + dy * uiy
        pr1 = dx * vix + dy * viy
        pr2 = dx * ujx + dy * ujy
        pr3 = dx * vjx + dy * vjy

        cij = ci * cj + si * sj
        sij = si * cj - ci * sj

        dui0 = np.ones(P)
        dui1 = np.zeros(P)
        dui2 = cij
        dui3 = sij
        dvi0 = np.zeros(P)
        dvi1 = np.ones(P)
        dvi2 = -sij
        dvi3 = cij
        duj0 = cij
        duj1 = -sij
        duj2 = np.ones(P)
        duj3 = np.zeros(P)
        dvj0 = sij
        dvj1 = cij
        dvj2 = np.zeros(P)
        dvj3 = np.ones(P)

        pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
        dui = np.stack([dui0, dui1, dui2, dui3], axis=1)
        dvi = np.stack([dvi0, dvi1, dvi2, dvi3], axis=1)
        duj = np.stack([duj0, duj1, duj2, duj3], axis=1)
        dvj = np.stack([dvj0, dvj1, dvj2, dvj3], axis=1)

        H = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))
        sep = np.abs(pr) - H
        kmax = np.argmax(sep, axis=1)
        row = np.arange(P)

        prbest = pr[row, kmax]
        sepmax = sep[row, kmax]
        spm = np.sign(prbest)

        ax_x = np.stack([uix, vix, ujx, vjx], axis=1)
        ax_y = np.stack([uiy, viy, ujy, vjy], axis=1)
        uk_x = ax_x[row, kmax]
        uk_y = ax_y[row, kmax]

        e = np.maximum(0.0, -sepmax)
        coeff = -2.0 * e * rho_ov

        gxi = coeff * spm * uk_x
        gyi = coeff * spm * uk_y

        dproj_dth_i = np.where(
            kmax == 0,
            dx * vix + dy * viy,
            np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0),
        )
        dproj_dth_j = np.where(
            kmax == 2,
            dx * vjx + dy * vjy,
            np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0),
        )

        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)
        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)

        F += rho_ov * float(np.sum(e * e))
        gx = (
            gx
            + np.bincount(first, weights=gxi, minlength=n)
            + np.bincount(second, weights=-gxi, minlength=n)
        )
        gy = (
            gy
            + np.bincount(first, weights=gyi, minlength=n)
            + np.bincount(second, weights=-gyi, minlength=n)
        )
        gth = (
            gth
            + np.bincount(first, weights=gthi, minlength=n)
            + np.bincount(second, weights=gthj, minlength=n)
        )

    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g


def penalty_compact(seed, n, rng, target, max_iter=32, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target < 1.41421356237 and n > 1:
        return None
    hmax = 0.5 * float(np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))))
    if target < 2.0 * hmax + 1e-7:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        scale = float(target) / cur_side
        a[:, :2] *= scale
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-9):
            return None

    if n <= 260:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.90, max_pairs=180000)
        if len(first) == 0 and n > 1:
            first, second = np.triu_indices(n, 1)

    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    lb = np.full(3 * n, -float(target) / 2.0)
    ub = np.full(3 * n, float(target) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))

    stages = (60.0, 600.0, 6000.0)
    for rho in stages:
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(10, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": iters,
                    "maxfun": 3 * iters,
                    "ftol": 1e-12,
                    "gtol": 1e-8,
                },
            )
            z = res.x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            return None

    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        return None
    if max_overlap_layout(new) > 5e-7:
        return None
    if layout_side(new) > float(target) + 2e-4:
        return None
    return new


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
        if key not in cache:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = (
                    center_layout(gr[0]).tolist() if gr is not None else g.tolist()
                )
            except Exception as error:
                record_exception("write_state_grid", error)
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
        except Exception as error:
            record_exception("write_state_none", error)
            out_val = []

    if changed:
        _dump_json(INCUMBENTS, cache)

    _dump_json(RESULT, {key: out_val})
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": layout_side(out_val) if out_val else None,
        "elapsed": time.time() - PROCESS_START,
    })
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

    stat_accept = phase_stat("accept")

    def accept(cand):
        nonlocal best_layout, best_side
        stat_accept["calls"] += 1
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
            stat_accept["accepted"] += 1
            return True
        return False

    # Structural primitive phase: two opposite anchored staircase blocks plus
    # a rotated lattice filling the remaining diagonal band.
    pool, seed = generate_staircase_seeds(n, rng, NEW_END)
    diverse = []
    if pool:
        for _, cand in pool[:18]:
            res = certify_candidate(n, cand)
            if res is None:
                continue
            arr, side, _ = res
            if len(diverse) < 10:
                diverse.append(arr.copy())
            if side < best_side - 1e-10:
                if accept(arr):
                    if len(diverse) < 10:
                        diverse.append(best_layout.copy())

    if (not cold) and best_layout is not None and len(diverse) < 10:
        res = certify_candidate(n, best_layout)
        if res is not None:
            diverse.append(res[0].copy())

    # First global orientation cleanup.
    try:
        t0 = time.time()
        rot = best_global_rotation(
            best_layout, coarse=48 if n <= 220 else 32, fine=12 if n <= 220 else 8
        )
        add_phase("global_rotation", valid=rot is not None, seconds=time.time() - t0)
        if rot is not None:
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    fracs = [0.06, 0.12, 0.20, 0.30, 0.42, 0.55, 0.70, 0.83]
    max_attempts = 10
    attempt = 0
    while time_left() > 0.85 and attempt < max_attempts:
        attempt += 1
        side_now = best_side
        low = math.sqrt(n)
        gap = max(0.0, side_now - low)
        frac = fracs[(attempt - 1) % len(fracs)]
        if gap > 1e-9:
            target = side_now - gap * frac
        else:
            target = side_now * 0.9992
        if target <= low + 1e-6:
            target = low + 1e-6
        if target >= side_now - 1e-9:
            target = side_now * 0.9995

        if attempt % 3 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 1:
            base = perturb_layout(
                best_layout, rng, 0.02 + 0.07 * float(rng.random())
            )
        else:
            base = best_layout.copy()

        allowed = max(0.22, min(0.56, time_left() * 0.26))
        stop_at = min(
            PROCESS_START + WALL_BUDGET - 0.22,
            time.time() + allowed,
        )

        t0 = time.time()
        cand = shrink_relax(
            base,
            target,
            rng,
            max_iter=88 if n <= 200 else 54,
            heat=0.010 if attempt % 4 == 0 else 0.0,
            stop_at=stop_at,
        )
        add_phase("shrink_relax", valid=cand is not None, seconds=time.time() - t0)
        if cand is not None:
            accept(cand)

        if time.time() < stop_at and time_left() > 0.75:
            t0 = time.time()
            cand2 = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=36 if n <= 80 else 28 if n <= 160 else 22,
                stop_at=stop_at,
            )
            add_phase(
                "penalty_compact", valid=cand2 is not None,
                seconds=time.time() - t0
            )
            if cand2 is not None:
                accept(cand2)

        if attempt % 2 == 0 and time_left() > 0.70:
            try:
                t0 = time.time()
                rot = best_global_rotation(
                    best_layout,
                    coarse=32 if n <= 180 else 24,
                    fine=8 if n <= 180 else 6,
                )
                add_phase(
                    "global_rotation", valid=rot is not None,
                    seconds=time.time() - t0
                )
                if rot is not None:
                    accept(rot)
            except Exception as error:
                record_exception("attempt_rotation", error)

    try:
        if time_left() > 0.30:
            t0 = time.time()
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=20 if n <= 220 else 10,
            )
            add_phase(
                "global_rotation", valid=rot is not None,
                seconds=time.time() - t0
            )
            if rot is not None:
                accept(rot)
    except Exception as error:
        record_exception("final_rotation", error)

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        final = center_layout(grid_layout(n))
    else:
        final = center_layout(res[0])
    write_state(n, final, cache)


def main():
    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_timer", error)
        try:
            n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
            cache = load_incumbents()
            key = str(n)
            out_val = cache.get(key)
            if out_val is None:
                out_val = center_layout(grid_layout(n)).tolist()
                cache[key] = out_val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: out_val})
            STATS.update({
                "n": n,
                "seed": int(os.environ.get("SEARCH_SEED", "0")),
                "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                "best_side": layout_side(out_val) if out_val else None,
                "elapsed": time.time() - PROCESS_START,
                "watchdog": True,
            })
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
    finally:
        if alarm_set:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            except Exception as error:
                record_exception("clear_alarm", error)


if __name__ == "__main__":
    main()
