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
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 7.7
HARD_BUDGET = 9.2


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
            except Exception as error:
                record_exception(name, error)
                raise
            finally:
                stat["seconds"] += time.time() - started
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


@tracked_phase("best_global_rotation")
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
    except Exception:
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


def wedge_local_points(shape, p, q):
    p = max(0, int(p))
    q = max(0, int(q))
    pts = []
    if shape == 0:
        for i in range(p):
            for j in range(q):
                pts.append((float(i), float(j)))
    elif shape == 1:
        for i in range(p):
            m = min(q, p - i)
            for j in range(max(0, m)):
                pts.append((float(i), float(j)))
    elif shape == 2:
        for i in range(p):
            m = min(q, i + 1)
            for j in range(m):
                pts.append((float(i), float(j)))
    elif shape == 3:
        r = p
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                if abs(i) + abs(j) <= r:
                    pts.append((float(i), float(j)))
    return np.asarray(pts, dtype=float) if pts else np.zeros((0, 2), dtype=float)


def wedge_count(shape, p, q):
    p = max(0, int(p))
    q = max(0, int(q))
    if shape == 0:
        return p * q
    if shape == 1:
        return sum(min(q, p - i) for i in range(p) if p - i > 0)
    if shape == 2:
        return sum(min(q, i + 1) for i in range(p))
    if shape == 3:
        r = p
        return 1 + 2 * r * (r + 1)
    return 0


@tracked_phase("wedge_mix_build")
def build_wedge_at_H(
    n, H, theta, shape, p, q, padx, pady, ox, oy,
    sel_mode, patches, mirror_mode
):
    if H <= 0.5:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    local = wedge_local_points(shape, p, q)
    R0 = len(local)
    if patches > 0 and R0 == 0:
        return None
    rots = np.zeros((0, 3), dtype=float)
    if R0 > 0:
        if H < hth + 0.5 + 1e-12:
            return None
        c, s = math.cos(theta), math.sin(theta)
        lx = local[:, 0]
        ly = local[:, 1]
        wx = c * lx - s * ly
        wy = s * lx + c * ly
        mnx = float(np.min(wx))
        mny = float(np.min(wy))
        base_x = -H + hth + float(padx) * H - mnx
        base_y = -H + hth + float(pady) * H - mny
        lower = np.column_stack(
            [wx + base_x, wy + base_y, np.full(R0, theta, dtype=float)]
        )
        if np.any(np.abs(lower[:, 0]) + hth > H + 1e-9) or np.any(
            np.abs(lower[:, 1]) + hth > H + 1e-9
        ):
            return None
        rots = lower
        if int(patches) >= 2:
            upper = lower.copy()
            if int(mirror_mode) == 0:
                upper[:, 0] = -lower[:, 0]
                upper[:, 1] = -lower[:, 1]
                upper[:, 2] = theta
            elif int(mirror_mode) == 1:
                upper[:, 0] = -lower[:, 1]
                upper[:, 1] = -lower[:, 0]
                upper[:, 2] = -theta
            elif int(mirror_mode) == 2:
                upper[:, 0] = -lower[:, 1]
                upper[:, 1] = lower[:, 0]
                upper[:, 2] = theta + math.pi / 2.0
            else:
                upper[:, 0] = lower[:, 1]
                upper[:, 1] = -lower[:, 0]
                upper[:, 2] = theta + math.pi / 2.0
            if (
                np.all(np.abs(upper[:, 0]) + hth <= H + 1e-9)
                and np.all(np.abs(upper[:, 1]) + hth <= H + 1e-9)
            ):
                sep_cross = _batch_sep(
                    lower[:, 0], lower[:, 1],
                    np.full(len(lower), theta, dtype=float), upper
                )
                if sep_cross.size == 0 or np.min(sep_cross) >= -1e-7:
                    rots = np.vstack([lower, upper])

    R = len(rots)
    if R > n:
        return None

    lo_x = -H + 0.5 - float(ox)
    hi_x = H - 0.5 - float(ox)
    lo_y = -H + 0.5 - float(oy)
    hi_y = H - 0.5 - float(oy)
    imin = int(math.ceil(lo_x - 1e-12))
    imax = int(math.floor(hi_x + 1e-12))
    jmin = int(math.ceil(lo_y - 1e-12))
    jmax = int(math.floor(hi_y + 1e-12))
    if imin > imax or jmin > jmax:
        return None
    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()
    if R:
        sep = _batch_sep(axx, axy, np.zeros(len(axx), dtype=float), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            axx = axx[keep]
            axy = axy[keep]
    need = n - R
    if need < 0 or len(axx) < need:
        return None
    if need > 0:
        if sel_mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 1:
            score = axx * axx + axy * axy
        elif sel_mode == 2:
            score = -axx + axy
        elif sel_mode == 3:
            score = axx - axy
        elif sel_mode == 4:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 5:
            score = axx * axy
        elif sel_mode == 6:
            score = -(axx * axy)
        elif sel_mode == 7:
            score = 0.45 * (axx * axy) + 0.08 * (axx * axx + axy * axy)
        elif sel_mode == 8:
            score = np.abs(axx * axy) - 0.05 * (axx * axx + axy * axy)
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        axis_pts = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)

    if R:
        arr = np.vstack([rots, axis_pts]) if len(axis_pts) else rots.copy()
    else:
        arr = axis_pts.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("wedge_mix_auto")
def auto_wedge(
    n, theta, shape, p, q, padx, pady, ox, oy,
    sel_mode, patches, mirror_mode
):
    if wedge_count(shape, p, q) == 0 and int(patches) > 0:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    root = math.sqrt(max(1, n))
    lo = max(0.53, 0.70 * 0.5 * root)
    if int(patches) > 0:
        lo = max(lo, hth + 0.505)
    hi = max(lo + 0.8, 0.5 * (root + 3.4))
    best = build_wedge_at_H(
        n, hi, theta, shape, p, q, padx, pady, ox, oy,
        sel_mode, patches, mirror_mode
    )
    if best is None:
        return None
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        cand = build_wedge_at_H(
            n, mid, theta, shape, p, q, padx, pady, ox, oy,
            sel_mode, patches, mirror_mode
        )
        if cand is None:
            lo = mid
        else:
            hi = mid
            best = cand
        if hi - lo < 1e-4:
            break
    cand = build_wedge_at_H(
        n, hi, theta, shape, p, q, padx, pady, ox, oy,
        sel_mode, patches, mirror_mode
    )
    return cand if cand is not None else best


@tracked_phase("wedge_mix_generation")
def generate_wedge_seeds(n, rng, deadline, max_builds=150):
    if n < 2:
        return []
    seeds = []
    angles = [
        math.pi / 4.0,
        3.0 * math.pi / 8.0,
        -math.pi / 4.0,
        -3.0 * math.pi / 8.0,
        0.7179,
        1.18185,
        math.pi / 8.0,
        -math.pi / 8.0,
        1.48276,
        0.80684,
    ]
    p_center = max(3, min(12, int(0.58 * math.sqrt(n)) + 1))
    p_try = [p for p in (p_center - 1, p_center, p_center + 1) if 2 <= p <= 12]
    pads = [
        (0.02, 0.02), (0.00, 0.00), (0.08, 0.04), (0.04, 0.08),
        (0.12, 0.06), (0.06, 0.12), (0.16, 0.10), (0.10, 0.16),
    ]
    offs = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5), (0.25, 0.25)]
    modes = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    combos = [
        (0.02, 0.02, 0.0, 0.0, 5),
        (0.00, 0.00, 0.0, 0.0, 0),
        (0.08, 0.04, 0.0, 0.0, 5),
        (0.04, 0.08, 0.5, 0.5, 6),
        (0.12, 0.06, 0.0, 0.5, 1),
        (0.02, 0.10, 0.25, 0.25, 7),
    ]

    for md in (5, 0, 6, 1):
        if time.time() > deadline and seeds:
            break
        arr = auto_wedge(n, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, md, 0, 0)
        if arr is not None:
            seeds.append((layout_side(arr), arr))

    probes = []
    for th in angles:
        for p in p_try:
            for q in (2, 3):
                if wedge_count(0, p, q) <= n:
                    probes.append(
                        (th, 0, p, q, 0.02, 0.02, 0.0, 0.0, 5, 2, 1)
                    )
                    probes.append(
                        (th, 0, p, q, 0.00, 0.00, 0.0, 0.0, 0, 2, 0)
                    )
            if wedge_count(0, p, 2) <= n:
                probes.append(
                    (th, 0, p, 2, 0.08, 0.04, 0.0, 0.0, 6, 1, 0)
                )
    for th in (math.pi / 4.0, 3.0 * math.pi / 8.0, 0.7179, 1.18185, -math.pi / 4.0):
        for p in p_try:
            for shape in (1, 2):
                for q in (3, 4):
                    if wedge_count(shape, p, q) <= n:
                        probes.append(
                            (th, shape, p, q, 0.02, 0.02, 0.0, 0.0, 5, 1, 0)
                        )

    builds = 0
    for tpl in probes:
        if time.time() > deadline or builds >= max_builds:
            break
        th, shape, p, q, px, py, ox, oy, md, patch, mir = tpl
        arr = auto_wedge(
            n, th, shape, p, q, px, py, ox, oy, md, patch, mir
        )
        builds += 1
        if arr is not None:
            seeds.append((layout_side(arr), arr))

    attempts = 0
    pvals = sorted(set(range(2, 13)), key=lambda z: (abs(z - p_center), z))[:9]
    while (
        builds < max_builds
        and time.time() < deadline
        and attempts < 5 * max_builds
    ):
        attempts += 1
        th = angles[int(rng.integers(len(angles)))]
        shape = int(rng.integers(0, 4))
        p = int(pvals[int(rng.integers(len(pvals)))])
        q = int(rng.integers(1, 7))
        cnt = wedge_count(shape, p, q)
        if cnt < 1 or cnt > n:
            continue
        patch = int(rng.choice([1, 2]))
        if patch == 2 and 2 * cnt > n + 6:
            patch = 1
        mir = int(rng.integers(0, 4)) if patch == 2 else 0
        px, py = pads[int(rng.integers(len(pads)))]
        ox, oy = offs[int(rng.integers(len(offs)))]
        md = int(modes[int(rng.integers(len(modes)))])
        arr = auto_wedge(
            n, th, shape, p, q, px, py, ox, oy, md, patch, mir
        )
        builds += 1
        if arr is not None:
            seeds.append((layout_side(arr), arr))

    if not seeds:
        for combo in combos:
            if time.time() > deadline:
                break
            px, py, ox, oy, md = combo
            arr = auto_wedge(
                n, 0.0, 0, 0, 0, px, py, ox, oy, md, 0, 0
            )
            if arr is not None:
                seeds.append((layout_side(arr), arr))
                break
    seeds.sort(key=lambda item: item[0])
    return seeds[:22]


def build_mix_at_H(n, H, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    if H <= 0.5:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H < hth + 0.5 + 1e-12:
        return None
    rots = np.zeros((0, 3), dtype=float)
    if P > 0 and Q > 0:
        ux, uy = math.cos(theta), math.sin(theta)
        vx, vy = -math.sin(theta), math.cos(theta)
        rel = []
        for i in range(int(P)):
            for j in range(int(Q)):
                rel.append([i * ux - j * vx, i * uy - j * vy])
        rel = np.asarray(rel, dtype=float)
        mnx, mny = float(np.min(rel[:, 0])), float(np.min(rel[:, 1]))
        base_x = -H + hth + float(padx) * H - mnx
        base_y = -H + hth + float(pady) * H - mny
        lower = rel + np.array([base_x, base_y], dtype=float)
        if np.any(np.abs(lower[:, 0]) + hth > H + 1e-9) or np.any(
            np.abs(lower[:, 1]) + hth > H + 1e-9
        ):
            return None
        lower_rot = np.column_stack(
            [lower, np.full(len(lower), theta, dtype=float)]
        )
        rots = lower_rot
        if bool(two_patches):
            upper = lower_rot.copy()
            upper[:, 0] *= -1.0
            upper[:, 1] *= -1.0
            if np.any(np.abs(upper[:, 0]) + hth > H + 1e-9) or np.any(
                np.abs(upper[:, 1]) + hth > H + 1e-9
            ):
                return None
            sep_cross = _batch_sep(
                lower[:, 0], lower[:, 1], np.full(len(lower), theta), upper
            )
            if sep_cross.size and np.min(sep_cross) < -1e-7:
                rots = lower_rot
            else:
                rots = np.vstack([lower_rot, upper])

    R = len(rots)
    if R > n:
        return None

    half = 0.5
    lo_x = -H + half - float(ox)
    hi_x = H - half - float(ox)
    lo_y = -H + half - float(oy)
    hi_y = H - half - float(oy)
    imin = int(math.ceil(lo_x - 1e-12))
    imax = int(math.floor(hi_x + 1e-12))
    jmin = int(math.ceil(lo_y - 1e-12))
    jmax = int(math.floor(hi_y + 1e-12))
    if imin > imax or jmin > jmax:
        return None
    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()
    if R:
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            axx = axx[keep]
            axy = axy[keep]
    need = n - R
    if need < 0 or len(axx) < need:
        return None
    if need > 0:
        if sel_mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 1:
            score = axx * axx + axy * axy
        elif sel_mode == 2:
            score = -axx + axy
        elif sel_mode == 3:
            score = axx - axy
        elif sel_mode == 4:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        sel_x = axx[order]
        sel_y = axy[order]
        axis_pts = np.column_stack(
            [sel_x, sel_y, np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)

    if R:
        arr = np.vstack([rots, axis_pts]) if len(axis_pts) else rots.copy()
    else:
        arr = axis_pts.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("diagonal_mix_build")
def auto_mix(n, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    root = math.sqrt(max(1, n))
    lo = max(0.78, 0.90 * 0.5 * root)
    hi = max(lo + 0.6, 0.5 * (root + 3.4))
    best = build_mix_at_H(
        n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
    )
    if best is None:
        return None
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        cand = build_mix_at_H(
            n, mid, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
        )
        if cand is None:
            lo = mid
        else:
            hi = mid
            best = cand
        if hi - lo < 1e-4:
            break
    cand = build_mix_at_H(
        n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
    )
    return cand if cand is not None else best


@tracked_phase("diagonal_mix_generation")
def generate_mix_seeds(n, rng, deadline):
    if n < 2:
        return []
    pvals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
    qvals = [2, 3, 4]
    thetas = [math.pi / 4.0, -math.pi / 4.0, 0.78, -0.78]
    pads = [
        (0.02, 0.02),
        (0.10, 0.06),
        (0.16, 0.10),
        (0.08, 0.16),
        (0.22, 0.18),
        (0.28, 0.10),
        (0.10, 0.28),
        (0.34, 0.30),
    ]
    offsets = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5), (0.25, 0.25)]
    templates = []
    for P in pvals:
        for Q in qvals:
            if 2 * P * Q > n:
                continue
            for th in (thetas[0], thetas[1], 0.78):
                for pad in pads[:5]:
                    for off in offsets[:3]:
                        modes = (0, 2, 3) if n <= 90 else (0, 1)
                        for md in modes:
                            templates.append(
                                (th, P, Q, pad[0], pad[1], off[0], off[1], md, True)
                            )
    for P in pvals:
        for Q in qvals:
            if P * Q > n:
                continue
            for th in (thetas[0], thetas[1]):
                templates.append(
                    (th, P, Q, 0.12, 0.10, 0.0, 0.0, 0, False)
                )
    templates.append((0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, True))
    templates.append((0.0, 0, 0, 0.0, 0.0, 0.5, 0.5, 0, True))
    if not templates:
        return []
    order = rng.permutation(len(templates))
    limit = min(len(templates), 150 if n <= 120 else 105)
    seeds = []
    for oi in order[:limit]:
        if time.time() > deadline:
            break
        th, P, Q, px, py, ox, oy, md, two = templates[int(oi)]
        arr = auto_mix(n, th, P, Q, px, py, ox, oy, md, two)
        if arr is not None:
            seeds.append((layout_side(arr), arr))
    seeds.sort(key=lambda item: item[0])
    return seeds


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


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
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
            iters = max(12, iters // 2)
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
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": layout_side(out_val) if out_val else None,
            "elapsed": time.time() - PROCESS_START,
        }
    )
    _dump_json(STATS_PATH, STATS)


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))

    best_layout = None
    best_side = float("inf")

    cold = os.environ.get("SEARCH_COLD_START") == "1"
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
            return True
        return False

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if (
                arr.ndim == 2
                and arr.shape == (n, 3)
                and np.all(np.isfinite(arr))
            ):
                val = arr.tolist()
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

    if best_side > layout_side(best_layout) + 1e-12:
        best_side = layout_side(best_layout)

    diverse = []

    new_deadline = PROCESS_START + max(3.25, 0.36 * HARD_BUDGET)
    new_batches = 0
    while time.time() < new_deadline and time_left() > 1.25:
        new_batches += 1
        local_deadline = min(new_deadline, time.time() + 0.72)
        seeds = generate_wedge_seeds(
            n, rng, local_deadline,
            max_builds=(155 if n <= 160 else 115)
        )
        if not seeds:
            if time.time() < new_deadline:
                arr = auto_wedge(
                    n, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0
                )
                if arr is not None:
                    seeds = [(layout_side(arr), arr)]
            if not seeds:
                break
        for _, arr in seeds[:14]:
            if len(diverse) < 24:
                diverse.append(arr.copy())
        for _, arr in seeds[:9]:
            if time.time() > new_deadline:
                break
            if layout_side(arr) < best_side - 1e-9:
                accept(arr)

    root_int = math.isqrt(n)
    if root_int * root_int == n and best_side <= math.sqrt(n) + 1e-9:
        if alarm_set:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
            except Exception:
                pass
        final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
        res = certify_candidate(n, final)
        if res is None:
            res = certify_candidate(n, best_layout)
        final = center_layout(res[0]) if res is not None else center_layout(grid_layout(n))
        write_state(n, final, cache)
        return

    try:
        rot = best_global_rotation(
            best_layout, coarse=64 if n <= 400 else 36, fine=18 if n <= 400 else 10
        )
        if layout_side(rot) < best_side - 1e-12:
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    legacy_mix_end = min(
        PROCESS_START + 0.68 * WALL_BUDGET,
        time.time() + 1.55
    )
    batch = 0
    while time.time() < legacy_mix_end and time_left() > 1.0:
        batch += 1
        local_deadline = min(legacy_mix_end, time.time() + 0.58)
        seeds = generate_mix_seeds(n, rng, local_deadline)
        if not seeds:
            if time.time() < legacy_mix_end:
                arr = grid_layout(n)
                seeds = [(layout_side(arr), arr)]
            else:
                break
        for _, arr in seeds[:8]:
            if len(diverse) < 24:
                diverse.append(arr.copy())
        for _, arr in seeds[:5]:
            if time.time() > legacy_mix_end or time_left() < 1.0:
                break
            if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
                accept(arr)
            cur = arr.copy()
            cur_side = layout_side(cur)
            low = math.sqrt(n)
            gap = max(0.0, cur_side - low)
            factors = (0.040, 0.085, 0.145, 0.235, 0.350)
            for frac in factors:
                if time.time() > legacy_mix_end or time_left() < 0.9:
                    break
                if gap > 1e-9:
                    target = cur_side - gap * frac
                else:
                    target = cur_side * (1.0 - min(0.012, 0.002 + 0.012 * frac))
                if target <= low + 1e-7:
                    target = low + 1e-6
                if target >= cur_side - 1e-10:
                    continue
                per_stop = min(legacy_mix_end, time.time() + 0.38)
                cand = penalty_compact(
                    cur,
                    n,
                    rng,
                    target,
                    max_iter=(48 if n <= 80 else 34 if n <= 160 else 24),
                    stop_at=per_stop,
                )
                if cand is None:
                    continue
                cs = layout_side(cand)
                if cs < cur_side - 1e-8 and is_overlap_free(cand, tol=5e-7):
                    cur = cand
                    cur_side = cs
                    accept(cand)

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=24 if n <= 220 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("mid_rotation", error)

    attempt = 0
    max_attempts = 70 if n <= 200 else 40
    fracs = [0.04, 0.08, 0.13, 0.19, 0.27, 0.36, 0.46, 0.58, 0.70, 0.82]
    while time_left() > 0.72 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * 0.9994
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9996

        if attempt % 4 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.04 + 0.10 * rng.random())
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.28, min(0.62, time_left() * 0.34))
        heat = 0.007 if (attempt % 3 == 0) else 0.0
        cand = shrink_relax(
            base,
            target,
            rng,
            max_iter=(88 if n <= 250 else 56),
            heat=heat,
            stop_at=stop_at,
        )
        if cand is None and time_left() > 1.0:
            cand = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(42 if n <= 90 else 30 if n <= 170 else 22),
                stop_at=min(stop_at + 0.15, time.time() + 0.42),
            )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=5e-7):
            continue
        if n <= 180 and time_left() > 0.35:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=24 if n <= 120 else 18, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("attempt_rotation", error)
        accept(cand)
        if time_left() < 0.65:
            break

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 220 else 64,
                fine=32 if n <= 220 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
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
        final = center_layout(grid_layout(n))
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
            write_state(n, center_layout(grid_layout(n)), cache)
        except Exception as error2:
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
