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
WALL_BUDGET = 7.9
HARD_BUDGET = 9.2

STATS = {
    "phases": {},
    "exceptions": [],
    "valid_seeds": 0,
    "accepted_improvements": 0,
}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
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
        max(
            np.max(xr + h) - np.min(xr - h),
            np.max(yr + h) - np.min(yr - h),
        )
    )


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
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[: min(len(minima), 8)]:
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
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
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


def triangle_count(m):
    m = int(m)
    if m <= 0:
        return 0
    return m * (m + 1) // 2


def axis_count(m1, m2, corner_mask):
    return (
        triangle_count(m1)
        + triangle_count(m2)
        + (1 if (corner_mask & 1) else 0)
        + (1 if (corner_mask & 2) else 0)
    )


def _axis_triangles(H, m1, m2, corner_mask):
    pts = []
    m1 = int(m1)
    m2 = int(m2)
    if m1 > 0:
        for j in range(m1):
            row = m1 - j
            for i in range(row):
                pts.append([-H + 0.5 + i, H - 0.5 - j, 0.0])
    if m2 > 0:
        for j in range(m2):
            row = m2 - j
            for i in range(row):
                pts.append([H - 0.5 - i, -H + 0.5 + j, 0.0])
    if corner_mask & 1:
        pts.append([-H + 0.5, -H + 0.5, 0.0])
    if corner_mask & 2:
        pts.append([H - 0.5, H - 0.5, 0.0])
    if not pts:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(pts, dtype=float)


@tracked_phase("staircase_build")
def build_staircase_at_H(n, H, m1, m2, theta, mode, corner_mask, shift, deadline):
    if H <= 0.0 or time.time() > deadline:
        return None
    axis = _axis_triangles(H, m1, m2, corner_mask)
    if len(axis) > n:
        return None
    if len(axis) > 1 and max_overlap_layout(axis) > 1e-7:
        return None
    need = n - len(axis)
    if need < 0:
        return None
    if need == 0:
        return center_layout(wrap_angles(axis))

    c = math.cos(theta)
    s = math.sin(theta)
    hth = 0.5 * (abs(c) + abs(s))
    if H < hth + 1e-9:
        return None

    R = int(1.70 * H) + 4
    vals = np.arange(-R, R + 1, dtype=float)
    I, J = np.meshgrid(vals, vals, indexing="ij")
    ox, oy = float(shift[0]), float(shift[1])
    X = ox + I * c - J * s
    Y = oy + I * s + J * c
    mask = (np.abs(X) + hth <= H + 1e-9) & (np.abs(Y) + hth <= H + 1e-9)
    xs = X[mask]
    ys = Y[mask]
    if len(xs) < need:
        return None

    if len(axis) > 0:
        sep = _batch_sep(xs, ys, np.full(len(xs), theta), axis)
        keep = np.min(sep, axis=1) >= -1e-7
        xs = xs[keep]
        ys = ys[keep]
    if len(xs) < need:
        return None

    if mode == 0:
        score = xs * xs + ys * ys
    elif mode == 1:
        score = (xs + H) * (xs + H) + (ys + H) * (ys + H)
    elif mode == 2:
        score = (xs - H) * (xs - H) + (ys - H) * (ys - H)
    elif mode == 3:
        score = 1000.0 * (xs - ys) * (xs - ys) + xs * xs + ys * ys
    elif mode == 4:
        score = 1000.0 * (xs + ys) * (xs + ys) + xs * xs + ys * ys
    elif mode == 5:
        score = (xs - H) * (xs - H) + (ys + H) * (ys + H)
    elif mode == 6:
        score = (xs + H) * (xs + H) + (ys - H) * (ys - H)
    else:
        score = np.maximum(np.abs(xs), np.abs(ys)) + 0.001 * (xs * xs + ys * ys)

    order = np.argsort(score)[:need]
    rot = np.column_stack(
        [xs[order], ys[order], np.full(need, float(theta), dtype=float)]
    )
    arr = np.vstack([axis, rot]) if len(axis) else rot
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("staircase_auto")
def auto_staircase(n, m1, m2, theta, mode, corner_mask, shift, deadline):
    A = axis_count(m1, m2, corner_mask)
    if A > n:
        return None
    root = math.sqrt(max(1.0, float(n)))
    lo = max(
        0.05,
        0.5 * max(int(m1), int(m2)) + 0.01,
        0.30 * root,
    )
    hi = max(
        lo + 0.75,
        root + 3.0,
        0.5 * (int(m1) + int(m2)) + 2.0,
        0.55 * root + 4.0,
    )

    best = None
    best_side = float("inf")

    def consider(H):
        nonlocal best, best_side
        if time.time() > deadline:
            return
        cand = build_staircase_at_H(
            n, H, m1, m2, theta, mode, corner_mask, shift, deadline
        )
        if cand is not None:
            side = layout_side(cand)
            if side < best_side:
                best = cand
                best_side = side

    consider(hi)
    for _ in range(10):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        cand = build_staircase_at_H(
            n, mid, m1, m2, theta, mode, corner_mask, shift, deadline
        )
        if cand is None:
            lo = mid
        else:
            side = layout_side(cand)
            if side < best_side:
                best = cand
                best_side = side
            hi = mid
    for H in (hi, 0.5 * (lo + hi), lo):
        if time.time() > deadline:
            break
        consider(H)
    return best


def staircase_templates(n):
    root = math.sqrt(max(1.0, float(n)))
    introot = int(math.floor(root))
    mvals = {0}
    for f in (0.25, 0.40, 0.52, 0.62, 0.72, 0.80, 0.88, 0.96, 1.02):
        m = int(round(f * root))
        for d in (-1, 0, 1):
            mm = m + d
            if 0 <= mm <= introot + 2:
                mvals.add(mm)
    for d in range(-2, 3):
        mm = introot - 1 + d
        if 0 <= mm <= introot + 2:
            mvals.add(mm)
    mvals = sorted(mvals)
    m_target = max(0, introot - 1)

    pairs = set()
    for m1 in mvals:
        for m2 in mvals:
            if m1 == m2 or abs(m1 - m2) <= 2:
                if axis_count(m1, m2, 0) <= n + 2:
                    pairs.add((m1, m2))
    for m in (m_target, m_target + 1, max(0, m_target - 1)):
        for dm in (-1, 0, 1):
            m2 = max(0, m + dm)
            if axis_count(m, m2, 3) <= n + 3:
                pairs.add((m, m2))
                pairs.add((m2, m))
    if not pairs:
        pairs = {(0, 0), (1, 1), (0, 1), (1, 0)}
    pairs = sorted(pairs)

    configs = [
        (math.pi / 4.0, 3, 3, (0.0, 0.0)),
        (0.40, 1, 3, (0.25, 0.25)),
        (-0.40, 2, 3, (-0.25, -0.25)),
        (math.pi / 4.0, 1, 3, (0.5, 0.5)),
        (math.pi / 4.0, 3, 3, (0.353553, 0.353553)),
        (0.60, 1, 3, (0.5, 0.0)),
        (-0.60, 2, 3, (0.0, 0.5)),
        (0.0, 0, 3, (0.5, 0.5)),
        (math.pi / 4.0, 2, 3, (0.0, 0.0)),
        (0.0, 3, 3, (0.0, 0.0)),
        (math.pi / 4.0, 3, 1, (0.0, 0.0)),
        (math.pi / 4.0, 3, 2, (0.0, 0.0)),
        (math.pi / 4.0, 3, 0, (0.0, 0.0)),
        (math.pi / 4.0, 2, 1, (0.0, 0.0)),
        (math.pi / 4.0, 1, 2, (0.0, 0.0)),
        (0.40, 1, 1, (0.25, 0.25)),
        (-0.40, 2, 2, (-0.25, -0.25)),
        (0.60, 2, 1, (0.5, 0.0)),
        (-0.60, 1, 2, (0.0, 0.5)),
    ]

    templates = []
    for m1, m2 in pairs:
        A = axis_count(m1, m2, 3)
        if A > n + 4:
            continue
        pair_score = (
            abs(m1 - m_target)
            + abs(m2 - m_target)
            + 0.18 * abs(m1 - m2)
            - 0.001 * axis_count(m1, m2, 3)
        )
        for cidx, (theta, mode, cmask, shift) in enumerate(configs):
            if axis_count(m1, m2, cmask) > n:
                continue
            templates.append(
                (pair_score * 1000.0 + cidx, m1, m2, theta, mode, cmask, shift)
            )
    templates.sort(key=lambda t: t[0])
    return templates, introot


@tracked_phase("staircase_generation")
def generate_staircase_seeds(n, rng, deadline):
    templates, introot = staircase_templates(n)
    seeds = []
    idx = 0
    while idx < len(templates) and time.time() < deadline:
        _, m1, m2, theta, mode, cmask, shift = templates[idx]
        idx += 1
        if axis_count(m1, m2, cmask) > n:
            continue
        cand = auto_staircase(n, m1, m2, theta, mode, cmask, shift, deadline)
        if cand is None:
            continue
        arr = center_layout(wrap_angles(cand))
        if is_overlap_free(arr, tol=1e-6):
            seeds.append((layout_side(arr), arr))
            STATS["valid_seeds"] += 1

    extras = 0
    while time.time() < deadline:
        extras += 1
        m1 = int(rng.integers(0, introot + 2))
        if rng.random() < 0.55:
            m2 = max(0, min(introot + 1, m1 + int(rng.integers(-2, 3))))
        else:
            m2 = int(rng.integers(0, introot + 2))
        cmask = int(rng.integers(0, 4))
        if axis_count(m1, m2, cmask) > n:
            continue
        theta = float(
            rng.choice(
                np.array(
                    [
                        math.pi / 4.0,
                        -math.pi / 4.0,
                        0.4,
                        -0.4,
                        0.6,
                        -0.6,
                        0.0,
                    ]
                )
            )
        )
        if rng.random() < 0.25:
            theta += float(rng.normal(0.0, 0.07))
        mode = int(rng.integers(0, 7))
        shift = (float(rng.random()), float(rng.random()))
        cand = auto_staircase(n, m1, m2, theta, mode, cmask, shift, deadline)
        if cand is None:
            continue
        arr = center_layout(wrap_angles(cand))
        if is_overlap_free(arr, tol=1e-6):
            seeds.append((layout_side(arr), arr))
            STATS["valid_seeds"] += 1
        if extras > 400 and time.time() > deadline - 0.05:
            break

    seeds.sort(key=lambda item: item[0])
    return seeds[:20]


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0 : 3 * n : 3]
    y = z[1 : 3 * n : 3]
    th = z[2 : 3 * n : 3]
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
    g[0 : 3 * n : 3] = gx
    g[1 : 3 * n : 3] = gy
    g[2 : 3 * n : 3] = gth
    return F, g


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    if target < math.sqrt(n) - 1e-9:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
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
        first, second = neighbor_pairs(a, radius=1.95, max_pairs=220000)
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

    stages = (60.0, 650.0, 6000.0)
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
    if layout_side(new) > float(target) + 2.5e-4:
        return None
    return new


def perturb_layout(layout, rng, strength=0.10):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.13 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 1:
        k2 = max(1, min(n, max(1, int(0.07 * n))))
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
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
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

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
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
            STATS["accepted_improvements"] += 1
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
            if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)):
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
    new_end = PROCESS_START + max(2.35, 0.38 * WALL_BUDGET)

    try:
        seeds = generate_staircase_seeds(n, rng, new_end)
    except Exception as error:
        record_exception("staircase_generation_run", error)
        seeds = []

    for side, cand in seeds:
        if side < best_side - 1e-9:
            accept(cand)
        if len(diverse) < 12:
            diverse.append(cand.copy())

    if not seeds:
        try:
            arr = center_layout(grid_layout(n))
            if len(diverse) < 4:
                diverse.append(arr.copy())
        except Exception as error:
            record_exception("grid_diverse", error)

    try:
        if time_left() > 0.6:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 220 else 40,
                fine=18 if n <= 220 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("post_seed_rotation", error)

    low = math.sqrt(n)
    seed_budget = min(3, len(seeds))
    for idx in range(seed_budget):
        if time_left() < 1.05:
            break
        side, cand = seeds[idx]
        gap = max(0.0, side - low)
        target = max(low + 1e-6, side - max(0.010, 0.22 * gap))
        if target >= side - 1e-9:
            target = side * 0.999
        if target < low + 1e-7:
            target = low + 1e-6
        stop_at = time.time() + max(0.22, min(0.55, time_left() * 0.18))
        max_iter = 46 if n <= 80 else 32 if n <= 150 else 22
        cc = penalty_compact(cand, n, rng, target, max_iter=max_iter, stop_at=stop_at)
        if cc is not None and accept(cc):
            if len(diverse) < 14:
                diverse.append(cc.copy())

    fracs = [0.035, 0.070, 0.120, 0.180, 0.255, 0.350, 0.470, 0.610, 0.760, 0.900]
    if n <= 55:
        max_attempts = 30
    elif n <= 105:
        max_attempts = 23
    elif n <= 155:
        max_attempts = 16
    else:
        max_attempts = 11

    attempt = 0
    while time_left() > 0.82 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - min(0.0026, 0.00045 + 0.00045 * frac))
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9994
        if target >= best_side - 1e-10:
            break

        if attempt % 5 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(
                best_layout, rng, 0.035 + 0.085 * float(rng.random())
            )
        else:
            base = best_layout.copy()

        cur = layout_side(base)
        if target >= cur - 1e-10:
            target = cur * (0.9992 if cur > 1e-9 else 1.0)
        if target >= cur - 1e-10:
            continue

        stop_at = time.time() + max(0.22, min(0.58, time_left() * 0.22))
        max_iter = (
            50
            if n <= 70
            else 38
            if n <= 120
            else 28
            if n <= 170
            else 20
        )
        cand = penalty_compact(
            base, n, rng, target, max_iter=max_iter, stop_at=stop_at
        )
        if cand is not None:
            if accept(cand):
                if len(diverse) < 14:
                    diverse.append(cand.copy())

        if attempt % 4 == 0 and time_left() > 1.15:
            try:
                rot = best_global_rotation(
                    best_layout,
                    coarse=36 if n <= 160 else 24,
                    fine=8 if n <= 160 else 5,
                )
                if layout_side(rot) < best_side - 1e-12:
                    accept(rot)
            except Exception as error:
                record_exception("loop_rotation", error)

    try:
        if time_left() > 0.25:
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
