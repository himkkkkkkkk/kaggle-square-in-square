import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

PROCESS_START = time.time()
WALL_BUDGET = 7.6
HARD_BUDGET = 9.0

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
    if len(STATS["exceptions"]) < 50:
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
        except Exception as error:
            record_exception("rotation_scalar", error)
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
        0.5
        + 0.5
        * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy))
    )
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5
        + 0.5
        * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy))
    )
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5
        + 0.5
        * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy))
    )
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5
        + 0.5
        * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy))
    )
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def shape_rows(shape):
    a, d, t = int(shape[0]), int(shape[1]), int(shape[2])
    if a <= 0:
        return []
    if t == 0:
        return list(range(a, 0, -1))
    if t == 1:
        dd = d if d > 0 else a
        dd = max(1, min(dd, a))
        return [a] + [1] * (dd - 1)
    if t == 2:
        dd = d if d > 0 else a
        dd = max(1, min(dd, a))
        return [max(1, a - j) for j in range(dd)]
    if t == 3:
        dd = d if d > 0 else 1
        dd = max(1, min(dd, a))
        return [a] * dd
    return []


def shape_count(shape):
    return sum(shape_rows(shape))


def random_shape(rng, max_a):
    if max_a <= 0:
        return (0, 0, -1)
    if rng.random() < 0.12:
        return (0, 0, -1)
    t = int(rng.choice([0, 1, 2, 3], p=[0.38, 0.24, 0.28, 0.10]))
    a = int(rng.integers(1, max_a + 1))
    if t == 0:
        return (a, 0, 0)
    if t == 1:
        d = int(rng.integers(1, a + 1))
        return (a, d, 1)
    if t == 2:
        d = int(rng.integers(1, a + 1))
        return (a, d, 2)
    high = max(1, min(a, max(1, max_a // 2)))
    d = int(rng.integers(1, high + 1))
    return (a, d, 3)


def axis_overlap_free(axis):
    if len(axis) <= 1:
        return True
    x = axis[:, 0]
    y = axis[:, 1]
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    bad = (dx < 1.0 - 1e-9) & (dy < 1.0 - 1e-9)
    np.fill_diagonal(bad, False)
    return not bool(np.any(bad))


def make_corner_axis(H, shapes):
    if H < 0.5 - 1e-12:
        if any(shape_count(s) > 0 for s in shapes):
            return None
        return np.zeros((0, 3), dtype=float)
    x0 = -H + 0.5
    x1 = H - 0.5
    y0 = -H + 0.5
    y1 = H - 0.5
    xs = []
    ys = []
    for corner, shape in enumerate(shapes):
        rows = shape_rows(shape)
        for j, L in enumerate(rows):
            if L <= 0:
                continue
            if corner == 0:
                x = x0 + np.arange(L, dtype=float)
                y = np.full(L, y1 - j, dtype=float)
            elif corner == 1:
                x = x1 - np.arange(L, dtype=float)
                y = np.full(L, y1 - j, dtype=float)
            elif corner == 2:
                x = x0 + np.arange(L, dtype=float)
                y = np.full(L, y0 + j, dtype=float)
            else:
                x = x1 - np.arange(L, dtype=float)
                y = np.full(L, y0 + j, dtype=float)
            if np.any(np.abs(x) + 0.5 > H + 1e-9) or np.any(
                np.abs(y) + 0.5 > H + 1e-9
            ):
                return None
            xs.append(x)
            ys.append(y)
    if not xs:
        return np.zeros((0, 3), dtype=float)
    count = sum(len(z) for z in xs)
    a = np.column_stack(
        [np.concatenate(xs), np.concatenate(ys), np.zeros(count, dtype=float)]
    )
    if not axis_overlap_free(a):
        return None
    return a


def make_lattice(H, theta, off):
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    bound = H - h
    if bound < -1e-10:
        return None
    M = int(2.0 * H + 3.0)
    ii, jj = np.meshgrid(
        np.arange(-M, M + 1), np.arange(-M, M + 1), indexing="ij"
    )
    ii = ii.ravel().astype(float)
    jj = jj.ravel().astype(float)
    c = math.cos(theta)
    s = math.sin(theta)
    ox, oy = float(off[0]), float(off[1])
    x = ox + ii * c - jj * s
    y = oy + ii * s + jj * c
    keep = (np.abs(x) <= bound + 1e-9) & (np.abs(y) <= bound + 1e-9)
    return x[keep], y[keep]


@tracked_phase("corner_band_build")
def build_corner_band(n, H, shapes, theta, off):
    axis = make_corner_axis(H, shapes)
    if axis is None:
        return None
    A = len(axis)
    if A > n:
        return None
    need = n - A
    if need == 0:
        arr = axis
    else:
        lat = make_lattice(H, theta, off)
        if lat is None:
            return None
        x, y = lat
        if len(x) == 0:
            return None
        if A > 0:
            sep = _batch_sep(x, y, np.full(len(x), theta), axis)
            if sep.size:
                keep = np.min(sep, axis=1) >= -1e-7
                x = x[keep]
                y = y[keep]
        if len(x) < need:
            return None
        score = x * x + y * y
        order = np.argsort(score)[:need]
        rot = np.column_stack(
            [x[order], y[order], np.full(need, theta, dtype=float)]
        )
        arr = np.vstack([axis, rot]) if A else rot
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("corner_band_search")
def optimize_H(n, shapes, theta, off, deadline):
    if time.time() > deadline:
        return None
    low = max(0.5, 0.5 * math.sqrt(n))
    high = max(low + 0.8, 0.5 * (math.sqrt(n) + 3.4))
    arr = build_corner_band(n, high, shapes, theta, off)
    tries = 0
    while arr is None and tries < 5 and time.time() < deadline:
        high = high * 1.25 + 0.3
        arr = build_corner_band(n, high, shapes, theta, off)
        tries += 1
    if arr is None:
        return None
    lo = low
    best = arr
    for _ in range(9):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + high)
        cand = build_corner_band(n, mid, shapes, theta, off)
        if cand is not None:
            high = mid
            best = cand
        else:
            lo = mid
        if high - lo < 1e-4:
            break
    return best


def gen_candidates(n, rng):
    K = int(math.sqrt(max(1, 2 * n))) + 2
    thetas = [-0.78, -0.62, -0.45, -0.25, 0.0, 0.25, 0.45, 0.62, 0.78]
    offsets = [
        (0.0, 0.0),
        (0.5, 0.5),
        (0.0, 0.5),
        (0.5, 0.0),
        (0.25, 0.75),
        (0.75, 0.25),
    ]
    none_shape = (0, 0, -1)

    for th in thetas:
        for off in offsets[:3]:
            yield (none_shape, none_shape, none_shape, none_shape), th, off

    variant_list = [
        (none_shape, none_shape),
        ((1, 1, 1), (1, 1, 1)),
        ((2, 1, 2), (2, 1, 2)),
        ((1, 0, 0), (1, 0, 0)),
        ((2, 0, 0), (2, 0, 0)),
        ((3, 2, 1), (3, 2, 1)),
    ]
    f_targets = [0.60, 0.50, 0.75, 0.65, 0.85, 0.45, 0.35]
    idx = 0
    for f in f_targets:
        for a in range(0, K + 1):
            Ta = a * (a + 1) // 2
            rem = f * n - Ta
            if rem <= 0:
                b_vals = [0]
            else:
                b0 = int((math.sqrt(1.0 + 8.0 * rem) - 1.0) / 2.0)
                b_vals = [b0 - 1, b0, b0 + 1, b0 + 2]
            for b in b_vals:
                if b < 0 or b > K:
                    continue
                for var in variant_list:
                    shapes = ((a, 0, 0), var[0], var[1], (b, 0, 0))
                    A = sum(shape_count(s) for s in shapes)
                    if A >= n:
                        continue
                    th = thetas[idx % len(thetas)]
                    off = offsets[idx % len(offsets)]
                    idx += 1
                    yield shapes, th, off
                    if idx % 2 == 0:
                        yield (
                            ((b, 0, 0), var[0], var[1], (a, 0, 0)),
                            -float(th),
                            off,
                        )
                    if idx % 5 == 0 and 0.35 * n < A < 0.92 * n:
                        yield shapes, thetas[(idx + 3) % len(thetas)], offsets[
                            (idx + 2) % len(offsets)
                        ]

    for a in range(0, K + 1):
        shapes = ((a, 0, 0),) * 4
        if sum(shape_count(s) for s in shapes) < n:
            yield shapes, thetas[a % len(thetas)], offsets[a % len(offsets)]

    while True:
        shapes = []
        A = 0
        for _ in range(4):
            s = random_shape(rng, K)
            shapes.append(s)
            A += shape_count(s)
        if A >= n or A < int(0.04 * n):
            continue
        th = float(rng.uniform(-0.78, 0.78))
        off = (float(rng.random()), float(rng.random()))
        yield tuple(shapes), th, off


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
def penalty_compact(seed, n, rng, target, max_iter=20, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return None
    if target < 1.41421356237:
        return None
    hmax = 0.5 * float(
        np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    )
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

    stages = (40.0, 400.0, 4000.0)
    for rho in stages:
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(8, iters // 2)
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
            "final_best_side": layout_side(out_val) if out_val else None,
            "elapsed": time.time() - PROCESS_START,
            "valid_seeds": int(STATS.get("valid_seeds", 0)),
            "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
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

    diverse = []
    valid_seeds = 0
    accepted_improvements = 0

    accept_stat = phase_stats("accept")

    def accept(cand):
        nonlocal best_layout, best_side, accepted_improvements
        accept_stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("accept_prepare", error)
            return False
        if (
            arr.ndim != 2
            or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))
        ):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            accept_stat["accepted"] += 1
            accepted_improvements += 1
            STATS["accepted_improvements"] = accepted_improvements
            return True
        return False

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_timer", error)
        try:
            old = cache.get(key)
            val = None
            if best_layout is not None:
                try:
                    arr = center_layout(
                        wrap_angles(np.asarray(best_layout, dtype=float))
                    )
                    if (
                        arr.ndim == 2
                        and arr.shape == (n, 3)
                        and np.all(np.isfinite(arr))
                    ):
                        val = arr.tolist()
                except Exception as error:
                    record_exception("watchdog_prepare", error)
            if val is None and isinstance(old, list):
                val = old
            if val is None:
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

    primitive_end = PROCESS_START + max(2.9, 0.46 * WALL_BUDGET)
    primitive_end = max(
        primitive_end, PROCESS_START + 0.35 * WALL_BUDGET + 0.15
    )

    primitive_tries = 0
    for shapes, theta, off in gen_candidates(n, rng):
        if time.time() > primitive_end or time_left() < 2.2:
            break
        primitive_tries += 1
        per_deadline = min(primitive_end, time.time() + 0.22)
        cand = optimize_H(n, shapes, theta, off, per_deadline)
        if cand is None:
            continue
        valid_seeds += 1
        STATS["valid_seeds"] = valid_seeds
        cside = layout_side(cand)
        if cside < best_side - 1e-9 and n <= 160 and time_left() > 2.0:
            try:
                rot = best_global_rotation(cand, coarse=20, fine=5)
                if layout_side(rot) < cside - 1e-12:
                    cand = rot
                    cside = layout_side(cand)
            except Exception as error:
                record_exception("primitive_rotation", error)
        if cside < best_side - 1e-10:
            accept(cand)
        if len(diverse) < 6:
            diverse.append(cand.copy())
        else:
            worst_idx = max(
                range(len(diverse)), key=lambda i: layout_side(diverse[i])
            )
            if cside < layout_side(diverse[worst_idx]) - 1e-12:
                diverse[worst_idx] = cand.copy()

    if time_left() > 1.2:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 180 else 48,
                fine=16 if n <= 180 else 12,
            )
            accept(rot)
        except Exception as error:
            record_exception("primitive_final_rotation", error)

    local_end = PROCESS_START + WALL_BUDGET - 0.25
    attempt = 0
    fracs = [0.06, 0.12, 0.20, 0.30, 0.42, 0.55]
    while time.time() < local_end and time_left() > 0.45:
        attempt += 1
        cur_side = best_side
        low = math.sqrt(n)
        gap = max(1e-9, cur_side - low)
        frac = fracs[(attempt - 1) % len(fracs)]
        target = cur_side - max(0.0015, gap * frac)
        if target <= low + 1e-5:
            target = low + 1e-5
        if target >= cur_side - 1e-8:
            target = cur_side * 0.999
        base = best_layout
        if attempt % 4 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))]
        per_stop = min(local_end, time.time() + 0.5)
        cand = penalty_compact(
            base,
            n,
            rng,
            target,
            max_iter=(22 if n <= 120 else 14),
            stop_at=per_stop,
        )
        if cand is not None:
            cside = layout_side(cand)
            if cside < best_side - 1e-10:
                if n <= 180 and time_left() > 0.5:
                    try:
                        rot = best_global_rotation(cand, coarse=20, fine=5)
                        if layout_side(rot) < cside - 1e-12:
                            cand = rot
                    except Exception as error:
                        record_exception("local_rotation", error)
                accept(cand)
        if attempt % 2 == 0 and time_left() > 0.5:
            try:
                rot = best_global_rotation(best_layout, coarse=36, fine=9)
                accept(rot)
            except Exception as error:
                record_exception("best_rotation_local", error)

    if time_left() > 0.25:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=24 if n <= 220 else 14,
            )
            accept(rot)
        except Exception as error:
            record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("cancel_alarm", error)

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
