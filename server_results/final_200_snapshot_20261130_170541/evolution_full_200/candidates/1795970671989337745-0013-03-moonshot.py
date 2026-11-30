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
WALL_BUDGET = 8.25
HARD_BUDGET = 9.25

STATS = {
    "phases": {},
    "exceptions": [],
    "elapsed": 0.0,
    "final_best_side": None,
}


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
    return float(
        max(
            np.max(xr + h) - np.min(xr - h),
            np.max(yr + h) - np.min(yr - h),
        )
    )


@tracked_phase("best_global_rotation")
def best_global_rotation(layout, coarse=48, fine=10):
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
    for idx in minima[: min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-11, "maxiter": 32},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-12:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(
        best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True
    ):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-12:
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


# ---------------------------------------------------------------------------
# New primitive: lattice shell + independently trimmed rotated row.
# ---------------------------------------------------------------------------


def trim_overlay(axis, strip, n, mode):
    need = n - len(strip)
    if need < 0 or need > len(axis):
        return None
    if need == 0:
        sel = np.zeros((0, 3), dtype=float)
    elif need == len(axis):
        sel = axis
    else:
        if mode == 0:
            cx, cy = 0.0, 0.0
            score = np.maximum(np.abs(axis[:, 0] - cx), np.abs(axis[:, 1] - cy))
        elif mode == 1:
            if len(strip):
                cx = 0.5 * (float(np.min(strip[:, 0])) + float(np.max(strip[:, 0])))
                cy = 0.5 * (float(np.min(strip[:, 1])) + float(np.max(strip[:, 1])))
            else:
                cx, cy = 0.0, 0.0
            score = np.maximum(np.abs(axis[:, 0] - cx), np.abs(axis[:, 1] - cy))
        else:
            score = axis[:, 0] * axis[:, 0] + axis[:, 1] * axis[:, 1]
        idx = np.argsort(score)[:need]
        sel = axis[idx]
    if len(strip):
        arr = np.vstack([sel, strip]) if len(sel) else strip.copy()
    else:
        arr = sel.copy()
    return center_layout(wrap_angles(arr))


def build_overlay(n, axis_base, K, theta, m, c, d):
    if m < 0 or m > n:
        return None
    if K * K + m < n:
        return None
    if m == 0:
        strip = np.zeros((0, 3), dtype=float)
        axis_kept = axis_base
    else:
        u = np.array([math.cos(theta), math.sin(theta)], dtype=float)
        v = np.array([-math.sin(theta), math.cos(theta)], dtype=float)
        base = float(c) * v + float(d) * u
        offsets = np.arange(m, dtype=float) - 0.5 * (m - 1)
        centers = base[None, :] + offsets[:, None] * u[None, :]
        strip = np.column_stack([centers, np.full(m, theta, dtype=float)])
        sep = _batch_sep(
            axis_base[:, 0],
            axis_base[:, 1],
            np.zeros(len(axis_base), dtype=float),
            strip,
        )
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-8
            axis_kept = axis_base[keep]
        else:
            axis_kept = axis_base
    if len(axis_kept) + len(strip) < n:
        return None
    return axis_kept, strip


def overlay_search(n, best_side, rng, deadline):
    stat = phase_stats("overlay_build")
    results = []
    k0 = math.isqrt(n)
    k_ceil = math.isqrt(n - 1) + 1 if n > 1 else 1
    ks = sorted(set([max(1, k0 - 1), k0, k0 + 1, k_ceil]))
    thetas = [
        math.pi / 4.0,
        -math.pi / 4.0,
        math.atan(0.5),
        -math.atan(0.5),
        0.0,
    ]
    base_m_common = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]

    for K in ks:
        if time.time() > deadline:
            break
        if K <= 0:
            continue
        if K > max(6, 2 * k_ceil + 2):
            continue
        ii = np.arange(K, dtype=float) - 0.5 * (K - 1)
        X, Y = np.meshgrid(ii, ii, indexing="ij")
        axis_base = np.column_stack(
            [X.ravel(), Y.ravel(), np.zeros(K * K, dtype=float)]
        )

        mvals = set(base_m_common)
        d0 = n - K * K
        if d0 > 0:
            for extra in (0, 1, 2, 3, 5, 8, 12):
                mvals.add(d0 + extra)
        maxm = min(n, max(2 * K + 6, k0 + 8))
        mvals = sorted(m for m in mvals if 0 <= m <= maxm)

        c_line = np.linspace(-0.5 * K, 0.5 * K, 11)
        cvals = list(c_line) + [
            0.0,
            0.35355,
            -0.35355,
            0.5,
            -0.5,
            1.0,
            -1.0,
        ]
        cvals = sorted(
            set(
                round(float(v), 5)
                for v in cvals
                if -0.5 * K - 1.0 <= v <= 0.5 * K + 1.0
            )
        )
        dvals = list(
            [-1.5, -1.0, -0.5, -0.35355, 0.0, 0.35355, 0.5, 1.0, 1.5]
        )
        dvals += [0.25 * K, -0.25 * K]
        dvals = sorted(set(round(float(v), 5) for v in dvals))

        for theta in thetas:
            ct, st = math.cos(theta), math.sin(theta)
            for m in mvals:
                if time.time() > deadline:
                    break
                if K * K + m < n:
                    continue
                if m > 0:
                    row_side = max(
                        m * abs(ct) + abs(st),
                        m * abs(st) + abs(ct),
                    )
                    if row_side > best_side + 3.5:
                        continue
                for c in cvals:
                    if time.time() > deadline:
                        break
                    for d in dvals:
                        if time.time() > deadline:
                            break
                        stat["calls"] += 1
                        built = build_overlay(n, axis_base, K, theta, m, c, d)
                        if built is None:
                            continue
                        axis_kept, strip = built
                        arr = trim_overlay(axis_kept, strip, n, 0)
                        if arr is None:
                            continue
                        stat["valid"] += 1
                        s = layout_side(arr)
                        if s < best_side + 1.35:
                            results.append(
                                (s, axis_kept, strip, K, m, theta, c, d)
                            )
                            if len(results) > 360:
                                results.sort(key=lambda z: z[0])
                                results = results[:120]
        if time.time() > deadline:
            break

    results.sort(key=lambda z: z[0])
    return results[:120]


def random_overlay_probe(n, best_side, rng):
    k0 = math.isqrt(n)
    K = int(rng.integers(max(1, k0 - 1), k0 + 3))
    if K <= 0:
        return None
    ii = np.arange(K, dtype=float) - 0.5 * (K - 1)
    X, Y = np.meshgrid(ii, ii, indexing="ij")
    axis_base = np.column_stack([X.ravel(), Y.ravel(), np.zeros(K * K, dtype=float)])
    theta_choices = [
        math.pi / 4.0,
        -math.pi / 4.0,
        math.atan(0.5),
        -math.atan(0.5),
        float(rng.uniform(-0.9, 0.9)),
    ]
    theta = float(theta_choices[int(rng.integers(len(theta_choices)))])
    m = int(rng.integers(1, min(n, 2 * K + 10) + 1))
    c = float(rng.uniform(-0.55 * K, 0.55 * K))
    d = float(rng.uniform(-0.55 * K, 0.55 * K))
    built = build_overlay(n, axis_base, K, theta, m, c, d)
    if built is None:
        return None
    axis_kept, strip = built
    arr = trim_overlay(axis_kept, strip, n, int(rng.integers(0, 3)))
    if arr is None:
        return None
    if layout_side(arr) > best_side + 2.0:
        return None
    return arr


# ---------------------------------------------------------------------------
# Legacy local compaction, used only after the new-primitive budget.
# ---------------------------------------------------------------------------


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
def penalty_compact(seed, n, rng, target, max_iter=30, stop_at=None):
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


# ---------------------------------------------------------------------------
# Persistence and controller.
# ---------------------------------------------------------------------------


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

    cold = os.environ.get("SEARCH_COLD_START") == "1"
    best_layout = None
    best_side = float("inf")

    if (not cold) and key in cache:
        res = certify_candidate(n, cache[key])
        if res is not None:
            best_layout, best_side = res[0], res[1]

    grid = center_layout(grid_layout(n))
    if best_layout is None:
        res = certify_candidate(n, grid)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        else:
            best_layout, best_side = grid, layout_side(grid)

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

    # A cheap symmetry-reduction of the incumbent happens before the new phase.
    try:
        if time_left() > 6.2:
            rot = best_global_rotation(
                best_layout, coarse=48 if n <= 220 else 32, fine=10
            )
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    phase_stats("accept")["accepted"] += 1
    except Exception as error:
        record_exception("initial_rotation", error)

    def accept_candidate(cand, phase_name="accept"):
        nonlocal best_layout, best_side
        stat = phase_stats(phase_name)
        stat["calls"] += 1
        if cand is None:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        stat["valid"] += 1
        arr, side, _ = res
        if side < best_side - 1e-12:
            best_layout, best_side = arr, side
            stat["accepted"] += 1
            return True
        return False

    diverse = []

    # New-primitive phase.  At least 35 percent of the wall budget is spent here.
    new_end = PROCESS_START + max(3.15, 0.42 * WALL_BUDGET)
    overlay_results = overlay_search(n, best_side, rng, new_end)
    for item in overlay_results:
        if time.time() > new_end or time_left() < 3.0:
            break
        s0, axis_kept, strip, K, m, theta, c, d = item
        for mode in (0, 1, 2):
            if time.time() > new_end or time_left() < 2.8:
                break
            arr = trim_overlay(axis_kept, strip, n, mode)
            if arr is None:
                continue
            if layout_side(arr) > best_side + 0.95:
                continue
            try:
                rot = best_global_rotation(
                    arr,
                    coarse=54 if n <= 180 else 40,
                    fine=12 if n <= 180 else 8,
                )
            except Exception as error:
                record_exception("overlay_rotation", error)
                rot = arr
            if layout_side(rot) < best_side + 0.5:
                if accept_candidate(rot, "overlay_accept"):
                    if len(diverse) < 16:
                        diverse.append(best_layout.copy())
                if layout_side(arr) < best_side + 0.5 and accept_candidate(
                    arr, "overlay_accept"
                ):
                    if len(diverse) < 16:
                        diverse.append(best_layout.copy())

    # Keep filling the reserved new-primitive budget with random probes.
    while time.time() < new_end and time_left() > 2.6:
        arr = random_overlay_probe(n, best_side, rng)
        if arr is None:
            continue
        if layout_side(arr) > best_side + 1.2:
            continue
        try:
            rot = best_global_rotation(
                arr, coarse=36 if n <= 160 else 28, fine=8
            )
        except Exception as error:
            record_exception("random_overlay_rotation", error)
            rot = arr
        if accept_candidate(rot, "overlay_random_accept"):
            if len(diverse) < 16:
                diverse.append(best_layout.copy())

    # Legacy local compaction after the new-primitive reserve.
    fracs = [0.04, 0.08, 0.13, 0.19, 0.27, 0.36, 0.46, 0.58, 0.70, 0.82]
    attempt = 0
    max_attempts = 34 if n <= 100 else 24 if n <= 160 else 16
    while time_left() > 0.88 and attempt < max_attempts:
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

        stop_at = time.time() + max(
            0.26, min(0.55, max(0.1, time_left()) * 0.32)
        )
        cand = penalty_compact(
            base,
            n,
            rng,
            target,
            max_iter=(44 if n <= 80 else 30 if n <= 160 else 20),
            stop_at=stop_at,
        )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=5e-7):
            continue
        if time_left() > 0.55 and n <= 190:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=24 if n <= 120 else 18, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("local_rotation", error)
        accept_candidate(cand, "local_accept")
        if time_left() < 0.66:
            break

    # Final global rotation.
    try:
        if time_left() > 0.38:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=24 if n <= 220 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept_candidate(rot, "final_rotation_accept")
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
            n = int(sys.argv[1])
            key = str(n)
            cache = load_incumbents()
            # The best layout is local to run_algorithm; fall back to incumbent/grid.
            old = cache.get(key)
            arr = None
            if isinstance(old, list):
                res = certify_candidate(n, old)
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(n))
            val = center_layout(arr).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS["elapsed"] = time.time() - PROCESS_START
            STATS["final_best_side"] = layout_side(val)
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
        STATS["elapsed"] = time.time() - PROCESS_START
        try:
            if "n" in STATS and STATS.get("best_side") is not None:
                STATS["final_best_side"] = STATS.get("best_side")
        except Exception:
            pass
        _dump_json(STATS_PATH, STATS)


if __name__ == "__main__":
    main()
