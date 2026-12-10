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

PROCESS_START = time.time()
WALL_BUDGET = 7.25
HARD_BUDGET = 8.15


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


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


def best_global_rotation(layout, coarse=40, fine=10):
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
                options={"xatol": 1e-12, "maxiter": 30},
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
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)],
        dtype=float,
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
    sep = np.abs(dot_d) - H
    return sep, axes, dot_d, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    first, second = np.triu_indices(n, 1)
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


def repair_layout(a, target, rng, max_iter=30):
    a = center_layout(wrap_angles(np.asarray(a, dtype=float)))
    n = len(a)
    if n <= 1:
        return a
    first, second = np.triu_indices(n, 1)
    for it in range(max_iter):
        if time_left() < 0.12:
            return None
        ovmax = max_overlap_layout(a)
        if ovmax <= 2e-8:
            ac = clamp_to_square(a, target)
            if ac is not None:
                a = center_layout(wrap_angles(ac))
            if layout_side(a) <= target + 1e-6:
                return a
            break
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-9
        if not np.any(ov):
            ac = clamp_to_square(a, target)
            if ac is not None:
                a = center_layout(wrap_angles(ac))
            break
        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.0)
        f1 = first[ids]
        f2 = second[ids]
        disp = np.zeros((n, 2), dtype=float)
        for d in range(2):
            disp[:, d] = (
                np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=n)
                - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=n)
            )
        deg = np.bincount(f1, minlength=n) + np.bincount(f2, minlength=n)
        disp /= np.maximum(deg, 1)[:, None]
        a[:, :2] += 0.8 * disp
        ac = clamp_to_square(a, target)
        if ac is not None:
            a = ac
        a = center_layout(wrap_angles(a))
        if it % 6 == 5:
            a[:, 0] += rng.normal(0.0, 2e-6, size=n)
            a[:, 1] += rng.normal(0.0, 2e-6, size=n)
    if max_overlap_layout(a) <= 1e-7 and layout_side(a) <= target + 1e-5:
        return center_layout(wrap_angles(a))
    return None


def refine_layout(seed, target, n, rng):
    if time_left() < 1.0:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None

    side = layout_side(a)
    if side > target and side > 1e-15:
        a[:, :2] *= target / side
        a = center_layout(a)

    z = np.empty(3 * n)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    first, second = np.triu_indices(n, 1)

    lb = np.full(3 * n, -np.inf)
    ub = np.full(3 * n, np.inf)
    half = 0.5 * float(target)
    lb[0::3] = -half
    ub[0::3] = half
    lb[1::3] = -half
    ub[1::3] = half
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds = list(zip(lb, ub))

    if n <= 70:
        maxit = 24
    elif n <= 120:
        maxit = 18
    elif n <= 160:
        maxit = 14
    else:
        maxit = 10

    stages = [
        (60.0, maxit),
        (600.0, maxit),
        (6000.0, max(6, maxit // 2)),
    ]

    for rho, it in stages:
        if time_left() < 0.65:
            return None
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 10.0 * float(rho), float(rho), float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={
                    "maxiter": int(it),
                    "maxfun": 2 * int(it),
                    "ftol": 1e-11,
                    "gtol": 1e-8,
                },
            )
            z = res.x
        except Exception:
            return None

    a = np.empty((n, 3))
    a[:, 0] = z[0::3]
    a[:, 1] = z[1::3]
    a[:, 2] = z[2::3]
    a = center_layout(wrap_angles(a))

    if max_overlap_layout(a) > 1e-7 and time_left() > 0.5:
        rep = repair_layout(a, target, rng, max_iter=20)
        if rep is None:
            return None
        a = rep

    if max_overlap_layout(a) > 2e-7:
        return None
    if layout_side(a) > target + 2e-5:
        return None
    return center_layout(wrap_angles(a))


def conflict_scalar(x, y, th, X, Y, TH, tol=1e-9):
    c = math.cos(th)
    s = math.sin(th)
    cj = np.cos(TH)
    sj = np.sin(TH)
    dx = x - X
    dy = y - Y

    uix, uiy = c, s
    vix, viy = -s, c
    ujx, ujy = cj, sj
    vjx, vjy = -sj, cj

    p1 = dx * uix + dy * uiy
    h1 = 0.5 * (1.0 + np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy))
    t1 = np.abs(p1) - h1

    p2 = dx * vix + dy * viy
    h2 = 0.5 * (1.0 + np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy))
    t2 = np.abs(p2) - h2

    p3 = dx * ujx + dy * ujy
    h3 = 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy) + 1.0)
    t3 = np.abs(p3) - h3

    p4 = dx * vjx + dy * vjy
    h4 = 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy) + 1.0)
    t4 = np.abs(p4) - h4

    sep = np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))
    return sep < -tol


def build_axis_candidates(H):
    lo = -H + 0.5
    hi = H - 0.5
    if hi < lo - 1e-9:
        return np.zeros((0, 3), dtype=float)
    m = int(math.floor(hi - lo + 1e-9)) + 1
    if m <= 0:
        return np.zeros((0, 3), dtype=float)

    xs_l = lo + np.arange(m, dtype=float)
    xs_r = hi - np.arange(m, dtype=float)
    ys_t = hi - np.arange(m, dtype=float)
    ys_b = lo + np.arange(m, dtype=float)

    chunks = []
    for xs, ys in ((xs_l, ys_t), (xs_r, ys_t), (xs_l, ys_b), (xs_r, ys_b)):
        X, Y = np.meshgrid(xs, ys)
        arr = np.column_stack(
            [X.ravel(), Y.ravel(), np.zeros(X.size, dtype=float)]
        )
        chunks.append(arr)

    arr = np.vstack(chunks)
    arr = arr[
        (arr[:, 0] >= lo - 1e-9)
        & (arr[:, 0] <= hi + 1e-9)
        & (arr[:, 1] >= lo - 1e-9)
        & (arr[:, 1] <= hi + 1e-9)
    ]
    arr = np.round(arr, 8)
    arr = np.unique(arr, axis=0)
    return arr


def make_rot_configs(H, n):
    a = 1.0 / math.sqrt(2.0)
    Kmax = int(math.floor(H / a + 1e-9))
    if Kmax < 1:
        return [(0, 0.0, 0.0, np.zeros((0, 3), dtype=float))]

    kc = int(round(0.5 * math.sqrt(max(1, n))))
    ks = {0}
    for k in range(max(1, kc - 2), min(Kmax, kc + 3) + 1):
        ks.add(k)
    for k in range(1, min(Kmax, int(math.sqrt(max(1, n))) + 1) + 1):
        if k <= 3 or abs(k - kc) <= 3:
            ks.add(k)

    klist = sorted(ks)
    if len(klist) > 7:
        keep = sorted(
            [k for k in klist if k > 0],
            key=lambda k: (abs(k - kc), k),
        )[:6]
        klist = [0] + sorted(keep)

    configs = []
    for k in klist:
        if k == 0:
            configs.append((0, 0.0, 0.0, np.zeros((0, 3), dtype=float)))
            continue

        L = H - k * a
        if L < -1e-9:
            continue
        if L < 0.0:
            L = 0.0

        vals = set()
        for v in (-0.5, 0.0, 0.5, -0.25, 0.25):
            if v < -L - 1e-9:
                v = -L
            if v > L + 1e-9:
                v = L
            vals.add(round(float(v), 6))
        if L > 1e-9:
            vals.add(round(-L, 6))
            vals.add(round(L, 6))
            vals.add(round(-0.5 * L, 6))
            vals.add(round(0.5 * L, 6))
        vals = sorted(vals)
        if len(vals) > 5:
            vals2 = []
            for b in (-L, -0.5, 0.0, 0.5, L):
                v = max(-L, min(L, b))
                if not any(abs(v - u) < 1e-6 for u in vals2):
                    vals2.append(round(float(v), 6))
            vals = vals2

        for cx in vals:
            for cy in vals:
                ii, jj = np.meshgrid(
                    np.arange(k, dtype=float),
                    np.arange(k, dtype=float),
                    indexing="ij",
                )
                xs = cx + (ii - jj) * a
                ys = cy + (ii + jj - (k - 1)) * a
                if (
                    np.max(np.abs(xs)) + a > H + 1e-9
                    or np.max(np.abs(ys)) + a > H + 1e-9
                ):
                    continue
                rot = np.column_stack(
                    [
                        xs.ravel(),
                        ys.ravel(),
                        np.full(k * k, math.pi / 4.0, dtype=float),
                    ]
                )
                configs.append((k, cx, cy, rot))

    configs.sort(
        key=lambda cfg: (
            abs(cfg[0] - kc),
            abs(cfg[1] + 0.5) + abs(cfg[2] + 0.5) if cfg[0] > 0 else 0.0,
        )
    )
    return configs


def make_axis_order(axis, mode, rng):
    C = len(axis)
    if C == 0:
        return np.zeros(0, dtype=int)
    if mode == 0:
        score = np.abs(axis[:, 0]) + np.abs(axis[:, 1])
        order = np.argsort(-score + 1e-6 * rng.random(C))
    elif mode == 1:
        score = np.maximum(np.abs(axis[:, 0]), np.abs(axis[:, 1]))
        order = np.argsort(-score + 1e-6 * rng.random(C))
    elif mode == 2:
        score = np.abs(axis[:, 0]) * np.abs(axis[:, 1])
        score += 0.1 * (np.abs(axis[:, 0]) + np.abs(axis[:, 1]))
        order = np.argsort(-score + 1e-6 * rng.random(C))
    else:
        order = rng.permutation(C)
    return order


def fill_axis(rot, axis, need, order):
    C = len(axis)
    if need <= 0:
        return np.zeros(0, dtype=int)
    if C == 0:
        return np.zeros(0, dtype=int)

    blocked = np.zeros(C, dtype=bool)
    if len(rot) > 0:
        for r in rot:
            if np.all(blocked):
                break
            blocked |= conflict_scalar(
                r[0], r[1], r[2], axis[:, 0], axis[:, 1], axis[:, 2], tol=1e-9
            )

    chosen = []
    for idx in order:
        if blocked[idx]:
            continue
        chosen.append(int(idx))
        if len(chosen) >= need:
            break
        x, y, th = axis[idx]
        blocked |= conflict_scalar(
            x, y, th, axis[:, 0], axis[:, 1], axis[:, 2], tol=1e-9
        )
        blocked[idx] = True
    return np.array(chosen, dtype=int)


def try_mixed(n, S, rng, effort=1):
    if S <= 0.0 or n <= 0:
        return None
    H = 0.5 * float(S)
    axis = build_axis_candidates(H)
    configs = make_rot_configs(H, n)
    if not configs:
        configs = [(0, 0.0, 0.0, np.zeros((0, 3), dtype=float))]

    modes = [0] if effort <= 1 else [0, 1, 2]
    orders = {}
    best_lay = None
    best_sd = float("inf")

    for cfg in configs:
        if time_left() < 0.35:
            break
        k, cx, cy, rot = cfg

        if k * k > n:
            lay = rot[:n].copy()
            if len(lay) == n:
                lay = center_layout(wrap_angles(lay))
                if is_overlap_free(lay, tol=1e-7):
                    sd = layout_side(lay)
                    if sd < best_sd - 1e-10:
                        best_lay, best_sd = lay, sd
                    if effort <= 1:
                        return best_lay
            continue

        need = n - k * k
        for mode in modes:
            if time_left() < 0.35:
                break
            if mode not in orders:
                orders[mode] = make_axis_order(axis, mode, rng)
            order = orders[mode]
            chosen = fill_axis(rot, axis, need, order)
            if len(chosen) >= need:
                if need > 0:
                    lay = np.vstack([rot, axis[chosen[:need]]])
                else:
                    lay = rot.copy()
                lay = center_layout(wrap_angles(lay))
                if is_overlap_free(lay, tol=1e-8):
                    sd = layout_side(lay)
                    if sd < best_sd - 1e-10:
                        best_lay, best_sd = lay, sd
                    if effort <= 1:
                        return best_lay
        if effort <= 1 and best_lay is not None:
            return best_lay

    return best_lay


def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception:
        pass
    return {}


def _dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception:
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception:
        try:
            path.write_text(text)
        except Exception:
            pass


def ensure_grids(cache):
    for nv in range(1, 201):
        key = str(nv)
        if key not in cache:
            try:
                cache[key] = center_layout(grid_layout(nv)).tolist()
            except Exception:
                pass
    return cache


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False

    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = None

    res = certify_candidate(nv, arr) if arr is not None else None

    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if isinstance(old, list):
            try:
                old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                if len(old_arr) == nv and is_overlap_free(old_arr, tol=1e-7):
                    old_side = layout_side(old_arr)
                    if old_side <= side + 1e-12:
                        better = False
            except Exception:
                pass
        if better:
            val = center_layout(arr).tolist()
            cache[key] = val
            changed = True
    else:
        if key not in cache:
            try:
                cache[key] = center_layout(grid_layout(nv)).tolist()
                changed = True
            except Exception:
                pass

    if changed:
        _dump_json(INCUMBENTS, cache)

    if key in cache:
        _dump_json(RESULT, {key: cache[key]})


def solve():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    cache = ensure_grids(load_incumbents())
    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")

    def update_from(layout):
        nonlocal best_layout, best_side
        if layout is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        sd = layout_side(arr)
        if sd >= best_side - 1e-10:
            return False
        if not is_overlap_free(arr, tol=1e-7):
            return False
        best_layout, best_side = arr, sd
        return True

    if key in cache:
        update_from(cache[key])

    g = center_layout(grid_layout(n))
    update_from(g)
    if best_layout is None:
        best_layout = g
        best_side = layout_side(g)

    write_state(n, best_layout, cache)

    if n <= 1 or math.isqrt(n) ** 2 == n:
        write_state(n, best_layout, cache)
        _dump_json(RESULT, cache)
        return

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            if best_layout is not None and len(best_layout) == n:
                arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
                if is_overlap_free(arr, tol=1e-7):
                    cache[key] = center_layout(arr).tolist()
                else:
                    cache[key] = center_layout(grid_layout(n)).tolist()
            else:
                cache[key] = center_layout(grid_layout(n)).tolist()
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, cache)
        except Exception:
            pass
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception:
        alarm_set = False

    try:
        rot = best_global_rotation(
            best_layout,
            coarse=32 if n <= 120 else 20,
            fine=8 if n <= 120 else 6,
        )
        if update_from(rot):
            write_state(n, best_layout, cache)
    except Exception:
        pass

    lower = math.sqrt(n) * 1.000001

    lo = lower
    hi = best_side
    for it in range(6 if n <= 140 else 5):
        if time_left() < 0.95:
            break
        mid = 0.5 * (lo + hi)
        if mid <= lo + 1e-5 or mid >= hi - 1e-5:
            break
        effort = 2 if it == 0 else 1
        cand = try_mixed(n, mid, rng, effort=effort)
        if cand is not None:
            sd = layout_side(cand)
            if update_from(cand):
                write_state(n, best_layout, cache)
                hi = best_side
            else:
                hi = min(hi, sd)
        else:
            lo = mid

    for frac in (0.999, 0.997, 0.994, 0.990, 0.984, 0.976, 0.966):
        if time_left() < 0.85:
            break
        S = best_side * frac
        if S <= lower * 0.9995:
            break
        effort = 2 if n <= 125 else 1
        cand = try_mixed(n, S, rng, effort=effort)
        if cand is not None and update_from(cand):
            write_state(n, best_layout, cache)
            if time_left() > 1.1:
                try:
                    rot = best_global_rotation(
                        best_layout,
                        coarse=24 if n <= 120 else 16,
                        fine=6 if n <= 120 else 4,
                    )
                    if update_from(rot):
                        write_state(n, best_layout, cache)
                except Exception:
                    pass

    if time_left() > 1.25:
        target = max(lower, best_side * 0.9955)
        for _ in range(2):
            if time_left() < 0.85:
                break
            cand = refine_layout(best_layout, target, n, rng)
            if cand is not None and update_from(cand):
                write_state(n, best_layout, cache)
                target = max(lower, best_side * 0.9965)
            else:
                break

    if time_left() > 0.45:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=48 if n <= 120 else 24,
                fine=12 if n <= 120 else 6,
            )
            if update_from(rot):
                write_state(n, best_layout, cache)
        except Exception:
            pass

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    final = None
    res = certify_candidate(n, best_layout)
    if res is not None:
        final = center_layout(res[0])
    if final is None:
        final = center_layout(grid_layout(n))

    write_state(n, final, cache)
    _dump_json(RESULT, cache)


def main():
    try:
        solve()
    except Exception:
        try:
            n = int(sys.argv[1])
            key = str(n)
            cache = ensure_grids(load_incumbents())
            cache[key] = center_layout(grid_layout(n)).tolist()
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, cache)
        except Exception:
            pass


if __name__ == "__main__":
    main()
