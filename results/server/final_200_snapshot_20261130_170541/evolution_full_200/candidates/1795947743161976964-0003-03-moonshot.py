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
WALL_BUDGET = 8.55
HARD_BUDGET = 9.45

_CAND_CACHE = {}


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
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def best_global_rotation(layout, coarse=48, fine=12):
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


def repair_layout(a, target, rng, max_iter=36):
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


def optimize_layout(seed, target, n, rng):
    if time_left() < 0.42:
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

    if n <= 40:
        maxit = 90
    elif n <= 100:
        maxit = 70
    elif n <= 160:
        maxit = 55
    else:
        maxit = 45

    stages = [
        (30.0, maxit),
        (300.0, maxit),
        (3000.0, maxit),
        (30000.0, max(18, maxit // 2)),
    ]

    for rho, it in stages:
        if time_left() < 0.32:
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
                    "ftol": 1e-12,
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

    if max_overlap_layout(a) > 1e-7 and time_left() > 0.35:
        z2 = np.empty(3 * n)
        z2[0::3] = a[:, 0]
        z2[1::3] = a[:, 1]
        z2[2::3] = a[:, 2]
        try:
            res = minimize(
                pack_penalty_grad,
                z2,
                args=(n, first, second, 2.0e6, 2.0e5, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={
                    "maxiter": 38,
                    "maxfun": 76,
                    "ftol": 1e-13,
                    "gtol": 1e-9,
                },
            )
            z2 = res.x
            a[:, 0] = z2[0::3]
            a[:, 1] = z2[1::3]
            a[:, 2] = z2[2::3]
            a = center_layout(wrap_angles(a))
        except Exception:
            pass

    if max_overlap_layout(a) > 1e-7:
        rep = repair_layout(a, target, rng)
        if rep is None:
            return None
        a = rep

    if max_overlap_layout(a) > 2e-7:
        return None
    if layout_side(a) > target + 2e-5:
        return None
    return center_layout(wrap_angles(a))


def conflict_mask(x, y, th, X, Y, TH, tol=1e-8):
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
    sep = np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))
    return sep < -tol


def make_candidates(S):
    key = round(float(S), 4)
    if key in _CAND_CACHE:
        return _CAND_CACHE[key]

    S = float(S)
    half = 0.5 * S
    chunks = []

    m = int(math.floor(S + 1e-9))
    if m > 0:
        xs = -half + 0.5 + np.arange(m, dtype=float)
        ys = -half + 0.5 + np.arange(m, dtype=float)
        X, Y = np.meshgrid(xs, ys)
        X = X.ravel()
        Y = Y.ravel()
        TH = np.zeros_like(X)
        chunks.append(np.column_stack([X, Y, TH]))

    hrot = 0.5 * math.sqrt(2.0)
    lo = -half + hrot
    hi = half - hrot
    if hi >= lo:
        a = 1.0 / math.sqrt(2.0)
        M = int(S / math.sqrt(2.0)) + 3
        ii = np.arange(-M, M + 1, dtype=float)
        I, J = np.meshgrid(ii, ii)
        shifts = [(i / 4.0, j / 4.0) for i in range(4) for j in range(4)]
        for su, sv in shifts:
            Xr = (I + su - (J + sv)) * a
            Yr = (I + su + (J + sv)) * a
            mask = (Xr >= lo) & (Xr <= hi) & (Yr >= lo) & (Yr <= hi)
            if not np.any(mask):
                continue
            xr = Xr[mask].ravel()
            yr = Yr[mask].ravel()
            tr = np.full_like(xr, math.pi / 4.0)
            chunks.append(np.column_stack([xr, yr, tr]))

    if not chunks:
        arr = np.zeros((0, 3), dtype=float)
        _CAND_CACHE[key] = arr
        return arr

    arr = np.vstack(chunks)
    arr = np.round(arr, 6)
    arr = np.unique(arr, axis=0)
    _CAND_CACHE[key] = arr
    return arr


def greedy_select(cands, n, rng, mode=0, rot_target=None):
    C = len(cands)
    if C < n:
        return None

    blocked = np.zeros(C, dtype=bool)
    chosen = []

    def pick(idx):
        chosen.append(idx)
        conf = conflict_mask(
            cands[idx, 0],
            cands[idx, 1],
            cands[idx, 2],
            cands[:, 0],
            cands[:, 1],
            cands[:, 2],
        )
        blocked[:] |= conf
        blocked[idx] = True

    if rot_target is not None and rot_target > 0:
        rot = np.where(np.abs(cands[:, 2]) > 1e-6)[0]
        if len(rot) > 0:
            mm = mode % 4
            if mm == 0:
                order_rot = rot[rng.permutation(len(rot))]
            elif mm == 1:
                score = cands[rot, 0] + cands[rot, 1] + 1e-6 * rng.random(len(rot))
                order_rot = rot[np.argsort(score)]
            elif mm == 2:
                score = cands[rot, 0] - cands[rot, 1] + 1e-6 * rng.random(len(rot))
                order_rot = rot[np.argsort(score)]
            else:
                score = -(cands[rot, 0] + cands[rot, 1]) + 1e-6 * rng.random(len(rot))
                order_rot = rot[np.argsort(score)]

            cnt = 0
            for idx in order_rot:
                if blocked[idx]:
                    continue
                pick(idx)
                cnt += 1
                if cnt >= rot_target or len(chosen) >= n:
                    break
            if len(chosen) >= n:
                return cands[chosen[:n]]

    if mode % 3 == 0:
        order = rng.permutation(C)
    elif mode % 3 == 1:
        score = -(np.abs(cands[:, 0]) + np.abs(cands[:, 1])) + rng.normal(
            0.0, 0.5, C
        )
        order = np.argsort(score)
    else:
        score = cands[:, 0] + cands[:, 1] + rng.normal(0.0, 0.5, C)
        order = np.argsort(score)

    for idx in order:
        if blocked[idx]:
            continue
        pick(idx)
        if len(chosen) >= n:
            break

    if len(chosen) >= n:
        return cands[chosen[:n]]
    return None


def perturb_layout(layout, rng, strength=0.08):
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
        a[idx2, 0] += rng.normal(0.0, strength * 0.03, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.03, size=len(idx2))
    return wrap_angles(center_layout(a))


def random_mixed_seed(n, target, rng):
    a = center_layout(grid_layout(n))
    side = layout_side(a)
    if side > target and side > 1e-15:
        a[:, :2] *= target / side
        a = center_layout(a)
    mask = rng.random(n) < 0.42
    a[mask, 2] = math.pi / 4.0
    a[:, 0] += rng.normal(0.0, 0.015, size=n)
    a[:, 1] += rng.normal(0.0, 0.015, size=n)
    return center_layout(wrap_angles(a))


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


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)

    arr = None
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
                if gr is not None:
                    out_val = center_layout(gr[0]).tolist()
                else:
                    out_val = g.tolist()
            except Exception:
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

    try:
        _dump_json(RESULT, {key: out_val})
    except Exception:
        pass


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    cache = load_incumbents()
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
        if sd >= best_side - 1e-9:
            return False
        res = certify_candidate(n, arr)
        if res is not None and res[1] < best_side - 1e-10:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    if key in cache:
        update_from(cache[key])

    g = center_layout(grid_layout(n))
    update_from(g)

    if best_layout is None:
        best_layout = center_layout(grid_layout(n))
        best_side = layout_side(best_layout)

    write_state(n, best_layout, cache)

    if n <= 1 or math.isqrt(n) ** 2 == n:
        write_state(n, best_layout, cache)
        return

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            if best_layout is not None and len(best_layout) == n:
                val = center_layout(wrap_angles(np.asarray(best_layout, dtype=float))).tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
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

    sqrtn = math.sqrt(n)
    lower = sqrtn * 1.0002

    try:
        rot = best_global_rotation(best_layout, coarse=48, fine=12)
        update_from(rot)
    except Exception:
        pass

    attempt = 0
    while time_left() > 0.62:
        attempt += 1
        if attempt > 160:
            break

        fracs = (0.998, 0.995, 0.990, 0.982, 0.972, 0.960, 0.945, 0.925)
        frac = fracs[(attempt - 1) % len(fracs)]
        target = max(lower, best_side * frac)
        if target >= best_side - 1e-12:
            target = best_side * 0.998

        mode = attempt % 10
        seed = None

        if mode in (0, 1, 2, 3, 4, 5):
            S = min(best_side * 1.004, target * 1.025)
            S = max(S, target * 1.002)
            cands = make_candidates(S)
            if len(cands) >= n:
                rot_opts = [
                    0,
                    max(2, int(0.03 * n)),
                    max(4, int(0.08 * n)),
                    max(6, int(0.15 * n)),
                    max(8, int(0.25 * n)),
                    max(10, int(0.36 * n)),
                ]
                rt = rot_opts[(attempt // 2) % len(rot_opts)]
                seed = greedy_select(
                    cands, n, rng, mode=attempt % 4, rot_target=rt
                )

        if seed is None:
            if mode in (6, 7):
                if best_layout is not None:
                    seed = perturb_layout(
                        best_layout, rng, 0.03 + 0.12 * rng.random()
                    )
                else:
                    seed = grid_layout(n)
            elif mode == 8:
                seed = random_mixed_seed(n, target, rng)
            else:
                seed = grid_layout(n)

        if seed is None:
            continue

        sd_seed = layout_side(seed)
        update_from(seed)

        target_opt = target
        if sd_seed < target_opt:
            target_opt = max(lower, sd_seed * 0.995)

        cand = optimize_layout(seed, target_opt, n, rng)
        if cand is not None:
            if update_from(cand):
                write_state(n, best_layout, cache)
                try:
                    rot = best_global_rotation(best_layout, coarse=32, fine=8)
                    if update_from(rot):
                        write_state(n, best_layout, cache)
                except Exception:
                    pass

        if attempt % 7 == 0 and best_layout is not None and time_left() > 0.85:
            tt = max(lower, best_side * 0.996)
            cand = optimize_layout(best_layout, tt, n, rng)
            if cand is not None and update_from(cand):
                write_state(n, best_layout, cache)

    for _ in range(4):
        if time_left() < 0.42 or best_layout is None:
            break
        tt = max(lower, best_side * 0.994)
        cand = optimize_layout(best_layout, tt, n, rng)
        if cand is not None:
            update_from(cand)
        else:
            break

    try:
        if best_layout is not None and time_left() > 0.28:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 200 else 40,
                fine=16 if n <= 200 else 10,
            )
            update_from(rot)
    except Exception:
        pass

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    final = None
    if best_layout is not None:
        res = certify_candidate(n, best_layout)
        if res is not None:
            final = center_layout(res[0])
    if final is None:
        final = center_layout(grid_layout(n))

    write_state(n, final, cache)


def main():
    try:
        run_algorithm()
    except Exception:
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            write_state(n, center_layout(grid_layout(n)), cache)
        except Exception:
            pass


if __name__ == "__main__":
    main()
