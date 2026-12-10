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

PROCESS_START = time.time()
WALL_BUDGET = 8.2
HARD_BUDGET = 9.4
LBFGS_MAX_N = 420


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
    minima = [i for i in range(cnum)
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12
              and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)),
                                  bounds=(a0 - span, a0 + span),
                                  method="bounded",
                                  options={"xatol": 1e-12, "maxiter": 30})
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


def neighbor_pairs(layout, radius=1.55, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray")
    except Exception:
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
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n
            or not np.all(np.isfinite(arr))):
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
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy)))
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy)))
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy)))
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy)))
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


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

        dproj_dth_i = np.where(kmax == 0, dx * vix + dy * viy,
                               np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0))
        dproj_dth_j = np.where(kmax == 2, dx * vjx + dy * vjy,
                               np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0))

        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)

        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)

        F += rho_ov * float(np.sum(e * e))
        gx = (gx + np.bincount(first, weights=gxi, minlength=n)
              + np.bincount(second, weights=-gxi, minlength=n))
        gy = (gy + np.bincount(first, weights=gyi, minlength=n)
              + np.bincount(second, weights=-gyi, minlength=n))
        gth = (gth + np.bincount(first, weights=gthi, minlength=n)
               + np.bincount(second, weights=gthj, minlength=n))

    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g


def _pair_list(a, n, radius=1.9, max_pairs=90000):
    if n <= 60:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0:
        if n <= 300:
            return np.triu_indices(n, 1)
        return np.array([], dtype=int), np.array([], dtype=int)
    return f, s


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


def lb_shrink_iter(a, n, rng, target_L, max_iter=60, stop_at=None):
    if time_left() < 0.28:
        return None
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(a, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    a_c = clamp_to_square(a, target_L)
    if a_c is None:
        return None

    first, second = _pair_list(a_c, n)
    if len(first) == 0 and n > 1:
        return None

    z = np.empty(3 * n)
    z[0::3] = a_c[:, 0]
    z[1::3] = a_c[:, 1]
    z[2::3] = a_c[:, 2]

    lb = np.full(3 * n, -np.inf)
    ub = np.full(3 * n, np.inf)
    lb[2::3] = -np.pi / 4.0
    ub[2::3] = np.pi / 4.0
    bounds_list = list(zip(lb, ub))

    rem = (stop_at - time.time()) if stop_at is not None else time_left()
    if rem <= 0.03:
        return None
    n_outer = min(int(max_iter), max(5, int(rem * 38.0)))
    if n > 250:
        n_outer = min(n_outer, 12)
    if n > 420:
        n_outer = min(n_outer, 8)

    for rho in (45.0, 450.0, 4500.0):
        if time_left() < 0.22:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        try:
            res = minimize(
                pack_penalty_grad, z,
                args=(n, first, second, 10.0 * rho, rho, float(target_L)),
                method="L-BFGS-B", jac=True, bounds=bounds_list,
                options={"maxiter": n_outer, "maxfun": 2 * n_outer,
                         "ftol": 1e-13, "gtol": 1e-9},
            )
            z = res.x
            if len(first) <= 4000:
                a_check = np.empty((n, 3))
                a_check[:, 0] = z[0::3]
                a_check[:, 1] = z[1::3]
                a_check[:, 2] = z[2::3]
                f2, s2 = _pair_list(center_layout(a_check), n, radius=1.6)
                if len(f2) > 0:
                    first, second = f2, s2
        except Exception:
            return None

    new = np.empty((n, 3))
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        return None
    if max_overlap_layout(new) > 5e-7:
        return None
    mnx, mxx, mny, mxy = geo_bounds(new)
    side = max(mxx - mnx, mxy - mny)
    if side > float(target_L) + 1e-5:
        return None
    return new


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
    for it in range(max_iter):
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
            disp[:, d] = (np.bincount(f1, weights=0.5 * delta * v[:, d],
                                      minlength=len(a))
                          - np.bincount(f2, weights=0.5 * delta * v[:, d],
                                        minlength=len(a)))
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(f2, minlength=len(a))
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


def lbfgsb_search(seed, n, rng, stop_at=None):
    if stop_at is None:
        stop_at = time.time() + max(0.40, time_left() - 0.30)
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    best = None
    best_side = float("inf")
    if is_overlap_free(a, tol=1e-6):
        best = a.copy()
        best_side = layout_side(a)
    cur = a.copy()
    cur_side = best_side if best is not None else layout_side(a)

    if n <= 60:
        n_outer = 8
    elif n <= 160:
        n_outer = 5
    elif n <= 320:
        n_outer = 3
    else:
        n_outer = 2

    for _ in range(n_outer):
        if time_left() < 0.42 or time.time() > stop_at:
            break
        found = False
        if n <= 40:
            fracs = (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99,
                     0.993, 0.997, 0.9990, 0.9997)
        elif n <= 150:
            fracs = (0.90, 0.94, 0.96, 0.98, 0.99, 0.993, 0.997,
                     0.9990, 0.9997)
        elif n <= 300:
            fracs = (0.993, 0.997, 0.9990, 0.9997)
        else:
            fracs = (0.995, 0.9990, 0.9997)
        for frac in fracs:
            if time_left() < 0.38 or time.time() > stop_at:
                break
            target = cur_side * frac
            cand = lb_shrink_iter(
                cur, n, rng, target,
                max_iter=(80 if n <= 40 else (42 if n <= 150 else 24)),
                stop_at=stop_at,
            )
            if cand is None:
                continue
            sd = layout_side(cand)
            if sd < cur_side - 1e-9:
                cur = cand
                cur_side = sd
                if sd < best_side - 1e-9 and is_overlap_free(cand, tol=1e-6):
                    best = cand.copy()
                    best_side = sd
                    found = True
                    break
        if not found:
            break
    return best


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


def make_rotated_core(q, angle=math.pi / 4.0):
    if q <= 0:
        return np.zeros((0, 3), dtype=float)
    pts = []
    off = 0.5 * (q - 1)
    inv = 1.0 / math.sqrt(2.0)
    for i in range(q):
        for j in range(q):
            u = i - off
            v = j - off
            x = (u - v) * inv
            y = (u + v) * inv
            pts.append([x, y, angle])
    arr = np.asarray(pts, dtype=float)
    return center_layout(wrap_angles(arr))


def _gen_axis_candidates(cur, rng, max_c=1400):
    m = len(cur)
    if m == 0:
        return np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
                         [-1.0, 0.0], [0.0, -1.0]], dtype=float)
    xs = cur[:, 0]
    ys = cur[:, 1]
    th = cur[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    off = h + 0.5
    cand = []
    for xi, yi, oi in zip(xs.tolist(), ys.tolist(), off.tolist()):
        cand.append((xi + oi, yi))
        cand.append((xi - oi, yi))
        cand.append((xi, yi + oi))
        cand.append((xi, yi - oi))
        cand.append((xi + oi, yi + oi))
        cand.append((xi + oi, yi - oi))
        cand.append((xi - oi, yi + oi))
        cand.append((xi - oi, yi - oi))

    mnx, mxx, mny, mxy = geo_bounds(cur)
    ys_u = np.unique(np.round(ys, 6))
    if len(ys_u) > 28:
        ys_u = ys_u[np.linspace(0, len(ys_u) - 1, 28).astype(int)]
    for yy in ys_u.tolist():
        cand.append((mnx - 0.5, float(yy)))
        cand.append((mxx + 0.5, float(yy)))
    xs_u = np.unique(np.round(xs, 6))
    if len(xs_u) > 28:
        xs_u = xs_u[np.linspace(0, len(xs_u) - 1, 28).astype(int)]
    for xx in xs_u.tolist():
        cand.append((float(xx), mny - 0.5))
        cand.append((float(xx), mxy + 0.5))

    span = max(mxx - mnx, mxy - mny)
    if span < 32.0:
        gx = np.arange(mnx - 1.0, mxx + 1.01, 1.0)
        gy = np.arange(mny - 1.0, mxy + 1.01, 1.0)
        if len(gx) * len(gy) <= 420:
            for xx in gx.tolist():
                for yy in gy.tolist():
                    cand.append((float(xx), float(yy)))

    arr = np.asarray(cand, dtype=float)
    if len(arr) == 0:
        return np.array([[mnx - 0.5, 0.5 * (mny + mxy)]], dtype=float)
    arr = np.round(arr, 6)
    arr = np.unique(arr, axis=0)
    keep = ((arr[:, 0] >= mnx - 1.6) & (arr[:, 0] <= mxx + 1.6)
            & (arr[:, 1] >= mny - 1.6) & (arr[:, 1] <= mxy + 1.6))
    arr = arr[keep]
    if len(arr) == 0:
        arr = np.array([[mnx - 0.5, 0.5 * (mny + mxy)],
                        [mxx + 0.5, 0.5 * (mny + mxy)],
                        [0.5 * (mnx + mxx), mny - 0.5],
                        [0.5 * (mnx + mxx), mxy + 0.5]], dtype=float)
    if len(arr) > max_c:
        cx0 = 0.5 * (mnx + mxx)
        cy0 = 0.5 * (mny + mxy)
        d = np.maximum(np.abs(arr[:, 0] - cx0), np.abs(arr[:, 1] - cy0))
        idx = np.argsort(d)[:max_c]
        arr = arr[idx]
    return arr


def greedy_axis_fill(core, n, rng, mode=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if time_left() < 0.55:
        return None
    cur = center_layout(wrap_angles(np.asarray(core, dtype=float))).copy()
    if len(cur) > n:
        cur = cur[:n]
    if len(cur) == 0:
        cur = np.array([[0.0, 0.0, 0.0]], dtype=float)
    cur = center_layout(wrap_angles(cur))
    guard = 0
    while len(cur) < n:
        guard += 1
        if guard > n + 20:
            return None
        if time_left() < 0.42:
            return None
        cand = _gen_axis_candidates(cur, rng)
        C = len(cand)
        if C == 0:
            return None
        cth = np.zeros(C, dtype=float)
        mnx, mxx, mny, mxy = geo_bounds(cur)
        new_mnx = np.minimum(mnx, cand[:, 0] - 0.5)
        new_mxx = np.maximum(mxx, cand[:, 0] + 0.5)
        new_mny = np.minimum(mny, cand[:, 1] - 0.5)
        new_mxy = np.maximum(mxy, cand[:, 1] + 0.5)
        sides = np.maximum(new_mxx - new_mnx, new_mxy - new_mny)
        if len(cur):
            sep = _batch_sep(cand[:, 0], cand[:, 1], cth, cur)
            minsep = np.min(sep, axis=1)
            feas = minsep >= -1e-8
        else:
            minsep = np.full(C, np.inf)
            feas = np.ones(C, dtype=bool)
        if not np.any(feas):
            if rng.random() < 0.5:
                xnew = mxx + 1.0
            else:
                xnew = mnx - 1.0
            ynew = float(rng.uniform(mny, mxy)) if mxy > mny else 0.0
            cur = np.vstack([cur, [xnew, ynew, 0.0]])
            cur = center_layout(wrap_angles(cur))
            continue
        minsep_feas = np.where(feas, minsep, np.inf)
        score = sides + 1e-4 * np.maximum(0.0, minsep_feas)
        cx0 = 0.5 * (new_mnx + new_mxx)
        cy0 = 0.5 * (new_mny + new_mxy)
        score += 1e-8 * (np.abs(cx0) + np.abs(cy0))
        score += 1e-12 * rng.random(C) + 1e-13 * (mode + 1)
        score[~feas] = np.inf
        sel = int(np.argmin(score))
        if not np.isfinite(score[sel]):
            return None
        cur = np.vstack([cur, [cand[sel, 0], cand[sel, 1], 0.0]])
        if len(cur) % 11 == 0:
            cur = center_layout(wrap_angles(cur))
    cur = center_layout(wrap_angles(cur))
    if not np.all(np.isfinite(cur)):
        return None
    if not is_overlap_free(cur, tol=1e-6):
        return None
    return cur


def polish_candidate(seed, n, rng, deadline):
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float))).copy()
    if len(a) != n or not is_overlap_free(a, tol=1e-6):
        return None
    side = layout_side(a)
    for frac in (0.997, 0.990, 0.980):
        if time.time() > deadline or time_left() < 0.28:
            break
        target = max(math.sqrt(n) * 1.00005, side * frac)
        if target >= side - 1e-10:
            target = side * 0.999
        stop = min(deadline, time.time() + max(0.16, 0.42 * (deadline - time.time())))
        cand = shrink_relax(
            a, target, rng,
            max_iter=(80 if n <= 90 else 55),
            heat=0.006 if frac > 0.985 else 0.002,
            stop_at=stop,
        )
        if cand is not None and is_overlap_free(cand, tol=5e-7):
            sc = layout_side(cand)
            if sc < side - 1e-10:
                a = cand
                side = sc
    if n <= 240 and time.time() < deadline - 0.12 and time_left() > 0.32:
        target = max(math.sqrt(n) * 1.00005, side * 0.9965)
        cand = lb_shrink_iter(a, n, rng, target, max_iter=24, stop_at=deadline)
        if cand is not None and is_overlap_free(cand, tol=5e-7):
            if layout_side(cand) < side - 1e-10:
                a = cand
    return a


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    cache = load_incumbents()
    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")

    if key in cache:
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
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n), cache)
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
                    and np.all(np.isfinite(arr))):
                val = arr.tolist()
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

    def accept(cand):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3):
            return False
        if not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=48 if n <= 300 else 32,
                fine=12 if n <= 300 else 8,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    sqrtn = math.sqrt(n)
    sq = math.isqrt(n)
    q_order = []

    def addq(q):
        q = int(q)
        if 0 <= q <= sq and q not in q_order:
            q_order.append(q)

    if n <= 25:
        for q in range(0, min(sq, 6) + 1):
            addq(q)
    else:
        for alpha in (0.50, 0.65, 0.35, 0.80):
            addq(round(alpha * sqrtn))
        addq(max(1, sq - 2))
        addq(max(1, sq - 1))
        addq(sq)
        addq(2)
        addq(3)

    q_order = q_order[:8]
    seeds = []

    for qi, q in enumerate(q_order):
        if time_left() < 1.15:
            break
        variants = 1
        if n <= 60 and qi < 3:
            variants = 2
        for v in range(variants):
            if time_left() < 1.0:
                break
            core = make_rotated_core(q, math.pi / 4.0)
            seed = greedy_axis_fill(core, n, rng, mode=v + 3 * qi)
            if seed is None:
                continue
            if not is_overlap_free(seed, tol=1e-6):
                continue
            try:
                if time_left() > 0.75:
                    rot = best_global_rotation(
                        seed,
                        coarse=32 if n <= 120 else 24,
                        fine=8,
                    )
                    if layout_side(rot) < layout_side(seed) - 1e-12:
                        seed = rot
            except Exception:
                pass
            sd = layout_side(seed)
            seeds.append((sd, seed))
            accept(seed)

    seeds.sort(key=lambda x: x[0])

    for idx, (sd, seed) in enumerate(seeds[:3]):
        if time_left() < 0.95:
            break
        reserve = 0.75
        avail = max(0.25, time_left() - reserve)
        share = max(0.22, min(0.95, avail / max(1, 3 - idx)))
        deadline = time.time() + share
        pol = polish_candidate(seed, n, rng, deadline)
        if pol is not None:
            accept(pol)

    if time_left() > 1.05 and n <= LBFGS_MAX_N:
        bases = [best_layout.copy()]
        if seeds:
            if layout_side(seeds[0][1]) < layout_side(bases[0]) - 1e-9:
                bases.insert(0, seeds[0][1].copy())
            elif len(seeds) > 1:
                bases.append(seeds[1][1].copy())
        used = 0
        for base in bases[:2]:
            if time_left() < 0.9:
                break
            remain = max(1, 2 - used)
            per = max(0.40, min(1.45, (time_left() - 0.75) / remain))
            stop = time.time() + per
            cand = lbfgsb_search(base, n, rng, stop_at=stop)
            if cand is not None:
                accept(cand)
            used += 1

    attempts = 0
    fracs = (0.05, 0.12, 0.22, 0.35, 0.50)
    while time_left() > 0.82 and attempts < 48:
        attempts += 1
        low = math.sqrt(n) * 1.0001
        gap = max(0.0, best_side - low)
        frac = fracs[attempts % len(fracs)]
        if gap > 1e-10:
            target = best_side - gap * frac
        else:
            target = best_side * 0.9995
        if target >= best_side - 1e-10:
            target = best_side * 0.9995
        if attempts % 4 == 0:
            base = perturb_layout(best_layout, rng, 0.07 + 0.10 * rng.random())
        else:
            base = best_layout.copy()
        stop = time.time() + max(0.22, min(0.58, time_left() * 0.34))
        cand = shrink_relax(
            base, target, rng,
            max_iter=(72 if n <= 100 else 48),
            heat=0.005 if (attempts % 2 == 0) else 0.0,
            stop_at=stop,
        )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=5e-7):
            continue
        if layout_side(cand) < best_side - 1e-9:
            accept(cand)

    try:
        if time_left() > 0.40:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 200 else 40,
                fine=16 if n <= 200 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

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
    except Exception:
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            write_state(n, center_layout(grid_layout(n)), cache)
        except Exception:
            pass


if __name__ == "__main__":
    main()
