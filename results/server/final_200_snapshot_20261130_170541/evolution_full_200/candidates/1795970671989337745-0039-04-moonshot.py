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
WALL_BUDGET = 7.2
HARD_BUDGET = 8.8
SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2

STATS = {"phases": {}, "exceptions": []}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def get_phase(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def bump(name, calls=0, valid=0, accepted=0, seconds=0.0):
    p = get_phase(name)
    p["calls"] += int(calls)
    p["valid"] += int(valid)
    p["accepted"] += int(accepted)
    p["seconds"] += float(seconds)


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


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


def best_global_rotation(layout, coarse=64, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(16, int(coarse))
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
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
    return center_layout(arr)


def row_stagger_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return grid_layout(n)
    if variant % 3 == 0:
        W = k + 1
    elif variant % 3 == 1:
        W = max(1, k)
    else:
        W = k + 2
    W = max(1, min(int(W), int(n)))
    H = max(1, (n + W - 1) // W)
    base = n // H
    rem = n - base * H
    counts = [base] * H
    order = list(range(H))
    if variant % 2 == 1:
        rng.shuffle(order)
    else:
        order = sorted(
            range(H), key=lambda i: (abs(i - (H - 1) / 2.0), i), reverse=True
        )
    for i in order[:rem]:
        counts[i] += 1
    for i in range(H):
        while counts[i] > W:
            counts[i] -= 1
            j = min(range(H), key=lambda t: counts[t])
            counts[j] += 1
    pts = []
    y = 0.0
    for i, c in enumerate(counts):
        c = max(0, min(int(c), W))
        x0 = 0.5 * (W - c)
        shift = 0.0
        if variant >= 3 and (i % 2 == 1) and c > 0:
            shift = 0.35 if variant % 2 == 0 else -0.35
        for j in range(c):
            pts.append([x0 + j + shift, y + 0.5, 0.0])
        y += 1.0
    arr = np.array(pts, dtype=float)
    if len(arr) != n:
        if len(arr) < n:
            while len(arr) < n:
                arr = np.vstack([arr, [0.5, 0.5, 0.0]])
        else:
            arr = arr[:n]
    arr[:, 0] -= 0.5 * W
    arr[:, 1] -= 0.5 * H
    return center_layout(wrap_angles(arr))


def supergrid_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return grid_layout(n)
    k += 1
    total = k * k
    q = total - n
    if q <= 0:
        return grid_layout(n)
    cells = [(i, j) for i in range(k) for j in range(k)]
    if variant % 4 == 0:
        order = sorted(cells, key=lambda ij: (-(ij[0] + ij[1]), rng.random()))
    elif variant % 4 == 1:
        order = sorted(
            cells,
            key=lambda ij: (
                min(ij[0], ij[1], k - 1 - ij[0], k - 1 - ij[1]),
                -(ij[0] + ij[1]),
                rng.random(),
            ),
        )
    elif variant % 4 == 2:
        order = sorted(
            cells,
            key=lambda ij: (
                min(
                    ij[0] + ij[1],
                    (k - 1 - ij[0]) + ij[1],
                    ij[0] + (k - 1 - ij[1]),
                    (k - 1 - ij[0]) + (k - 1 - ij[1]),
                ),
                rng.random(),
            ),
        )
    else:
        order = list(cells)
        rng.shuffle(order)
    holes = set(order[: min(q, len(order))])
    pts = []
    for ij in cells:
        if ij in holes:
            continue
        i, j = ij
        pts.append([i + 0.5, j + 0.5, 0.0])
    if len(pts) > n:
        pts = pts[:n]
    while len(pts) < n:
        pts.append([rng.uniform(0.0, k), rng.uniform(0.0, k), 0.0])
    arr = np.array(pts, dtype=float)
    arr[:, 0] -= 0.5 * k
    arr[:, 1] -= 0.5 * k
    return center_layout(wrap_angles(arr))


def pinwheel_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = int(math.ceil(math.sqrt(n)))
    cx = (k - 1) * 0.5
    cy = (k - 1) * 0.5
    cells = [(i, j) for i in range(k) for j in range(k)]
    if variant % 3 == 0:
        cells.sort(key=lambda ij: (abs(ij[0] - cx) + abs(ij[1] - cy), rng.random()))
    elif variant % 3 == 1:
        cells.sort(key=lambda ij: (-(abs(ij[0] - cx) + abs(ij[1] - cy)), rng.random()))
    else:
        cells.sort(key=lambda ij: (math.atan2(ij[0] - cx, ij[1] - cy), rng.random()))
    pts = []
    for idx, (i, j) in enumerate(cells[:n]):
        x = i + 0.5 - 0.5 * k
        y = j + 0.5 - 0.5 * k
        turn = (i - j + variant) % 4
        if turn == 0:
            ang = math.atan2(y, x)
        elif turn == 1:
            ang = math.atan2(y, x) + math.pi / 2.0
        elif turn == 2:
            ang = 0.5 * math.atan2(y, x)
        else:
            ang = 0.0
        ang = (ang + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
        pts.append([x, y, ang])
    return center_layout(wrap_angles(np.array(pts, dtype=float)))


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
        or arr.shape != (n, 3)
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


def lb_shrink_iter(a, n, target_L, rng, max_iter=32, stop_at=None):
    if time_left() < 0.22:
        return None
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(a, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    a_c = clamp_to_square(a, target_L)
    if a_c is None:
        return None
    first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n)
    z[0::3] = a_c[:, 0]
    z[1::3] = a_c[:, 1]
    z[2::3] = a_c[:, 2]
    lb = np.full(3 * n, -np.inf)
    ub = np.full(3 * n, np.inf)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))
    n_outer = max(4, int(max_iter))
    for rho in (30.0, 300.0):
        if time_left() < 0.18:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 10.0 * rho, rho, float(target_L)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": n_outer,
                    "maxfun": 2 * n_outer,
                    "ftol": 1e-12,
                    "gtol": 1e-8,
                },
            )
            z = res.x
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
    if layout_side(new) > float(target_L) + 1e-5:
        return None
    return new


def lbfgsb_search(seed, n, rng, stop_at=None):
    if stop_at is None:
        stop_at = time.time() + max(0.40, time_left() - 0.30)
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if not is_overlap_free(a, tol=1e-6):
        return None
    best = a.copy()
    best_side = layout_side(a)
    cur = a.copy()
    cur_side = best_side
    if n <= 60:
        fracs = (0.95, 0.98, 0.99, 0.995, 0.998, 0.9995)
    elif n <= 140:
        fracs = (0.98, 0.99, 0.995, 0.998, 0.9995)
    else:
        fracs = (0.99, 0.995, 0.998, 0.999, 0.9995)
    for frac in fracs:
        if time_left() < 0.30 or time.time() > stop_at:
            break
        target = cur_side * frac
        cand = lb_shrink_iter(
            cur,
            n,
            target,
            rng,
            max_iter=(34 if n <= 100 else 24),
            stop_at=stop_at,
        )
        if cand is None:
            continue
        sd = layout_side(cand)
        if sd < cur_side - 1e-9:
            cur = cand
            cur_side = sd
            if sd < best_side - 1e-9:
                best = cand.copy()
                best_side = sd
    if best_side < layout_side(a) - 1e-9:
        return best
    return None


def shrink_relax(base, target, rng, max_iter=60, heat=0.0, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(np.asarray(base, dtype=float))
    n = len(a)
    if n == 0:
        return None
    cur = layout_side(a)
    if cur <= 1e-15 or target <= 0.0:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= target / cur
        a = center_layout(a)
    first, second = np.triu_indices(n, 1)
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


def add_seed_bank(seed_bank, side, arr, max_keep=8):
    if arr is None or side <= 0.0:
        return
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not np.all(np.isfinite(a)):
        return
    seed_bank.append((float(side), center_layout(wrap_angles(a)).copy()))
    seed_bank.sort(key=lambda t: t[0])
    if len(seed_bank) > max_keep:
        del seed_bank[max_keep:]


def count_axis_cells(p, q, S, limit=None):
    half = 0.5 * float(S)
    ph = 0.5 * float(p)
    qh = 0.5 * float(q)
    cnt = 0
    for sx in (-1.0, 1.0):
        i = 0
        while True:
            ax = half - 0.5 - i
            if ax <= 1e-10:
                break
            x = sx * ax
            for sy in (-1.0, 1.0):
                j = 0
                while True:
                    ay = half - 0.5 - j
                    if ay <= 1e-10:
                        break
                    y = sy * ay
                    U = (x + y) * INV_SQRT2
                    V = (y - x) * INV_SQRT2
                    du = max(0.0, abs(U) - ph)
                    dv = max(0.0, abs(V) - qh)
                    if du + dv >= INV_SQRT2 - 1e-12:
                        cnt += 1
                        if limit is not None and cnt >= limit:
                            return cnt
                    j += 1
            i += 1
    return cnt


def build_diamond_candidate(n, p, q, S):
    rcount = int(p) * int(q)
    need = int(n) - rcount
    if need < 0:
        return None
    half = 0.5 * float(S)
    central_xy_half = (p + q) / (2.0 * SQRT2)
    if central_xy_half > half + 1e-9:
        return None
    ph = 0.5 * float(p)
    qh = 0.5 * float(q)

    cells = []
    for sx in (-1.0, 1.0):
        i = 0
        while True:
            ax = half - 0.5 - i
            if ax <= 1e-10:
                break
            x = sx * ax
            for sy in (-1.0, 1.0):
                j = 0
                while True:
                    ay = half - 0.5 - j
                    if ay <= 1e-10:
                        break
                    y = sy * ay
                    U = (x + y) * INV_SQRT2
                    V = (y - x) * INV_SQRT2
                    du = max(0.0, abs(U) - ph)
                    dv = max(0.0, abs(V) - qh)
                    if du + dv >= INV_SQRT2 + 1e-11:
                        cells.append((x, y, sx, sy))
                    j += 1
            i += 1

    if len(cells) < need:
        return None
    cells.sort(key=lambda c: max(abs(c[0]) + 0.5, abs(c[1]) + 0.5))
    selected = []
    for c in cells:
        x, y, sx, sy = c
        conflict = False
        for ox, oy, osx, osy in selected:
            if osx == sx and osy == sy:
                continue
            if abs(x - ox) < 1.0 - 1e-9 and abs(y - oy) < 1.0 - 1e-9:
                conflict = True
                break
        if not conflict:
            selected.append(c)
            if len(selected) >= need:
                break
    if len(selected) < need:
        return None

    rot = np.empty((rcount, 3), dtype=float)
    idx = 0
    for a in range(int(p)):
        u = -0.5 * p + 0.5 + a
        for b in range(int(q)):
            v = -0.5 * q + 0.5 + b
            rot[idx, 0] = (u - v) * INV_SQRT2
            rot[idx, 1] = (u + v) * INV_SQRT2
            rot[idx, 2] = math.pi / 4.0
            idx += 1

    if need:
        axis = np.empty((need, 3), dtype=float)
        for k, c in enumerate(selected):
            axis[k, 0] = c[0]
            axis[k, 1] = c[1]
            axis[k, 2] = 0.0
        arr = np.vstack([rot, axis])
    else:
        arr = rot
    arr = center_layout(wrap_angles(arr))
    return arr


def structural_search(n, rng, deadline, accept, seed_bank):
    start = time.time()
    calls = 0
    valid_count = 0
    accepted_before = get_phase("accept")["accepted"]

    dmax = min(12, int(math.sqrt(n)) + 3)
    pairs = []
    for p in range(0, dmax + 1):
        for q in range(0, dmax + 1):
            if p == 0 and q == 0:
                pairs.append((0, 0))
            elif p > 0 and q > 0 and p * q <= n:
                pairs.append((p, q))
    pairs.sort(
        key=lambda pq: (
            abs(pq[0] - pq[1]),
            -min(pq[0] * pq[1], n),
            pq[0] + pq[1],
        )
    )

    def try_candidate(p, q, S):
        nonlocal calls, valid_count
        if time.time() > deadline:
            return
        calls += 1
        cand = build_diamond_candidate(n, p, q, S)
        if cand is None:
            return
        side = layout_side(cand)
        if side <= 0.0 or not is_overlap_free(cand, tol=1e-6):
            return
        valid_count += 1
        add_seed_bank(seed_bank, side, cand)
        accept(cand)

    for p, q in pairs:
        if time.time() > deadline:
            break
        need = n - p * q
        lower = max(
            1.0,
            math.sqrt(n) * 0.93,
            (p + q) / SQRT2,
        )
        upper = max(math.sqrt(n) + 2.6, lower + 1.3)
        cnt_hi = count_axis_cells(p, q, upper, need)
        while cnt_hi < need and upper < math.sqrt(n) + 6.0:
            upper += 0.5
            cnt_hi = count_axis_cells(p, q, upper, need)
        if cnt_hi < need:
            continue
        lo, hi = lower, upper
        for _ in range(12):
            if time.time() > deadline:
                break
            mid = 0.5 * (lo + hi)
            if count_axis_cells(p, q, mid, need) >= need:
                hi = mid
            else:
                lo = mid
        S0 = hi
        deltas = (0.0, 0.01, 0.03, 0.06, 0.10, 0.16, 0.24, 0.34, 0.46)
        for delta in deltas:
            if time.time() > deadline:
                break
            try_candidate(p, q, S0 + delta)
        for _ in range(2):
            if time.time() > deadline:
                break
            try_candidate(p, q, S0 + 0.02 + 0.45 * rng.random())

    while time.time() < deadline:
        p = int(rng.integers(0, dmax + 1))
        q = int(rng.integers(0, dmax + 1))
        if (p == 0) != (q == 0):
            continue
        if p * q > n:
            continue
        lower = max(1.0, math.sqrt(n) * 0.90, (p + q) / SQRT2)
        S = lower + 1.8 * rng.random()
        try_candidate(p, q, S)

    accepted_after = get_phase("accept")["accepted"]
    bump(
        "structural_diamond",
        calls=calls,
        valid=valid_count,
        accepted=accepted_after - accepted_before,
        seconds=time.time() - start,
    )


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
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cold_start = os.environ.get("SEARCH_COLD_START") == "1"

    cache = load_incumbents()
    best_layout = None
    best_side = float("inf")

    if not cold_start and key in cache:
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
            if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)):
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

    seed_bank = []

    def accept(cand):
        nonlocal best_layout, best_side
        p = get_phase("accept")
        p["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        side = layout_side(arr)
        if side >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            p["accepted"] += 1
            add_seed_bank(seed_bank, best_side, best_layout)
            return True
        return False

    add_seed_bank(seed_bank, best_side, best_layout)

    try:
        structural_deadline = PROCESS_START + max(1.6, 0.35 * WALL_BUDGET)
        if time_left() > 1.0:
            structural_search(n, rng, structural_deadline, accept, seed_bank)
    except Exception as error:
        record_exception("structural_search", error)

    try:
        legacy_candidates = []
        for v in range(3):
            legacy_candidates.append(row_stagger_seed(n, rng, v))
        for v in range(3):
            legacy_candidates.append(supergrid_seed(n, rng, v))
        for v in range(2):
            legacy_candidates.append(pinwheel_seed(n, rng, v))
        legacy_candidates.append(center_layout(grid_layout(n)))
        for s in legacy_candidates:
            if s is None:
                continue
            try:
                if is_overlap_free(s, tol=1e-6):
                    sd = layout_side(s)
                    add_seed_bank(seed_bank, sd, s)
                    accept(s)
            except Exception:
                pass
    except Exception as error:
        record_exception("legacy_seeds", error)

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=(72 if n <= 300 else 48),
                fine=(20 if n <= 300 else 10),
            )
            accept(rot)
    except Exception as error:
        record_exception("global_rotation_early", error)

    if seed_bank:
        try:
            order = list(range(min(4, len(seed_bank))))
            for idx in order:
                if time_left() < 0.8:
                    break
                _, seed = seed_bank[idx]
                if time_left() > 1.2:
                    stop_at = time.time() + min(0.60, max(0.25, time_left() * 0.30))
                    t0 = time.time()
                    cand = lbfgsb_search(seed, n, rng, stop_at=stop_at)
                    bump("lbfgsb_search", calls=1, valid=(cand is not None), seconds=time.time() - t0)
                    if cand is not None:
                        accept(cand)
                gap = max(0.0, best_side - math.sqrt(n) * 1.0001)
                for frac in (0.05, 0.14):
                    if time_left() < 0.7:
                        break
                    target = best_side - gap * frac if gap > 1e-10 else best_side * 0.9995
                    if target >= best_side - 1e-10:
                        target = best_side * 0.9995
                    stop_at = time.time() + min(0.45, max(0.20, time_left() * 0.28))
                    t0 = time.time()
                    cand = shrink_relax(
                        seed,
                        target,
                        rng,
                        max_iter=(78 if n <= 90 else 58),
                        heat=(0.0025 if frac > 0.10 else 0.0),
                        stop_at=stop_at,
                    )
                    bump(
                        "shrink_relax",
                        calls=1,
                        valid=(cand is not None),
                        seconds=time.time() - t0,
                    )
                    if cand is not None:
                        accept(cand)
        except Exception as error:
            record_exception("seed_refinement", error)

    attempt = 0
    while time_left() > 0.45 and attempt < 70:
        attempt += 1
        try:
            low = math.sqrt(n) * 1.0001
            gap = max(0.0, best_side - low)
            fracs = (0.06, 0.12, 0.20, 0.30, 0.42, 0.55, 0.70, 0.85, 0.95)
            frac = fracs[attempt % len(fracs)]
            target = best_side - gap * frac if gap > 1e-10 else best_side * 0.9995
            if target >= best_side - 1e-10:
                target = best_side * 0.9995

            if attempt % 5 == 0 and len(seed_bank) > 1:
                base = seed_bank[attempt % len(seed_bank)][1].copy()
            elif attempt % 3 == 0:
                base = perturb_layout(
                    best_layout, rng, 0.035 + 0.055 * rng.random()
                )
            else:
                base = best_layout.copy()

            stop_at = time.time() + max(
                0.20, min(0.55, (time_left() - 0.25) * 0.45)
            )
            t0 = time.time()
            cand = shrink_relax(
                base,
                target,
                rng,
                max_iter=(84 if n <= 120 else 58),
                heat=(0.003 if attempt % 2 == 0 else 0.0),
                stop_at=stop_at,
            )
            bump(
                "shrink_relax",
                calls=1,
                valid=(cand is not None),
                seconds=time.time() - t0,
            )
            if cand is not None and accept(cand):
                if time_left() > 1.5:
                    c2 = lb_shrink_iter(
                        best_layout,
                        n,
                        best_side * 0.998,
                        rng,
                        max_iter=20,
                        stop_at=time.time() + 0.40,
                    )
                    if c2 is not None:
                        accept(c2)

            if attempt % 6 == 0 and time_left() > 1.0:
                stop_at = time.time() + 0.50
                t0 = time.time()
                c2 = lbfgsb_search(best_layout, n, rng, stop_at=stop_at)
                bump(
                    "lbfgsb_search",
                    calls=1,
                    valid=(c2 is not None),
                    seconds=time.time() - t0,
                )
                if c2 is not None:
                    accept(c2)

        except Exception as error:
            record_exception("main_local_loop", error)

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(
                best_layout,
                coarse=(128 if n <= 300 else 64),
                fine=(30 if n <= 300 else 14),
            )
            accept(rot)
    except Exception as error:
        record_exception("global_rotation_final", error)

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
        except Exception:
            pass


if __name__ == "__main__":
    main()
