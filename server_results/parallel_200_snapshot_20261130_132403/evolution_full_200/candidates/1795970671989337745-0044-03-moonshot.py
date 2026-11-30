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
WALL_BUDGET = 8.35
HARD_BUDGET = 9.45

STATS = {"phases": {}, "exceptions": []}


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


def half_extent(theta):
    return 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))


def rotated_side(a, angle):
    c, s = math.cos(angle), math.sin(angle)
    xr = c * a[:, 0] - s * a[:, 1]
    yr = s * a[:, 0] + c * a[:, 1]
    th = a[:, 2] + angle
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def rotate_layout(layout, angle):
    a = np.asarray(layout, dtype=float).copy()
    if len(a) and abs(angle) > 1e-15:
        c, s = math.cos(angle), math.sin(angle)
        x, y = a[:, 0].copy(), a[:, 1].copy()
        a[:, 0] = c * x - s * y
        a[:, 1] = s * x + c * y
        a[:, 2] += angle
    return wrap_angles(center_layout(a))


def best_global_rotation(layout, coarse=48, fine=12):
    ph = phase_stats("best_global_rotation")
    ph["calls"] += 1
    started = time.time()
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        ph["valid"] += 1
        ph["seconds"] += time.time() - started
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
                options={"xatol": 1e-13, "maxiter": 36},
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
    out = rotate_layout(arr, best_angle)
    ph["valid"] += 1
    ph["seconds"] += time.time() - started
    return out


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
    return center_layout(arr)


def pair_gap(a, first, second):
    if len(first) == 0:
        return np.zeros(0, dtype=float)
    c = np.cos(a[:, 2])
    s = np.sin(a[:, 2])
    ci, si = c[first], s[first]
    cj, sj = c[second], s[second]
    dx = a[first, 0] - a[second, 0]
    dy = a[first, 1] - a[second, 1]
    pr0 = dx * ci + dy * si
    pr1 = -dx * si + dy * ci
    pr2 = dx * cj + dy * sj
    pr3 = -dx * sj + dy * cj
    maxproj = np.maximum(
        np.maximum(np.abs(pr0), np.abs(pr1)),
        np.maximum(np.abs(pr2), np.abs(pr3)),
    )
    cd = ci * cj + si * sj
    sd = si * cj - ci * sj
    h = 0.5 * (1.0 + np.abs(cd) + np.abs(sd))
    return maxproj - h


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return 0.0
    first, second = np.triu_indices(n, 1)
    gap = pair_gap(a, first, second)
    if len(gap) == 0:
        return 0.0
    return float(np.max(np.maximum(0.0, -gap)))


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    if cand is None:
        return None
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


def patch_layout(P, Q, theta, sx=0.0, sy=0.0):
    if P <= 0 or Q <= 0:
        return np.zeros((0, 3), dtype=float)
    c, s = math.cos(theta), math.sin(theta)
    ux, uy = c, s
    vx, vy = -s, c
    out = np.empty((P * Q, 3), dtype=float)
    k = 0
    for i in range(P):
        ai = i - 0.5 * (P - 1)
        for j in range(Q):
            bj = j - 0.5 * (Q - 1)
            out[k, 0] = sx + ai * ux + bj * vx
            out[k, 1] = sy + ai * uy + bj * vy
            out[k, 2] = theta
            k += 1
    return out


def candidate_patch_min_gap(cx, cy, cth, patch):
    C = len(cx)
    if C == 0:
        return np.zeros(0, dtype=float)
    if len(patch) == 0:
        return np.full(C, np.inf)
    ci = np.cos(cth)[:, None]
    si = np.sin(cth)[:, None]
    cj = np.cos(patch[:, 2])[None, :]
    sj = np.sin(patch[:, 2])[None, :]
    dx = cx[:, None] - patch[None, :, 0]
    dy = cy[:, None] - patch[None, :, 1]
    pr0 = dx * ci + dy * si
    pr1 = -dx * si + dy * ci
    pr2 = dx * cj + dy * sj
    pr3 = -dx * sj + dy * cj
    maxproj = np.maximum(
        np.maximum(np.abs(pr0), np.abs(pr1)),
        np.maximum(np.abs(pr2), np.abs(pr3)),
    )
    cd = ci * cj + si * sj
    sd = si * cj - ci * sj
    h = 0.5 * (1.0 + np.abs(cd) + np.abs(sd))
    gap = maxproj - h
    return np.min(gap, axis=1)


def build_layout(n, H, P, Q, theta, sx, sy, ox, oy, mode):
    stat = phase_stats("structural_build")
    stat["calls"] += 1
    H = float(H)
    if H <= 0.1:
        return None
    m = int(P) * int(Q)
    if m > n:
        return None
    if m > 0:
        patch = patch_layout(int(P), int(Q), float(theta), float(sx), float(sy))
        h = half_extent(float(theta))
        if (
            np.any(np.abs(patch[:, 0]) + h > H + 1e-9)
            or np.any(np.abs(patch[:, 1]) + h > H + 1e-9)
        ):
            return None
    else:
        patch = np.zeros((0, 3), dtype=float)

    need = n - m
    if need < 0:
        return None

    xlo = -H + 0.5
    xhi = H - 0.5
    if xhi < xlo - 1e-12:
        return None
    imin = int(math.ceil((xlo - float(ox)) - 1e-12))
    imax = int(math.floor((xhi - float(ox)) + 1e-12))
    jmin = int(math.ceil((xlo - float(oy)) - 1e-12))
    jmax = int(math.floor((xhi - float(oy)) + 1e-12))
    if imin > imax or jmin > jmax:
        return None

    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ax = X.ravel()
    ay = Y.ravel()

    if len(patch) and len(ax):
        min_gap = candidate_patch_min_gap(
            ax, ay, np.zeros(len(ax), dtype=float), patch
        )
        keep = min_gap >= -1e-7
        ax = ax[keep]
        ay = ay[keep]

    if need > 0:
        if len(ax) < need:
            return None
        if mode == 0:
            score = np.abs(ax - ay)
        elif mode == 1:
            score = ax * ax + ay * ay
        elif mode == 2:
            score = np.maximum(np.abs(ax), np.abs(ay)) + 0.02 * np.abs(ax - ay)
        elif mode == 3:
            score = ax * ax + ay * ay + 0.35 * np.abs(ax - ay)
        elif mode == 4:
            score = -np.maximum(np.abs(ax), np.abs(ay))
        else:
            score = np.abs(ax - ay)
        order = np.argsort(score)[::-1][:need]
        axis = np.column_stack([ax[order], ay[order], np.zeros(need, dtype=float)])
    else:
        axis = np.zeros((0, 3), dtype=float)

    if len(patch) and len(axis):
        arr = np.vstack([patch, axis])
    elif len(patch):
        arr = patch.copy()
    else:
        arr = axis.copy()

    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    arr = center_layout(wrap_angles(arr))
    stat["valid"] += 1
    return arr


def eval_template(n, P, Q, theta, sx, sy, ox, oy, mode, deadline):
    if time.time() > deadline:
        return None, None
    ph = phase_stats("structural_binary")
    ph["calls"] += 1
    started = time.time()

    if P * Q > n:
        ph["seconds"] += time.time() - started
        return None, None

    if P * Q > 0:
        patch = patch_layout(P, Q, theta, sx, sy)
        h = half_extent(theta)
        min_h = float(max(
            np.max(np.abs(patch[:, 0]) + h),
            np.max(np.abs(patch[:, 1]) + h),
        ))
    else:
        min_h = 0.5

    lo = max(0.5 * math.sqrt(n), min_h)
    hi = max(
        lo + 1.0,
        min_h + 1.0,
        0.5 * (math.ceil(math.sqrt(n)) + 2.5),
    )

    arr_hi = build_layout(n, hi, P, Q, theta, sx, sy, ox, oy, mode)
    tries = 0
    while arr_hi is None and tries < 4:
        hi *= 1.18
        tries += 1
        arr_hi = build_layout(n, hi, P, Q, theta, sx, sy, ox, oy, mode)
    if arr_hi is None:
        ph["seconds"] += time.time() - started
        return None, None

    best_arr = arr_hi
    best_side = layout_side(arr_hi)

    for _ in range(11):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        arr = build_layout(n, mid, P, Q, theta, sx, sy, ox, oy, mode)
        if arr is not None:
            hi = mid
            best_arr = arr
            best_side = layout_side(arr)
        else:
            lo = mid

    arr = build_layout(n, hi, P, Q, theta, sx, sy, ox, oy, mode)
    if arr is not None:
        side = layout_side(arr)
        if side <= best_side + 1e-12:
            best_arr = arr
            best_side = side

    ph["valid"] += 1
    ph["seconds"] += time.time() - started
    return best_arr, best_side


def make_templates(n, rng):
    if n <= 1:
        return []

    max_grid_side = math.ceil(math.sqrt(n)) + 2.0
    max_h_allow = 0.5 * max_grid_side + 0.8

    thetas = [
        math.pi / 4.0,
        -math.pi / 4.0,
        0.424,
        -0.424,
        math.pi / 6.0,
        -math.pi / 6.0,
    ]
    if n <= 90:
        thetas += [0.2, -0.2, 0.7, -0.7, math.pi / 3.0, -math.pi / 3.0]

    mvals = set([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18,
                 20, 23, 26, 30, 34, 38, 42, 46, 50])
    for f in (0.04, 0.08, 0.12, 0.15, 0.17, 0.20, 0.25, 0.30):
        m = int(round(float(f) * n))
        if 1 <= m <= n - 1:
            mvals.add(m)

    pairs = set()
    pairs.add((0, 0))
    for m in mvals:
        if 1 <= m <= n - 1:
            pairs.add((1, int(m)))
            pairs.add((int(m), 1))

    max_small = min(8, n - 1)
    for p in range(2, max_small + 1):
        for q in range(2, max_small + 1):
            if p * q <= n - 1:
                pairs.add((p, q))

    for m in mvals:
        if m <= 1:
            continue
        for p in (2, 3, 4, 5, 6):
            q = int(round(float(m) / float(p)))
            if q >= 1 and p * q <= n - 1:
                pairs.add((p, q))
                pairs.add((q, p))

    offsets = [
        (0.0, 0.0),
        (0.5, 0.5),
        (0.25, 0.25),
        (0.125, 0.125),
        (0.375, 0.375),
        (0.5, 0.0),
        (0.0, 0.5),
    ]
    modes = [0, 2, 3]
    shifts = [(0.0, 0.0)]
    if n <= 90:
        shifts += [(0.25, 0.25), (-0.25, -0.25)]

    templates = []
    for ox, oy in offsets:
        for mode in modes:
            templates.append((0, 0, 0.0, 0.0, 0.0, ox, oy, mode, 0.5))

    seen = set()
    for p, q in pairs:
        m = p * q
        if m == 0 or m >= n:
            continue
        for theta in thetas:
            h = half_extent(theta)
            for sx, sy in shifts:
                patch = patch_layout(p, q, theta, sx, sy)
                min_h = float(max(
                    np.max(np.abs(patch[:, 0]) + h),
                    np.max(np.abs(patch[:, 1]) + h),
                ))
                if min_h > max_h_allow:
                    continue
                for ox, oy in offsets:
                    for mode in modes:
                        key = (
                            p, q, round(theta, 6), round(sx, 3), round(sy, 3),
                            round(ox, 3), round(oy, 3), mode
                        )
                        if key in seen:
                            continue
                        seen.add(key)
                        templates.append(
                            (p, q, theta, sx, sy, ox, oy, mode, min_h)
                        )

    def priority(t):
        p, q, theta, sx, sy, ox, oy, mode, min_h = t
        m = p * q
        if m == 0:
            return -10.0
        frac = float(m) / float(max(1, n))
        base = 0.5 * math.sqrt(n)
        return (
            abs(frac - 0.155) * 3.2
            + 0.22 * max(0.0, min_h - base)
            + 0.03 * mode
            + 0.4 * abs(sx)
            + 0.4 * abs(sy)
            + 0.02 * (p + q)
        )

    templates.sort(key=priority)
    return [(p, q, th, sx, sy, ox, oy, md)
            for (p, q, th, sx, sy, ox, oy, md, _min_h) in templates]


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0:3 * n:3]
    y = z[1:3 * n:3]
    th = z[2:3 * n:3]
    c = np.cos(th)
    s = np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    dh = 0.5 * (-np.sign(c) * s + np.sign(s) * c)

    half_l = 0.5 * float(L)
    v1 = np.maximum(0.0, h + x - half_l)
    v2 = np.maximum(0.0, h - x - half_l)
    v3 = np.maximum(0.0, h + y - half_l)
    v4 = np.maximum(0.0, h - y - half_l)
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


def penalty_refine(seed, target, n, deadline, max_iter=16):
    ph = phase_stats("penalty_refine")
    ph["calls"] += 1
    started = time.time()

    if time.time() > deadline:
        ph["seconds"] += time.time() - started
        return None
    try:
        a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    except Exception:
        ph["seconds"] += time.time() - started
        return None
    if a.shape != (n, 3) or not np.all(np.isfinite(a)):
        ph["seconds"] += time.time() - started
        return None

    target = float(target)
    if target < 1.0 or n <= 0:
        ph["seconds"] += time.time() - started
        return None

    cur = layout_side(a)
    if cur > target + 1e-14 and cur > 1e-15:
        a[:, :2] *= target / cur
        a = center_layout(wrap_angles(a))

    h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    if np.any(h > 0.5 * target + 1e-9):
        ph["seconds"] += time.time() - started
        return None

    first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n, dtype=float)
    z[0:3 * n:3] = a[:, 0]
    z[1:3 * n:3] = a[:, 1]
    z[2:3 * n:3] = a[:, 2]

    lb = np.full(3 * n, -0.5 * target)
    ub = np.full(3 * n, 0.5 * target)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))

    for rho in (30.0, 300.0, 3000.0):
        if time.time() > deadline:
            ph["seconds"] += time.time() - started
            return None
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, target),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": int(max_iter),
                    "maxfun": 3 * int(max_iter),
                    "ftol": 1e-11,
                    "gtol": 1e-7,
                },
            )
            z = res.x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            ph["seconds"] += time.time() - started
            return None

    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0:3 * n:3]
    new[:, 1] = z[1:3 * n:3]
    new[:, 2] = z[2:3 * n:3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        ph["seconds"] += time.time() - started
        return None
    if max_overlap_layout(new) > 5e-7:
        ph["seconds"] += time.time() - started
        return None
    if layout_side(new) > target + 7e-4:
        ph["seconds"] += time.time() - started
        return None
    ph["valid"] += 1
    ph["seconds"] += time.time() - started
    return new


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
    old = cache.get(key)

    new_arr = None
    new_side = float("inf")
    if layout is not None:
        res = certify_candidate(nv, layout)
        if res is not None:
            new_arr, new_side, _ = res

    if new_arr is None:
        g = center_layout(grid_layout(nv))
        res = certify_candidate(nv, g)
        if res is not None:
            new_arr, new_side, _ = res
        else:
            new_arr = g
            new_side = layout_side(g)

    chosen_arr = None
    chosen_side = float("inf")
    if isinstance(old, list):
        old_res = certify_candidate(nv, old)
        if old_res is not None:
            chosen_arr, chosen_side, _ = old_res

    if new_arr is not None and new_side < chosen_side - 1e-12:
        chosen_arr = new_arr
        chosen_side = new_side

    if chosen_arr is None:
        chosen_arr = center_layout(grid_layout(nv))
        chosen_side = layout_side(chosen_arr)

    out_val = center_layout(chosen_arr).tolist()
    cache[key] = out_val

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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        arr, side, _ = res
        if side < best_side - 1e-12:
            best_layout, best_side = arr, side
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
            write_state(n, best_layout, cache)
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

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 260 else 36,
                fine=16 if n <= 260 else 8,
            )
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    templates = make_templates(n, rng)

    struct_deadline = min(
        PROCESS_START + 4.85,
        time.time() + max(1.5, 0.54 * WALL_BUDGET),
    )
    diverse = []
    max_templates = 240 if n <= 120 else 180
    count = 0
    for tpl in templates:
        if time.time() > struct_deadline or time_left() < 2.6:
            break
        if count >= max_templates:
            break
        p, q, theta, sx, sy, ox, oy, mode = tpl
        arr, side = eval_template(
            n, p, q, theta, sx, sy, ox, oy, mode, struct_deadline
        )
        count += 1
        if arr is None:
            continue
        if len(diverse) < 14:
            diverse.append(arr.copy())
        accept(arr)

    local_deadline = min(
        PROCESS_START + WALL_BUDGET - 0.45,
        time.time() + max(1.0, 0.33 * WALL_BUDGET),
    )
    low = math.sqrt(n)
    attempt = 0
    max_attempts = 12 if n <= 120 else 8
    fracs = [0.035, 0.07, 0.12, 0.19, 0.28, 0.38, 0.50, 0.64]
    while time.time() < local_deadline and time_left() > 0.8 and attempt < max_attempts:
        attempt += 1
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

        stop_at = min(local_deadline, time.time() + 0.95)
        cand = penalty_refine(
            base,
            target,
            n,
            stop_at,
            max_iter=16 if n <= 90 else 12,
        )
        if cand is not None and layout_side(cand) < best_side - 1e-10:
            accept(cand)

    try:
        if time_left() > 0.45:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 56,
                fine=24 if n <= 220 else 12,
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
