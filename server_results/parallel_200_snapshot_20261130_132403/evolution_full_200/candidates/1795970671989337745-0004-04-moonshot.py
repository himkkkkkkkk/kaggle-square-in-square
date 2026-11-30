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
WALL_BUDGET = 5.55
HARD_BUDGET = 7.25
NEW_PHASE_END = PROCESS_START + max(1.95, 0.35 * WALL_BUDGET)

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
    if len(STATS["exceptions"]) < 64:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


def tracked(name):
    def deco(function):
        def wrapper(*args, **kwargs):
            st = phase_stats(name)
            st["calls"] += 1
            started = time.time()
            try:
                result = function(*args, **kwargs)
                if result is not None:
                    st["valid"] += 1
                return result
            except Exception as error:
                record_exception(name, error)
                raise
            finally:
                st["seconds"] += time.time() - started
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
        x = a[:, 0].copy()
        y = a[:, 1].copy()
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


@tracked("best_global_rotation")
def best_global_rotation(layout, coarse=64, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    imin = int(np.argmin(sides))
    minima = [
        i for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[imin])
    best_val = float(sides[imin])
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
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val = s_test
                best_angle = a_test
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val = s_test
            best_angle = float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


@tracked("row_stagger_seed")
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
        perm = rng.permutation(H)
        order = [order[int(i)] for i in perm]
    else:
        order = sorted(range(H),
                       key=lambda i: (abs(i - (H - 1) / 2.0), i),
                       reverse=True)
    for i in order[:rem]:
        counts[int(i)] += 1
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


@tracked("supergrid_seed")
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
        def edge_score(ij):
            i, j = ij
            edge = min(i, j, k - 1 - i, k - 1 - j)
            return (edge, -(i + j), rng.random())
        order = sorted(cells, key=edge_score)
    elif variant % 4 == 2:
        def corner_score(ij):
            i, j = ij
            c = min(i + j, (k - 1 - i) + j,
                    i + (k - 1 - j), (k - 1 - i) + (k - 1 - j))
            return (c, rng.random())
        order = sorted(cells, key=corner_score)
    else:
        perm = rng.permutation(len(cells))
        order = [cells[int(i)] for i in perm]
    holes = set(order[:min(q, len(order))])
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


@tracked("diamond_corner_seed")
def diamond_corner_seed(n, s, rng, mode=0):
    if s < 1 or n <= 0:
        return None
    root2 = math.sqrt(2.0)
    L = s * (1.0 + 1.0 / root2)
    half = 0.5 * L
    hc = 0.5 * (s - 1)

    core = []
    for a in range(s):
        u = -hc + a
        for b in range(s):
            v = -hc + b
            x = (u - v) / root2
            y = (u + v) / root2
            core.append((x, y, math.pi / 4.0, u * u + v * v, a, b))

    corners = []
    corner_signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0))
    for cid, (sx, sy) in enumerate(corner_signs):
        for i in range(s - 1):
            for j in range(s - 1):
                if i + j <= s - 2:
                    x = sx * (half - 0.5 - i)
                    y = sy * (half - 0.5 - j)
                    corners.append((x, y, 0.0, cid, i, j, i + j))

    cap = len(core) + len(corners)
    if n > cap:
        return None

    if n <= len(core):
        if mode % 4 == 0:
            order = sorted(range(len(core)), key=lambda k: core[k][3])
        elif mode % 4 == 1:
            order = sorted(range(len(core)), key=lambda k: -core[k][3])
        elif mode % 4 == 2:
            order = sorted(range(len(core)),
                           key=lambda k: (core[k][3], rng.random()))
        else:
            order = sorted(range(len(core)),
                           key=lambda k: (core[k][4] + core[k][5],
                                          rng.random()))
        chosen = order[:n]
        pts = [(core[k][0], core[k][1], core[k][2]) for k in chosen]
    else:
        need = n - len(core)
        if mode % 6 == 0:
            order = sorted(
                range(len(corners)),
                key=lambda k: (corners[k][6], corners[k][3], rng.random()),
            )
        elif mode % 6 == 1:
            order = sorted(
                range(len(corners)),
                key=lambda k: (-corners[k][6], corners[k][3], rng.random()),
            )
        elif mode % 6 == 2:
            order = sorted(
                range(len(corners)),
                key=lambda k: (corners[k][3], -corners[k][6], rng.random()),
            )
        elif mode % 6 == 3:
            order = sorted(
                range(len(corners)),
                key=lambda k: (corners[k][3], corners[k][6], rng.random()),
            )
        elif mode % 6 == 4:
            order = sorted(
                range(len(corners)),
                key=lambda k: (rng.random() - 0.0015 * corners[k][6],),
            )
        else:
            order = sorted(
                range(len(corners)),
                key=lambda k: (rng.random() + 0.0015 * corners[k][6],),
            )
        chosen = order[:need]
        pts = [(core[k][0], core[k][1], core[k][2])
               for k in range(len(core))]
        for k in chosen:
            pts.append((corners[k][0], corners[k][1], corners[k][2]))

    arr = np.array(pts, dtype=float)
    return center_layout(wrap_angles(arr))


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
        record_exception("certify_normalize", error)
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n
            or not np.all(np.isfinite(arr))):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:
        record_exception("evaluate_layout", error)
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


@tracked("lb_shrink_iter")
def lb_shrink_iter(a, n, rng, target_L, max_iter=42, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    if time_left() < 0.22:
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

    rem = (stop_at - time.time()) if stop_at is not None else time_left()
    if rem <= 0.03:
        return None
    n_outer = min(int(max_iter), max(5, int(rem * 42.0)))
    for rho in (45.0, 450.0, 4500.0):
        if time_left() < 0.16:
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
        except Exception as error:
            record_exception("lb_minimize", error)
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


@tracked("shrink_relax")
def shrink_relax(base, target, rng, max_iter=70, heat=0.0, stop_at=None):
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
    n = len(a)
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
            k = max(1, min(n // 20, n))
            idx = rng.choice(n, size=k, replace=False)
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
            disp[:, d] = (np.bincount(f1, weights=0.5 * delta * v[:, d],
                                      minlength=len(a))
                          - np.bincount(f2, weights=0.5 * delta * v[:, d],
                                        minlength=len(a)))
        deg = (np.bincount(f1, minlength=len(a))
               + np.bincount(f2, minlength=len(a)))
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


def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception as error:
        record_exception("load_incumbents", error)
    return {}


def dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception as error:
        record_exception("json_dumps", error)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception as error:
        record_exception("json_write", error)
        try:
            path.write_text(text)
        except Exception as error2:
            record_exception("json_write_fallback", error2)


def write_state(nv, layout, cache):
    key = str(nv)
    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_normalize", error)

    res = certify_candidate(nv, arr) if arr is not None else None
    old = cache.get(key)
    old_res = certify_candidate(nv, old) if old is not None else None

    changed = False
    if res is not None:
        new_arr, new_side, _ = res
        if old_res is not None and old_res[1] <= new_side + 1e-12:
            final_arr = old_res[0]
        else:
            final_arr = new_arr
            cache[key] = center_layout(final_arr).tolist()
            changed = True
    elif old_res is not None:
        final_arr = old_res[0]
    else:
        fallback = center_layout(grid_layout(nv))
        f_res = certify_candidate(nv, fallback)
        if f_res is not None:
            final_arr = f_res[0]
        else:
            final_arr = fallback
        cache[key] = center_layout(final_arr).tolist()
        changed = True

    if changed:
        dump_json(INCUMBENTS, cache)

    out_val = center_layout(final_arr).tolist()
    dump_json(RESULT, {key: out_val})

    STATS["n"] = nv
    STATS["seed"] = int(os.environ.get("SEARCH_SEED", "0"))
    STATS["cold_start"] = os.environ.get("SEARCH_COLD_START") == "1"
    STATS["elapsed"] = time.time() - PROCESS_START
    STATS["final_best_side"] = float(layout_side(final_arr))
    dump_json(STATS_PATH, STATS)


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cache = load_incumbents()
    cold = os.environ.get("SEARCH_COLD_START") == "1"

    best_layout = None
    best_side = float("inf")

    if not cold and key in cache:
        cached_res = certify_candidate(n, cache[key])
        if cached_res is not None:
            best_layout, best_side = cached_res[0], cached_res[1]

    if n <= 1:
        final = center_layout(grid_layout(n))
        g_res = certify_candidate(n, final)
        if g_res is not None:
            final = g_res[0]
        write_state(n, final, cache)
        return

    if best_layout is None:
        fallback = center_layout(grid_layout(n))
        f_res = certify_candidate(n, fallback)
        if f_res is not None:
            best_layout, best_side = f_res[0], f_res[1]
        else:
            best_layout, best_side = fallback, layout_side(fallback)

    alarm_set = False

    def watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_timer", error)
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if (arr.ndim == 2 and arr.shape == (n, 3)
                    and np.all(np.isfinite(arr))):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            dump_json(INCUMBENTS, cache)
            dump_json(RESULT, {key: val})
            STATS["n"] = n
            STATS["seed"] = int(os.environ.get("SEARCH_SEED", "0"))
            STATS["cold_start"] = cold
            STATS["elapsed"] = time.time() - PROCESS_START
            STATS["final_best_side"] = float(layout_side(np.asarray(val)))
            dump_json(STATS_PATH, STATS)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:
        record_exception("alarm_setup", error)
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
        phase_stats("accept")["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("accept_normalize", error)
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
            best_layout = res[0]
            best_side = res[1]
            STATS["accepted_improvements"] += 1
            phase_stats("accept")["valid"] += 1
            phase_stats("accept")["accepted"] += 1
            return True
        return False

    elite = []

    def add_elite(arr):
        if arr is None:
            return None
        try:
            arr = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
        except Exception as error:
            record_exception("add_elite", error)
            return None
        if (arr.ndim != 2 or arr.shape != (n, 3)
                or not np.all(np.isfinite(arr))):
            return None
        if not is_overlap_free(arr, tol=1e-6):
            return None
        STATS["valid_seeds"] += 1
        side = layout_side(arr)
        elite.append((side, arr))
        elite.sort(key=lambda item: item[0])
        if len(elite) > 22:
            elite.pop()
        return arr

    s_cap = 1
    while s_cap * (3 * s_cap - 2) < n:
        s_cap += 1

    add_elite(grid_layout(n))
    for variant in range(5):
        add_elite(row_stagger_seed(n, rng, variant))
    for variant in range(4):
        add_elite(supergrid_seed(n, rng, variant))

    for s in range(max(1, s_cap - 2), s_cap + 2):
        for mode in range(8):
            add_elite(diamond_corner_seed(n, s, rng, mode))

    for _, arr in elite[:5]:
        accept(arr)

    while time.time() < NEW_PHASE_END and time_left() > 0.55:
        if elite:
            pick = int(rng.integers(0, min(len(elite), 8)))
            base = elite[pick][1]
            rot = best_global_rotation(
                base,
                coarse=44 if n <= 120 else 28,
                fine=12 if n <= 120 else 8,
            )
            add_elite(rot)
            accept(rot)
        s_choices = [max(1, s_cap - 1), s_cap, s_cap + 1]
        s = int(s_choices[int(rng.integers(0, len(s_choices)))])
        mode = int(rng.integers(0, 32))
        cand = diamond_corner_seed(n, s, rng, mode)
        add_elite(cand)
        if cand is not None and elite:
            if layout_side(cand) <= elite[0][0] + 1e-9:
                accept(cand)

    for _, arr in elite[:3]:
        accept(arr)

    low = math.sqrt(n) * 1.0001
    fracs = [0.025, 0.05, 0.085, 0.13, 0.20, 0.30, 0.42, 0.56, 0.72, 0.88]
    if n <= 60:
        max_attempts = 13
    elif n <= 120:
        max_attempts = 9
    elif n <= 170:
        max_attempts = 5
    else:
        max_attempts = 3

    attempt = 0
    while time_left() > 0.55 and attempt < max_attempts:
        attempt += 1
        if elite and attempt % 3 == 0:
            base = elite[int(attempt % min(len(elite), 8))][1]
        else:
            base = best_layout
        if base is None:
            continue
        base_side = layout_side(base)
        gap = max(0.0, base_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-10:
            target = base_side - gap * frac
        else:
            target = base_side * 0.9995
        if target <= low:
            target = low + 1e-7
        if target >= base_side - 1e-10:
            target = base_side * 0.9995

        stop_at = time.time() + max(0.18, min(0.65, time_left() * 0.34))
        if attempt % 2 == 0 or n > 150:
            cand = shrink_relax(
                base, target, rng,
                max_iter=72 if n <= 80 else (46 if n <= 150 else 30),
                heat=0.006 if (attempt % 3 == 0) else 0.0,
                stop_at=stop_at,
            )
        else:
            cand = lb_shrink_iter(
                base, n, rng, target,
                max_iter=34 if n <= 80 else (24 if n <= 150 else 16),
                stop_at=stop_at,
            )
        if cand is not None and is_overlap_free(cand, tol=5e-7):
            if accept(cand):
                if time_left() > 0.55:
                    rot = best_global_rotation(
                        best_layout,
                        coarse=34 if n <= 120 else 24,
                        fine=8,
                    )
                    if rot is not None:
                        accept(rot)
        if time_left() < 0.45:
            break

    if best_layout is not None and time_left() > 0.20:
        rot = best_global_rotation(
            best_layout,
            coarse=96 if n <= 120 else (56 if n <= 180 else 36),
            fine=24 if n <= 120 else (12 if n <= 180 else 8),
        )
        if rot is not None:
            accept(rot)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("alarm_clear", error)

    final = best_layout
    res = certify_candidate(n, final) if final is not None else None
    if res is None:
        res = certify_candidate(n, center_layout(grid_layout(n)))
    if res is not None:
        final = res[0]
    else:
        final = center_layout(grid_layout(n))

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
