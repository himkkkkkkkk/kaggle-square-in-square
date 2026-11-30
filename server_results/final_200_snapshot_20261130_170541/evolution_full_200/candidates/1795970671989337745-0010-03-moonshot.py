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
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 7.9
HARD_BUDGET = 9.3
PAIR_CACHE = {}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 50:
        STATS["exceptions"].append({
            "phase": phase,
            "type": type(error).__name__,
            "message": str(error)[:240],
        })


def phase_stat(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def bump(name, calls=0, valid=0, accepted=0, seconds=0.0):
    st = phase_stat(name)
    st["calls"] += int(calls)
    st["valid"] += int(valid)
    st["accepted"] += int(accepted)
    st["seconds"] += float(seconds)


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


def best_global_rotation(layout, coarse=48, fine=14):
    started = time.time()
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        bump("global_rotation", calls=1, seconds=time.time() - started)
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
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 36},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("global_rotation_fine", error)
            a_ref, s_ref = a0, float(sides[idx])
        if s_ref < best_val - 1e-13:
            best_val, best_angle = s_ref, a_ref
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(5, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    bump("global_rotation", calls=1, valid=1, seconds=time.time() - started)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
    return center_layout(arr)


def all_pairs(n):
    if n not in PAIR_CACHE:
        PAIR_CACHE[n] = np.triu_indices(n, 1)
    return PAIR_CACHE[n]


def sep_details(a, first, second):
    P = len(first)
    if P == 0:
        return (
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4, 2), dtype=float),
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
    return sep, axes, dot_d


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    first, second = all_pairs(n)
    sep, _, _ = sep_details(a, first, second)
    if sep.size == 0:
        return -1.0
    max_sep = np.max(sep, axis=1)
    return float(np.max(np.maximum(0.0, -max_sep)))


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


def axis_rot_sep(axis_xy, rots):
    if len(axis_xy) == 0 or len(rots) == 0:
        return np.zeros((len(axis_xy), len(rots)), dtype=float)
    dx = axis_xy[:, 0:1] - rots[None, :, 0]
    dy = axis_xy[:, 1:2] - rots[None, :, 1]
    c = np.cos(rots[:, 2])[None, :]
    s = np.sin(rots[:, 2])[None, :]
    h = 0.5 * (np.abs(c) + np.abs(s))
    sep1 = np.abs(dx) - (0.5 + h)
    sep2 = np.abs(dy) - (0.5 + h)
    sep3 = np.abs(dx * c + dy * s) - (h + 0.5)
    sep4 = np.abs(-dx * s + dy * c) - (h + 0.5)
    return np.maximum(np.maximum(sep1, sep2), np.maximum(sep3, sep4))


def axis_grid(H, ox, oy):
    if H < 0.5 - 1e-12:
        return np.zeros((0, 2), dtype=float)
    xmin = -H + 0.5 + float(ox)
    xmax = H - 0.5
    ymin = -H + 0.5 + float(oy)
    ymax = H - 0.5
    if xmin > xmax + 1e-10 or ymin > ymax + 1e-10:
        return np.zeros((0, 2), dtype=float)
    nx = int(math.floor((xmax - xmin) + 1e-9)) + 1
    ny = int(math.floor((ymax - ymin) + 1e-9)) + 1
    if nx <= 0 or ny <= 0:
        return np.zeros((0, 2), dtype=float)
    xs = xmin + np.arange(nx, dtype=float)
    ys = ymin + np.arange(ny, dtype=float)
    xs = xs[xs <= xmax + 1e-10]
    ys = ys[ys <= ymax + 1e-10]
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 2), dtype=float)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel()])


def lattice_relative(theta, P, Q, spacing=1.0 + 2e-6):
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    p = np.arange(int(P), dtype=float)[:, None]
    q = np.arange(int(Q), dtype=float)[None, :]
    cx = (p * ux + q * vx) * spacing
    cy = (p * uy + q * vy) * spacing
    return np.column_stack([cx.ravel(), cy.ravel()])


def eval_lattice(n, rel, theta, H, offsets, build=False):
    R = len(rel)
    if R > n:
        return -1, None
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H < h - 1e-12:
        return -1, None
    mincx = float(np.min(rel[:, 0]))
    maxcx = float(np.max(rel[:, 0]))
    mincy = float(np.min(rel[:, 1]))
    maxcy = float(np.max(rel[:, 1]))
    lo_x = -H + h - mincx
    hi_x = H - h - maxcx
    lo_y = -H + h - mincy
    hi_y = H - h - maxcy
    if lo_x > hi_x + 1e-11 or lo_y > hi_y + 1e-11:
        return -1, None

    def options(lo, hi, mid):
        vals = [lo, hi, mid]
        out = []
        for v in vals:
            vv = min(max(float(v), lo), hi)
            if not out or abs(vv - out[-1]) > 1e-10:
                out.append(vv)
        return out

    tx_opts = options(lo_x, hi_x, -0.5 * (mincx + maxcx))
    ty_opts = options(lo_y, hi_y, -0.5 * (mincy + maxcy))

    best_total = -1
    best_info = None
    for tx in tx_opts:
        for ty in ty_opts:
            rots = np.column_stack([
                rel[:, 0] + tx,
                rel[:, 1] + ty,
                np.full(R, theta, dtype=float),
            ])
            for ox, oy in offsets:
                A = axis_grid(H, ox, oy)
                if R > 0 and len(A) > 0:
                    sep = axis_rot_sep(A, rots)
                    keep = np.min(sep, axis=1) >= -1e-7
                    Av = A[keep]
                else:
                    Av = A
                total = R + len(Av)
                if total > best_total:
                    best_total = total
                    if build:
                        best_info = (Av, rots)
                if not build and total >= n:
                    return total, None
    if build and best_total >= n:
        return best_total, best_info
    return best_total, None


def select_axis(avail, need, H, mode):
    if need <= 0:
        return np.zeros((0, 2), dtype=float)
    if len(avail) < need:
        return None
    if mode == 0:
        score = -np.maximum(np.abs(avail[:, 0]), np.abs(avail[:, 1]))
    elif mode == 1:
        score = avail[:, 1] * 100.0 + avail[:, 0]
    else:
        score = avail[:, 0] * avail[:, 0] + avail[:, 1] * avail[:, 1]
    order = np.argsort(score)[:need]
    return avail[order]


def lattice_template_candidates(n, theta, P, Q, deadline):
    R = int(P) * int(Q)
    if R <= 0 or R > n:
        return []
    rel = lattice_relative(theta, P, Q)
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    mincx, maxcx = float(np.min(rel[:, 0])), float(np.max(rel[:, 0]))
    mincy, maxcy = float(np.min(rel[:, 1])), float(np.max(rel[:, 1]))
    Hmin = max(0.5 * (maxcx - mincx) + h, 0.5 * (maxcy - mincy) + h)
    offsets = ((0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5))

    if R == n:
        tx = -0.5 * (mincx + maxcx)
        ty = -0.5 * (mincy + maxcy)
        rots = np.column_stack([
            rel[:, 0] + tx,
            rel[:, 1] + ty,
            np.full(R, theta, dtype=float),
        ])
        return [center_layout(wrap_angles(rots))]

    need = n - R
    low = max(0.5 * math.sqrt(max(1, n)) * 0.88, Hmin * 0.999)
    high = 0.5 * (math.ceil(math.sqrt(n)) + 2.8)
    if high < low + 0.25:
        high = low + 1.2
    bestH = None
    for _ in range(11):
        if time.time() > deadline:
            break
        mid = 0.5 * (low + high)
        cnt, _ = eval_lattice(n, rel, theta, mid, offsets, build=False)
        if cnt >= n:
            bestH = mid
            high = mid
        else:
            low = mid
    if bestH is None:
        bestH = high
    info = None
    for Htry in (bestH, high, bestH * 1.015, bestH * 1.04):
        if time.time() > deadline:
            break
        cnt, info0 = eval_lattice(n, rel, theta, float(Htry), offsets, build=True)
        if info0 is not None:
            info = info0
            Huse = float(Htry)
            break
    if info is None:
        return []
    Av, rots = info
    out = []
    for mode in (0, 1, 2):
        ax2 = select_axis(Av, need, Huse, mode)
        if ax2 is None:
            continue
        if len(ax2):
            axis = np.column_stack([ax2, np.zeros(len(ax2), dtype=float)])
            arr = np.vstack([rots, axis])
        else:
            arr = rots.copy()
        if len(arr) == n:
            out.append(center_layout(wrap_angles(arr)))
    return out


def make_templates(n, rng):
    seen = set()
    templates = []

    def add(th, P, Q):
        P = int(P)
        Q = int(Q)
        if P < 1 or Q < 1 or P * Q > n:
            return
        key = (round(float(th), 6), P, Q)
        if key in seen:
            return
        seen.add(key)
        templates.append((float(th), P, Q))

    strip_angles = [math.pi / 4.0, -math.pi / 4.0, 1.11351, -1.11351,
                    0.61548, -0.61548]
    for th in strip_angles:
        for P in range(2, min(n, 18) + 1):
            add(th, P, 1)

    block_angles = [math.pi / 4.0, -math.pi / 4.0, 1.11351, -1.11351,
                    0.9550, -0.9550, 0.46365, -0.46365]
    for th in block_angles:
        for Q in range(2, 7):
            maxP = min(10, n // Q)
            for P in range(2, maxP + 1):
                add(th, P, Q)

    for _ in range(160):
        th = float(rng.uniform(-math.pi / 2.0, math.pi / 2.0))
        Q = int(rng.integers(1, 9))
        if Q > n:
            continue
        maxP = min(n // Q, 18)
        if maxP < 1:
            continue
        P = int(rng.integers(1, maxP + 1))
        add(th, P, Q)
    return templates


def random_template(n, rng):
    th = float(rng.uniform(-math.pi / 2.0, math.pi / 2.0))
    Q = int(rng.integers(1, 9))
    Q = max(1, min(Q, n))
    maxP = max(1, min(n // Q, 18))
    P = int(rng.integers(1, maxP + 1))
    return th, P, Q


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


def shrink_relax(base, target, rng, max_iter=80, heat=0.0, stop_at=None):
    started = time.time()
    a = center_layout(np.asarray(base, dtype=float))
    n = len(a)
    if n <= 0 or target <= 0.0:
        bump("shrink_relax", calls=1, seconds=time.time() - started)
        return None
    cur = layout_side(a)
    if cur <= 1e-15:
        bump("shrink_relax", calls=1, seconds=time.time() - started)
        return None
    if target < cur - 1e-13:
        a[:, :2] *= target / cur
        a = center_layout(a)
    first, second = all_pairs(n)

    for it in range(int(max_iter)):
        if time_left() < 0.25 or (stop_at is not None and time.time() > stop_at):
            break
        a = clamp_to_square(a, target)
        if a is None:
            bump("shrink_relax", calls=1, seconds=time.time() - started)
            return None
        if heat > 0.0 and it % 5 == 0:
            k = max(1, min(n // 18 + 1, n))
            idx = rng.choice(n, size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max(1, max_iter)))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)
        if len(first):
            sep, axes, dot_d = sep_details(a, first, second)
            kaxis = np.argmax(sep, axis=1)
            max_sep = sep[np.arange(len(first)), kaxis]
            ov = max_sep < -1e-9
            if np.any(ov):
                ids = np.nonzero(ov)[0]
                axis = axes[ids, kaxis[ids]]
                dot = dot_d[ids, kaxis[ids]]
                sgn = np.where(dot >= 0.0, 1.0, -1.0)
                v = axis * sgn[:, None]
                delta = np.minimum(-max_sep[ids], 0.65)
                f1 = first[ids]
                f2 = second[ids]
                disp = np.zeros((n, 2), dtype=float)
                for d in range(2):
                    vals = 0.5 * delta * v[:, d]
                    disp[:, d] = (
                        np.bincount(f1, weights=vals, minlength=n)
                        - np.bincount(f2, weights=vals, minlength=n)
                    )
                deg = np.bincount(f1, minlength=n) + np.bincount(f2, minlength=n)
                disp /= np.maximum(deg, 1)[:, None]
                step = 0.62 + 0.20 * rng.random()
                a[:, :2] += step * disp
            elif max_overlap_layout(a) <= 1e-7:
                bump("shrink_relax", calls=1, valid=1,
                     seconds=time.time() - started)
                return center_layout(wrap_angles(a))
        elif max_overlap_layout(a) <= 1e-7:
            bump("shrink_relax", calls=1, valid=1,
                 seconds=time.time() - started)
            return center_layout(wrap_angles(a))
        if it % 18 == 0:
            a[:, 0] += rng.normal(0.0, 0.0012, size=n)
            a[:, 1] += rng.normal(0.0, 0.0012, size=n)

    a = clamp_to_square(a, target)
    if a is not None and max_overlap_layout(a) <= 1e-7:
        bump("shrink_relax", calls=1, valid=1, seconds=time.time() - started)
        return center_layout(wrap_angles(a))
    bump("shrink_relax", calls=1, seconds=time.time() - started)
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
        k2 = max(1, min(n, max(1, int(0.05 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, 0.035 * strength, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, 0.035 * strength, size=len(idx2))
    return wrap_angles(center_layout(a))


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

        dui = np.stack([np.ones(P), np.zeros(P), cij, sij], axis=1)
        dvi = np.stack([np.zeros(P), np.ones(P), -sij, cij], axis=1)
        duj = np.stack([cij, -sij, np.ones(P), np.zeros(P)], axis=1)
        dvj = np.stack([sij, cij, np.zeros(P), np.ones(P)], axis=1)

        pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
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


def penalty_compact(seed, n, rng, target, max_iter=28, stop_at=None):
    started = time.time()
    if stop_at is not None and time.time() > stop_at:
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    hmax = 0.5 * float(np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))))
    if target < 2.0 * hmax + 1e-7:
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    if cur_side > target:
        a[:, :2] *= float(target) / cur_side
        a = center_layout(wrap_angles(a))

    first, second = all_pairs(n)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    lb = np.full(3 * n, -float(target) / 2.0)
    ub = np.full(3 * n, float(target) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds = list(zip(lb, ub))

    for rho in (60.0, 650.0, 6500.0):
        if time_left() < 0.20 or (stop_at is not None and time.time() > stop_at):
            break
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(8, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 20.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={
                    "maxiter": iters,
                    "maxfun": 3 * iters,
                    "ftol": 1e-11,
                    "gtol": 1e-7,
                },
            )
            z = res.x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            bump("penalty_compact", calls=1, seconds=time.time() - started)
            return None

    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    if max_overlap_layout(new) > 5e-7:
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    if layout_side(new) > float(target) + 2e-4:
        bump("penalty_compact", calls=1, seconds=time.time() - started)
        return None
    bump("penalty_compact", calls=1, valid=1, seconds=time.time() - started)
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
    out_val = cache.get(key)
    res = certify_candidate(nv, layout) if layout is not None else None
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if old is not None:
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
        else:
            out_val = old
    else:
        if key not in cache:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            cache[key] = out_val
        else:
            out_val = cache.get(key)

    if out_val is None:
        g = center_layout(grid_layout(nv))
        out_val = g.tolist()
        cache[key] = out_val

    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "elapsed": time.time() - PROCESS_START,
        "final_best_side": layout_side(out_val) if out_val else None,
        "exception_count": len(STATS["exceptions"]),
    })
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
        write_state(n, center_layout(grid_layout(n)), cache)
        return

    diverse = []

    def consider(cand, pool=False):
        nonlocal best_layout, best_side
        if cand is None:
            return False, False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("consider_prepare", error)
            return False, False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False, False
        raw_side = layout_side(arr)
        if raw_side >= best_side - 1e-10 and (not pool or len(diverse) >= 12):
            return False, False
        if raw_side > best_side * 1.14 and len(diverse) >= 12:
            return False, False
        res = certify_candidate(n, arr)
        if res is None:
            return False, False
        arr, side, _ = res
        improved = False
        if side < best_side - 1e-12:
            best_layout, best_side = arr, side
            improved = True
        if pool and len(diverse) < 12 and side < best_side * 1.16:
            diverse.append(arr.copy())
        return True, improved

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

    new_deadline = PROCESS_START + max(2.9, 0.46 * WALL_BUDGET)
    templates = make_templates(n, rng)
    tidx = 0
    new_calls = 0
    new_valid = 0
    new_accepted = 0
    new_started = time.time()

    while time.time() < new_deadline and time_left() > 1.2:
        if tidx < len(templates):
            theta, P, Q = templates[tidx]
            tidx += 1
        else:
            theta, P, Q = random_template(n, rng)
        new_calls += 1
        try:
            cands = lattice_template_candidates(n, theta, P, Q, new_deadline)
        except Exception as error:
            record_exception("lattice_template", error)
            cands = []
        for cand in cands:
            if time.time() > new_deadline or time_left() < 1.15:
                break
            valid, improved = consider(cand, pool=True)
            if valid:
                new_valid += 1
            if improved:
                new_accepted += 1

    bump("lattice_construct", calls=new_calls, valid=new_valid,
         accepted=new_accepted, seconds=time.time() - new_started)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass

    if time_left() > 1.0:
        try:
            rot = best_global_rotation(best_layout, coarse=48, fine=14)
            valid, improved = consider(rot, pool=False)
            if improved:
                bump("global_rotation_accept", calls=1, accepted=1)
            elif valid:
                bump("global_rotation_accept", calls=1)
        except Exception as error:
            record_exception("initial_rotation", error)

    attempt = 0
    fracs = [0.025, 0.05, 0.085, 0.13, 0.19, 0.27, 0.36, 0.46, 0.58, 0.70, 0.82]
    local_started = time.time()
    local_calls = 0
    local_valid = 0
    local_accepted = 0
    while time_left() > 0.82 and attempt < 90:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - min(0.004, 0.0004 + 0.0006 * (attempt % 5)))
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        if attempt % 5 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.035 + 0.09 * rng.random())
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.14, min(0.40, time_left() * 0.27))
        local_calls += 1
        heat = 0.006 if attempt % 4 == 0 else 0.0
        cand = shrink_relax(
            base,
            target,
            rng,
            max_iter=(88 if n <= 140 else 64),
            heat=heat,
            stop_at=stop_at,
        )
        if cand is not None:
            if max_overlap_layout(cand) <= 5e-7:
                local_valid += 1
            valid, improved = consider(cand, pool=False)
            if improved:
                local_accepted += 1
        if cand is None and time_left() > 1.05:
            local_calls += 1
            cand2 = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(28 if n <= 90 else 20),
                stop_at=min(stop_at + 0.20, time.time() + 0.45),
            )
            if cand2 is not None:
                local_valid += 1
                valid, improved = consider(cand2, pool=False)
                if improved:
                    local_accepted += 1
        if attempt % 6 == 0 and time_left() > 1.15:
            try:
                rot = best_global_rotation(
                    best_layout,
                    coarse=(36 if n <= 180 else 24),
                    fine=(8 if n <= 180 else 5),
                )
                valid, improved = consider(rot, pool=False)
                if improved:
                    local_accepted += 1
            except Exception as error:
                record_exception("attempt_rotation", error)

    bump("local_search", calls=local_calls, valid=local_valid,
         accepted=local_accepted, seconds=time.time() - local_started)

    if time_left() > 0.45:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=(96 if n <= 180 else 56),
                fine=(20 if n <= 180 else 10),
            )
            valid, improved = consider(rot, pool=False)
            if improved:
                bump("final_rotation", calls=1, accepted=1)
            elif valid:
                bump("final_rotation", calls=1)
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
