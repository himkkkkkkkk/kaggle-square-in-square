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
WALL_BUDGET = 8.15
HARD_BUDGET = 9.35

STATS = {"phases": {}, "exceptions": []}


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
    try:
        a = np.asarray(layout, dtype=float)
    except Exception:
        return 0.0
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
    for idx in minima[: min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 35},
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


def all_pairs(n):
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
    first, second = all_pairs(n)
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
        or arr.shape != (n, 3)
        or not np.all(np.isfinite(arr))
    ):
        return None
    if not is_overlap_free(arr, tol=1e-7):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception as error:
        record_exception("certify_eval", error)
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


def axis_candidates(H):
    base = float(H) - 0.5
    if base < -1e-10:
        return np.zeros((0, 3), dtype=float)
    xs = []
    ys = []
    for sx in (-1.0, 1.0):
        i = 0
        while True:
            x = sx * (base - i)
            if abs(x) > base + 1e-9:
                break
            xs.append(x)
            i += 1
    for sy in (-1.0, 1.0):
        j = 0
        while True:
            y = sy * (base - j)
            if abs(y) > base + 1e-9:
                break
            ys.append(y)
            j += 1

    xvals = []
    yvals = []
    seen = set()
    for x in xs:
        key = round(float(x), 10)
        if key not in seen:
            seen.add(key)
            xvals.append(float(x))
    seen = set()
    for y in ys:
        key = round(float(y), 10)
        if key not in seen:
            seen.add(key)
            yvals.append(float(y))

    pts = []
    seen = set()
    for x in xvals:
        for y in yvals:
            if abs(x) <= base + 1e-9 and abs(y) <= base + 1e-9:
                key = (round(x, 10), round(y, 10))
                if key not in seen:
                    seen.add(key)
                    pts.append((x, y, 0.0))
    if not pts:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(pts, dtype=float)


def select_axis_points(points, need, mode, rng):
    if need <= 0:
        return np.zeros((0, 2), dtype=float)
    m = len(points)
    if m < need:
        return np.zeros((0, 2), dtype=float)

    pa = np.abs(points[:, 0])
    pb = np.abs(points[:, 1])
    if mode == 0:
        score = np.maximum(pa, pb)
        order = np.argsort(-score)
    elif mode == 1:
        score = pa + pb
        order = np.argsort(-score)
    elif mode == 2:
        score = np.maximum(pa, pb)
        order = np.argsort(score)
    elif mode == 3:
        score = pa + pb
        order = np.argsort(score)
    else:
        order = rng.permutation(m)

    sel = np.empty((need, 2), dtype=float)
    count = 0
    for idx in order:
        x = float(points[idx, 0])
        y = float(points[idx, 1])
        if count > 0:
            dx = np.abs(sel[:count, 0] - x)
            dy = np.abs(sel[:count, 1] - y)
            if np.any((dx < 1.0 - 1e-7) & (dy < 1.0 - 1e-7)):
                continue
        sel[count, 0] = x
        sel[count, 1] = y
        count += 1
        if count >= need:
            break
    if count < need:
        return np.zeros((0, 2), dtype=float)
    return sel[:count]


def rotated_block(P, Q, theta, offx, offy, spacing=1.0 + 2e-6):
    P = int(P)
    Q = int(Q)
    if P <= 0 or Q <= 0:
        return np.zeros((0, 3), dtype=float)
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    i = np.arange(P, dtype=float) - 0.5 * (P - 1)
    j = np.arange(Q, dtype=float) - 0.5 * (Q - 1)
    I, J = np.meshgrid(i, j, indexing="ij")
    I = I.ravel() * spacing
    J = J.ravel() * spacing
    x = float(offx) + I * ux + J * vx
    y = float(offy) + I * uy + J * vy
    out = np.empty((P * Q, 3), dtype=float)
    out[:, 0] = x
    out[:, 1] = y
    out[:, 2] = float(theta)
    return out


@tracked_phase("structural_build")
def build_struct(n, H, P, Q, theta, offx, offy, mode, rng):
    H = float(H)
    if H <= 0.5 - 1e-10:
        return None
    k = int(P) * int(Q)
    if k < 0 or k > n:
        return None
    theta = float(theta)
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    block = rotated_block(P, Q, theta, offx, offy)
    if len(block):
        if np.any(np.abs(block[:, 0]) > H - h + 1e-9):
            return None
        if np.any(np.abs(block[:, 1]) > H - h + 1e-9):
            return None
        if not np.all(np.isfinite(block)):
            return None

    axis = axis_candidates(H)
    if len(axis) and k > 0:
        sep = _batch_sep(axis[:, 0], axis[:, 1], np.zeros(len(axis)), block)
        if sep.size:
            keep = np.min(sep, axis=1) >= -2e-7
            axis = axis[keep]
    need = n - k
    if need < 0 or len(axis) < need:
        return None

    if need > 0:
        sel = select_axis_points(axis[:, :2], need, mode, rng)
        if len(sel) < need:
            return None
        axis_sel = np.column_stack([sel, np.zeros(len(sel), dtype=float)])
    else:
        axis_sel = np.zeros((0, 3), dtype=float)

    if k > 0 and len(axis_sel):
        arr = np.vstack([block, axis_sel])
    elif k > 0:
        arr = block.copy()
    else:
        arr = axis_sel.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("structural_config")
def fit_struct_config(n, P, Q, theta, offx, offy, upper_side, lower_side, mode, rng, deadline):
    if time.time() > deadline:
        return None
    if upper_side <= lower_side + 1e-9:
        return None
    H_lo = max(0.5, 0.5 * float(lower_side))
    H_hi = 0.5 * float(upper_side) * (1.0 - 1e-6)
    if H_hi <= H_lo + 1e-10:
        return None

    cand = build_struct(n, H_hi, P, Q, theta, offx, offy, mode, rng)
    if cand is None:
        return None
    best_cand = cand
    lo = H_lo
    hi = H_hi
    for _ in range(6):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        cand_mid = build_struct(n, mid, P, Q, theta, offx, offy, mode, rng)
        if cand_mid is not None:
            hi = mid
            best_cand = cand_mid
        else:
            lo = mid

    best_val = layout_side(best_cand)
    for m in (1, 2, 3):
        if time.time() > deadline:
            break
        alt = build_struct(n, hi, P, Q, theta, offx, offy, m, rng)
        if alt is not None:
            val = layout_side(alt)
            if val < best_val - 1e-12:
                best_val = val
                best_cand = alt
    return best_cand


def perturb_layout(layout, rng, strength=0.10):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, max(1, int(0.10 * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 2] += rng.normal(0.0, strength, size=len(idx))
    if n > 1:
        k2 = max(1, min(n, max(1, int(0.05 * n))))
        idx2 = rng.choice(n, size=k2, replace=False)
        a[idx2, 0] += rng.normal(0.0, strength * 0.035, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.035, size=len(idx2))
    return wrap_angles(center_layout(a))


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


@tracked_phase("relax_to_target")
def relax_to_target(base, target, rng, max_iter=74, stop_at=None):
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
        a[:, :2] *= float(target) / cur
        a = center_layout(a)

    first, second = all_pairs(n)
    if len(first) == 0:
        return center_layout(wrap_angles(a)) if target >= cur - 1e-9 else None

    for it in range(int(max_iter)):
        if time_left() < 0.04:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None

        if it % 16 == 7:
            k = max(1, min(n // 24, n))
            idx = rng.choice(n, size=k, replace=False)
            a[idx, 2] += rng.normal(0.0, 0.006, size=k)
            a = wrap_angles(a)

        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        row = np.arange(len(first))
        max_sep = sep[row, kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=6e-7):
                return center_layout(wrap_angles(a))
            continue

        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        vec = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.6)
        f1 = first[ids]
        f2 = second[ids]

        disp = np.zeros((n, 2), dtype=float)
        for d in range(2):
            disp[:, d] = (
                np.bincount(f1, weights=0.52 * delta * vec[:, d], minlength=n)
                - np.bincount(f2, weights=0.52 * delta * vec[:, d], minlength=n)
            )
        deg = np.bincount(f1, minlength=n) + np.bincount(f2, minlength=n)
        disp /= np.maximum(deg, 1)[:, None]

        step = 0.62 + 0.16 * float(rng.random())
        a[:, :2] += step * disp
        if it % 9 == 0:
            a[:, 0] += rng.normal(0.0, 0.0018, size=n)
            a[:, 1] += rng.normal(0.0, 0.0018, size=n)

    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=6e-7):
        return center_layout(wrap_angles(a))
    return None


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

        Hsep = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))
        sep = np.abs(pr) - Hsep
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
def penalty_compact(seed, n, rng, target, max_iter=22, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    if target + 1e-7 < math.sqrt(n):
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    hmax = 0.5 * float(np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))))
    if target < 2.0 * hmax + 1e-8:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        a[:, :2] *= float(target) / cur_side
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-9):
            return None

    first, second = all_pairs(n)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]

    lb = np.full(3 * n, -float(target) / 2.0)
    ub = np.full(3 * n, float(target) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))

    stages = (45.0, 450.0, 4500.0)
    for rho in stages:
        if time_left() < 0.05:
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
                args=(n, first, second, 16.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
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
            "final_best_side": layout_side(out_val) if out_val else None,
        }
    )
    _dump_json(STATS_PATH, STATS)


def divisors_ordered(k):
    if k <= 0:
        return [(0, 0)]
    out = []
    r = math.isqrt(k)
    for p in range(1, r + 1):
        if k % p == 0:
            q = k // p
            out.append((p, q))
            if p != q:
                out.append((q, p))
    return out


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
        if res is not None and res[1] <= best_side + 1e-12:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

    pool = []

    def consider(cand, phase_name="accept", pool_limit=14):
        nonlocal best_layout, best_side
        stat = phase_stats(phase_name)
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("consider_prepare", error)
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        arr, side, _ = res
        stat["valid"] += 1

        if side < best_side - 1e-10:
            best_layout = arr.copy()
            best_side = side
            stat["accepted"] += 1

        if side <= max(best_side * 1.16, best_side + 0.35):
            pool.append((side, arr.copy()))
            pool.sort(key=lambda item: item[0])
            if len(pool) > pool_limit:
                pool[:] = pool[:pool_limit]
        return True

    alarm_set = False
    watchdog_state = {"layout": best_layout}

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = center_layout(wrap_angles(np.asarray(watchdog_state["layout"], dtype=float)))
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

    try:
        rot = best_global_rotation(best_layout, coarse=56, fine=15)
        if layout_side(rot) < best_side - 1e-12:
            consider(rot, "initial_rotation")
            watchdog_state["layout"] = best_layout
    except Exception as error:
        record_exception("initial_rotation", error)

    lower_side = max(1.0, math.sqrt(n))
    structural_deadline = PROCESS_START + 0.64 * WALL_BUDGET
    offsets = (
        (0.0, 0.0),
        (0.5, 0.5),
        (-0.5, -0.5),
        (0.5, -0.5),
        (-0.5, 0.5),
    )

    # Pure corner-anchored axis-aligned construction.
    try:
        cand = fit_struct_config(
            n,
            0,
            0,
            0.0,
            0.0,
            0.0,
            best_side,
            lower_side,
            0,
            rng,
            structural_deadline,
        )
        consider(cand, "structural_accept")
        if cand is not None:
            watchdog_state["layout"] = best_layout
    except Exception as error:
        record_exception("axis_corner_config", error)

    # Main new primitive: a rotated rectangular block of equal-angle squares
    # surrounded by four independently corner-anchored axis-aligned staircases.
    for k in range(1, n + 1):
        if time.time() > structural_deadline or time_left() < 2.0:
            break
        pairs = divisors_ordered(k)
        if len(pairs) > 8:
            pairs = pairs[:8]
        for P, Q in pairs:
            if time.time() > structural_deadline or time_left() < 1.8:
                break
            for offx, offy in offsets:
                if time.time() > structural_deadline or time_left() < 1.6:
                    break
                try:
                    cand = fit_struct_config(
                        n,
                        P,
                        Q,
                        math.pi / 4.0,
                        offx,
                        offy,
                        best_side,
                        lower_side,
                        0,
                        rng,
                        structural_deadline,
                    )
                    if cand is not None:
                        consider(cand, "structural_accept")
                        watchdog_state["layout"] = best_layout
                except Exception as error:
                    record_exception("rotated_block_config", error)

    # Opposite diagonal orientation and nearby angle families with remaining
    # structural time. This is deliberately a different primitive set, not a
    # perturbation of the incumbent.
    angles_extra = (math.pi / 4.0 + math.pi / 2.0, math.pi / 4.0 - math.pi / 2.0)
    tries = 0
    while time.time() < structural_deadline and time_left() > 1.4 and tries < 80:
        tries += 1
        k = int(rng.integers(1, max(2, n + 1)))
        pairs = divisors_ordered(k)
        if not pairs:
            continue
        P, Q = pairs[int(rng.integers(0, len(pairs)))]
        theta = angles_extra[int(rng.integers(0, len(angles_extra)))]
        offx, offy = offsets[int(rng.integers(0, len(offsets)))]
        try:
            cand = fit_struct_config(
                n,
                P,
                Q,
                theta,
                offx,
                offy,
                best_side,
                lower_side,
                int(rng.integers(0, 4)),
                rng,
                structural_deadline,
            )
            if cand is not None:
                consider(cand, "structural_accept")
                watchdog_state["layout"] = best_layout
        except Exception as error:
            record_exception("extra_structural_config", error)

    try:
        if time_left() > 1.25:
            rot = best_global_rotation(
                best_layout,
                coarse=88 if n <= 220 else 56,
                fine=22 if n <= 220 else 12,
            )
            if layout_side(rot) < best_side - 1e-12:
                consider(rot, "mid_rotation")
                watchdog_state["layout"] = best_layout
    except Exception as error:
        record_exception("mid_rotation", error)

    # Local relaxation and compact penalty polish. Structural candidates are
    # used as distinct starts when they are still competitive.
    attempt = 0
    max_attempts = 60 if n <= 210 else 34
    fracs = (0.004, 0.009, 0.016, 0.026, 0.040, 0.058, 0.080, 0.108, 0.145, 0.190)
    while time_left() > 0.78 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - 0.0006)
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        if pool and attempt % 3 == 0:
            base = pool[int(rng.integers(0, len(pool)))][1].copy()
        elif attempt % 4 == 0:
            base = perturb_layout(best_layout, rng, 0.035 + 0.10 * float(rng.random()))
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.22, min(0.58, time_left() * 0.30))
        try:
            cand = relax_to_target(
                base,
                target,
                rng,
                max_iter=84 if n <= 150 else 58,
                stop_at=stop_at,
            )
            if cand is not None:
                consider(cand, "relax_accept")
                watchdog_state["layout"] = best_layout
        except Exception as error:
            record_exception("relax_attempt", error)

        if time_left() > 1.35 and (attempt % 3 == 0 or best_side > low * 1.04):
            try:
                cand2 = penalty_compact(
                    base,
                    n,
                    rng,
                    target,
                    max_iter=20 if n <= 120 else 15,
                    stop_at=min(time.time() + 0.62, stop_at + 0.34),
                )
                if cand2 is not None:
                    consider(cand2, "penalty_accept")
                    watchdog_state["layout"] = best_layout
            except Exception as error:
                record_exception("penalty_attempt", error)

        if time_left() < 0.72:
            break

    try:
        if time_left() > 0.34:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 220 else 64,
                fine=30 if n <= 220 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
                consider(rot, "final_rotation")
                watchdog_state["layout"] = best_layout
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

    STATS["accepted_total"] = sum(
        p.get("accepted", 0) for p in STATS["phases"].values()
    )
    STATS["valid_seed_total"] = sum(
        p.get("valid", 0) for p in STATS["phases"].values()
    )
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
