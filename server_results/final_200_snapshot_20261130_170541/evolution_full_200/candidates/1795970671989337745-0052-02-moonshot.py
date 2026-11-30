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
HARD_BUDGET = 9.3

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
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


def safe_phase(name, fn, *args, **kwargs):
    stat = phase_stats(name)
    stat["calls"] += 1
    started = time.time()
    try:
        out = fn(*args, **kwargs)
        if out is not None:
            stat["valid"] += 1
        return out
    except Exception as error:
        record_exception(name, error)
        return None
    finally:
        stat["seconds"] += time.time() - started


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
    if len(sep) == 0:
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


def patch_points(theta, rows, cols, cx, cy, symmetric, spacing):
    if rows <= 0 or cols <= 0:
        return np.zeros((0, 3), dtype=float)
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    pts = []
    for i in range(int(rows)):
        for j in range(int(cols)):
            px = (
                cx
                + (i - (rows - 1) * 0.5) * spacing * ux
                + (j - (cols - 1) * 0.5) * spacing * vx
            )
            py = (
                cy
                + (i - (rows - 1) * 0.5) * spacing * uy
                + (j - (cols - 1) * 0.5) * spacing * vy
            )
            pts.append([px, py, theta])
    if symmetric:
        base = list(pts)
        for px, py, th in base:
            pts.append([-px, -py, th])
    return np.asarray(pts, dtype=float)


def patch_extent(theta, rows, cols, cx, cy, symmetric, spacing):
    pts = patch_points(theta, rows, cols, cx, cy, symmetric, spacing)
    if len(pts) == 0:
        return 0.0
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    return float(
        max(np.max(np.abs(pts[:, 0]) + h), np.max(np.abs(pts[:, 1]) + h))
    )


def build_patch_at_H(
    n, H, theta, rows, cols, cx, cy, ox, oy, mode, symmetric, spacing=1.0, deadline=None
):
    if deadline is not None and time.time() > deadline:
        return None
    if H <= 0.5:
        return None
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if h > H + 1e-9:
        return None

    pts = patch_points(theta, rows, cols, cx, cy, symmetric, spacing)
    R = len(pts)
    if R > n:
        return None
    if R:
        if np.any(np.abs(pts[:, 0]) + h > H + 1e-9) or np.any(
            np.abs(pts[:, 1]) + h > H + 1e-9
        ):
            return None
        if R > 1:
            first, second = np.triu_indices(R, 1)
            sep, _, _, _ = pair_data(pts, first, second)
            if np.min(np.max(sep, axis=1)) < -1e-7:
                return None

    half = 0.5
    lo_x = -H + half - ox
    hi_x = H - half - ox
    lo_y = -H + half - oy
    hi_y = H - half - oy
    imin = int(math.ceil(lo_x - 1e-12))
    imax = int(math.floor(hi_x + 1e-12))
    jmin = int(math.ceil(lo_y - 1e-12))
    jmax = int(math.floor(hi_y + 1e-12))
    if imin > imax or jmin > jmax:
        if R == n:
            return center_layout(wrap_angles(pts))
        return None

    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()

    if R:
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), pts)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            axx = axx[keep]
            axy = axy[keep]

    need = n - R
    if need < 0 or len(axx) < need:
        return None

    if need > 0:
        if mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif mode == 1:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        elif mode == 2:
            score = axx * axx + axy * axy
        elif mode == 3:
            score = -(axx * axx + axy * axy)
        elif mode == 4:
            score = -(axx + axy)
        elif mode == 5:
            score = axx + axy
        elif mode == 6:
            score = np.abs(axx - axy)
        elif mode == 7:
            score = -np.abs(axx - axy)
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        axis_pts = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)

    if R:
        arr = np.vstack([pts, axis_pts]) if len(axis_pts) else pts.copy()
    else:
        arr = axis_pts.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_template_seed(n, template, deadline):
    theta, rows, cols, cx, cy, ox, oy, mode, symmetric, spacing = template
    ext = patch_extent(theta, rows, cols, cx, cy, symmetric, spacing)
    base_h = 0.5 * math.sqrt(max(1, n))
    lo = max(0.5, base_h - 0.38, ext - 1e-9)
    hi = max(base_h + 2.4, ext + 1.2, lo + 0.8)

    arr_hi = build_patch_at_H(
        n, hi, theta, rows, cols, cx, cy, ox, oy, mode, symmetric, spacing, deadline
    )
    if arr_hi is None:
        for _ in range(3):
            hi += 0.8
            arr_hi = build_patch_at_H(
                n,
                hi,
                theta,
                rows,
                cols,
                cx,
                cy,
                ox,
                oy,
                mode,
                symmetric,
                spacing,
                deadline,
            )
            if arr_hi is not None:
                break
    if arr_hi is None:
        return None

    best = arr_hi
    for _ in range(10):
        if deadline is not None and time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        cand = build_patch_at_H(
            n,
            mid,
            theta,
            rows,
            cols,
            cx,
            cy,
            ox,
            oy,
            mode,
            symmetric,
            spacing,
            deadline,
        )
        if cand is not None:
            best = cand
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-4:
            break
    return best


def fixed_templates(n):
    out = []
    for mode in range(8):
        out.append((0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, mode, False, 1.0))
    maxk = min(n, 12)
    for k in range(1, maxk + 1):
        for theta in (math.pi / 4.0, -math.pi / 4.0, 0.0):
            out.append((theta, 1, k, 0.0, 0.0, 0.0, 0.0, 1, False, 1.0))
            out.append((theta, k, 1, 0.0, 0.0, 0.0, 0.0, 3, False, 1.0))
            if 2 * k <= n:
                out.append((theta, 1, k, 0.0, 0.0, 0.0, 0.0, 1, True, 1.0))
    for rows in (2, 3, 4):
        for cols in (2, 3, 4):
            if rows * cols <= n:
                for theta in (math.pi / 4.0, -math.pi / 4.0, 0.8, -0.8):
                    out.append((theta, rows, cols, 0.0, 0.0, 0.0, 0.0, 1, False, 1.0))
    return out


def random_template(n, rng):
    thetas = [
        math.pi / 4.0,
        -math.pi / 4.0,
        0.0,
        0.6,
        -0.6,
        1.0,
        -1.0,
        1.2,
        -1.2,
        math.pi / 6.0,
        -math.pi / 6.0,
    ]
    if rng.random() < 0.34:
        theta = float(rng.uniform(-1.3, 1.3))
    else:
        theta = float(thetas[int(rng.integers(len(thetas)))])

    if n <= 4 or rng.random() < 0.12:
        rows = cols = 0
    else:
        max_patch = min(n, 80)
        max_rows = min(8, max_patch)
        rows = int(rng.integers(1, max_rows + 1))
        max_cols = min(12, max_patch // rows)
        if max_cols < 1:
            max_cols = 1
        cols = int(rng.integers(1, max_cols + 1))
        if rng.random() < 0.46:
            if rng.random() < 0.5:
                rows = 1
            else:
                cols = 1

    sym = bool(rows * cols > 0 and 2 * rows * cols <= n and rng.random() < 0.22)
    centers = [0.0, 0.35, -0.35, 0.7, -0.7, 1.0, -1.0]
    cx = float(centers[int(rng.integers(len(centers)))])
    cy = float(centers[int(rng.integers(len(centers)))])
    offsets = [(0.0, 0.0), (0.5, 0.5), (0.25, 0.25), (0.0, 0.5), (0.5, 0.0)]
    ox, oy = offsets[int(rng.integers(len(offsets)))]
    mode = int(rng.integers(0, 8))
    return (theta, rows, cols, cx, cy, ox, oy, mode, sym, 1.0)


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


def relax_compact(seed, target, rng, max_iter=70, heat=0.0, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    n = len(a)
    if a.ndim != 2 or a.shape[1] != 3 or n == 0 or not np.all(np.isfinite(a)):
        return None
    target = float(target)
    cur = layout_side(a)
    if cur <= 1e-15:
        return None
    if target >= cur - 1e-12:
        if is_overlap_free(a, tol=5e-7):
            return center_layout(wrap_angles(a))
        return None
    a[:, :2] *= target / cur
    a = center_layout(wrap_angles(a))
    first, second = np.triu_indices(n, 1)

    for it in range(int(max_iter)):
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        a = clamp_to_square(a, target)
        if a is None:
            return None
        sep, axes, dot_d, _ = pair_data(a, first, second)
        max_sep = np.max(sep, axis=1)
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
                return center_layout(wrap_angles(a))
            continue
        ids = np.nonzero(ov)[0]
        kaxis = np.argmax(sep[ids], axis=1)
        axis = axes[ids, kaxis]
        dot = dot_d[ids, kaxis]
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
        step = 0.66 + 0.20 * rng.random()
        a[:, :2] += step * disp
        if heat > 0.0 and it % 6 == 0:
            k = max(1, min(n // 20 + 1, n))
            idx = rng.choice(n, size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)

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


def penalty_compact(seed, n, rng, target, max_iter=30, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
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

    stages = (60.0, 650.0, 6500.0)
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
    chosen = cache.get(key)

    res = None
    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_state_prepare", error)
    if arr is not None:
        res = certify_candidate(nv, arr)

    if res is not None:
        arr, side, _ = res
        old_res = certify_candidate(nv, chosen) if isinstance(chosen, list) else None
        if old_res is None or side < old_res[1] - 1e-12:
            chosen = center_layout(arr).tolist()
            cache[key] = chosen
    elif key not in cache or certify_candidate(nv, cache.get(key)) is None:
        g = center_layout(grid_layout(nv))
        gr = certify_candidate(nv, g)
        if gr is not None:
            chosen = center_layout(gr[0]).tolist()
        else:
            chosen = g.tolist()
        cache[key] = chosen
    else:
        chosen = cache.get(key)

    if chosen is None:
        g = center_layout(grid_layout(nv))
        chosen = g.tolist()
        cache[key] = chosen

    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: chosen})
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": layout_side(chosen) if chosen else None,
            "valid_seeds": STATS.get("valid_seeds", 0),
            "accepted_improvements": STATS.get("accepted_improvements", 0),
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

    for name in (
        "primitive_generation",
        "build_template",
        "accept",
        "shrink_relax",
        "penalty_compact",
        "best_global_rotation",
    ):
        phase_stats(name)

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

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("watchdog_timer", error)
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update(
                {
                    "n": n,
                    "seed": int(os.environ.get("SEARCH_SEED", "0")),
                    "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                    "best_side": layout_side(val) if val else None,
                    "valid_seeds": STATS.get("valid_seeds", 0),
                    "accepted_improvements": STATS.get("accepted_improvements", 0),
                    "elapsed": time.time() - PROCESS_START,
                }
            )
            _dump_json(STATS_PATH, STATS)
        except Exception as error:
            record_exception("watchdog_write", error)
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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("accept_prepare", error)
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        stat["valid"] += 1
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = STATS.get("accepted_improvements", 0) + 1
            return True
        return False

    try:
        rot = best_global_rotation(
            best_layout, coarse=64 if n <= 400 else 36, fine=18 if n <= 400 else 10
        )
        accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    primitive_end = PROCESS_START + max(2.4, 0.38 * WALL_BUDGET)
    diverse = []

    def consider_seed(arr):
        if arr is None:
            return
        STATS["valid_seeds"] = STATS.get("valid_seeds", 0) + 1
        if len(diverse) < 24:
            diverse.append(arr.copy())
        if is_overlap_free(arr, tol=1e-6):
            accept(arr)

    for tmpl in fixed_templates(n):
        if time.time() > primitive_end or time_left() < 1.2:
            break
        stat = phase_stats("build_template")
        stat["calls"] += 1
        started = time.time()
        arr = build_template_seed(n, tmpl, primitive_end)
        if arr is not None:
            stat["valid"] += 1
        stat["seconds"] += time.time() - started
        consider_seed(arr)

    while time.time() < primitive_end and time_left() > 1.2:
        tmpl = random_template(n, rng)
        stat = phase_stats("build_template")
        stat["calls"] += 1
        started = time.time()
        arr = build_template_seed(n, tmpl, primitive_end)
        if arr is not None:
            stat["valid"] += 1
        stat["seconds"] += time.time() - started
        consider_seed(arr)

    local_end = PROCESS_START + WALL_BUDGET
    fractions = [
        0.0015,
        0.003,
        0.006,
        0.012,
        0.022,
        0.038,
        0.060,
        0.090,
        0.130,
        0.180,
        0.245,
        0.330,
        0.440,
        0.580,
        0.720,
    ]
    attempt = 0
    while time.time() < local_end and time_left() > 0.55:
        attempt += 1
        low = math.sqrt(n)
        gap = max(0.0, best_side - low)
        frac = fractions[attempt % len(fractions)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - min(0.02, 0.0008 * (attempt % 20 + 1)))
        target = max(low + 1e-6, target)
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        if diverse and attempt % 4 == 0:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.035 + 0.10 * rng.random())
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.18, min(0.55, time_left() * 0.30))
        heat = 0.0045 if attempt % 5 == 0 else 0.0
        cand = safe_phase(
            "shrink_relax",
            relax_compact,
            base,
            target,
            rng,
            max_iter=80 if n <= 120 else 52,
            heat=heat,
            stop_at=stop_at,
        )

        if cand is None and n <= 100 and time_left() > 1.2 and attempt % 3 == 0:
            cand = safe_phase(
                "penalty_compact",
                penalty_compact,
                base,
                n,
                rng,
                target,
                max_iter=30 if n <= 60 else 22,
                stop_at=min(stop_at + 0.22, time.time() + 0.65),
            )

        if cand is not None:
            if n <= 150 and time_left() > 0.4:
                crot = safe_phase(
                    "best_global_rotation",
                    best_global_rotation,
                    cand,
                    coarse=24,
                    fine=6,
                )
                if crot is not None and layout_side(crot) < layout_side(cand) - 1e-12:
                    cand = crot
            accept(cand)

        if attempt % 8 == 0 and time_left() > 0.32:
            rot = safe_phase(
                "best_global_rotation",
                best_global_rotation,
                best_layout,
                coarse=48,
                fine=12,
            )
            if rot is not None:
                accept(rot)

        if time_left() < 0.4:
            break

    if time_left() > 0.30:
        rot = safe_phase(
            "best_global_rotation",
            best_global_rotation,
            best_layout,
            coarse=112 if n <= 220 else 64,
            fine=28 if n <= 220 else 14,
        )
        if rot is not None:
            accept(rot)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("clear_alarm", error)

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
