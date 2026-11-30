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
WALL_BUDGET = 6.8
HARD_BUDGET = 8.8

STATS = {"phases": {}, "exceptions": []}


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def bump_phase(name, calls=1, valid=0, accepted=0, seconds=0.0):
    st = STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )
    st["calls"] += int(calls)
    st["valid"] += int(valid)
    st["accepted"] += int(accepted)
    st["seconds"] += float(seconds)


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


def best_global_rotation(layout, coarse=72, fine=24):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(24, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    imin = int(np.argmin(sides))
    best_angle = float(angles[imin])
    best_val = float(sides[imin])
    span = math.pi / (2.0 * cnum)
    try:
        res = minimize_scalar(
            lambda aa: rotated_side(arr, float(aa)),
            bounds=(best_angle - span, best_angle + span),
            method="bounded",
            options={"xatol": 1e-13, "maxiter": 35},
        )
        if float(res.fun) < best_val - 1e-13:
            best_angle = float(res.x)
            best_val = float(res.fun)
    except Exception as error:
        record_exception("rotation_refine", error)
    for a_test in np.linspace(best_angle - span, best_angle + span, max(5, int(fine))):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val = float(s_test)
            best_angle = float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    return center_layout(
        np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    )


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


def lattice_positions(H):
    if H <= 1e-12:
        return []
    half = 0.5 * float(H)
    lo = -half + 0.5
    hi = half - 0.5
    if hi < lo - 1e-9:
        return []
    vals = []

    def add_sequence(start, step):
        x = float(start)
        for _ in range(2000):
            if x < lo - 1e-9 or x > hi + 1e-9:
                break
            vals.append(float(x))
            x += float(step)

    add_sequence(lo, 1.0)
    add_sequence(hi, -1.0)
    add_sequence(0.0, 1.0)
    add_sequence(0.0, -1.0)

    vals.sort()
    out = []
    for v in vals:
        if not out or abs(v - out[-1]) > 1e-7:
            out.append(v)
    return out


def make_band_squares(m, angle, offset, H):
    if m <= 0:
        return np.zeros((0, 3), dtype=float)
    u = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    v = np.array([-math.sin(angle), math.cos(angle)], dtype=float)
    ks = np.arange(int(m), dtype=float) - 0.5 * (int(m) - 1)
    centers = ks[:, None] * u[None, :] + float(offset) * v[None, :]
    arr = np.column_stack([centers, np.full(int(m), float(angle), dtype=float)])
    half = 0.5 * float(H)
    mnx, mxx, mny, mxy = geo_bounds(arr)
    if mnx < -half - 1e-7 or mxx > half + 1e-7 or mny < -half - 1e-7 or mxy > half + 1e-7:
        return None
    return arr


def make_block_squares(P, Q, angle, xmode, ymode, H):
    if P <= 0 or Q <= 0:
        return None
    u = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    v = np.array([-math.sin(angle), math.cos(angle)], dtype=float)
    centers = []
    for i in range(int(P)):
        for j in range(int(Q)):
            c = (i - 0.5 * (int(P) - 1)) * u + (j - 0.5 * (int(Q) - 1)) * v
            centers.append(c)
    arr = np.asarray(centers, dtype=float)
    arr = np.column_stack([arr, np.full(len(arr), float(angle), dtype=float)])
    mnx, mxx, mny, mxy = geo_bounds(arr)
    half = 0.5 * float(H)
    if mxx - mnx > H + 1e-7 or mxy - mny > H + 1e-7:
        return None
    if xmode == 0:
        shift_x = -half - mnx
    elif xmode == 1:
        shift_x = half - mxx
    else:
        shift_x = -0.5 * (mnx + mxx)
    if ymode == 0:
        shift_y = -half - mny
    elif ymode == 1:
        shift_y = half - mxy
    else:
        shift_y = -0.5 * (mny + mxy)
    arr[:, 0] += shift_x
    arr[:, 1] += shift_y
    mnx2, mxx2, mny2, mxy2 = geo_bounds(arr)
    if mnx2 < -half - 1e-7 or mxx2 > half + 1e-7 or mny2 < -half - 1e-7 or mxy2 > half + 1e-7:
        return None
    return arr


def build_with_fixed(n, H, fixed, need, order_mode):
    if need < 0 or len(fixed) + need != n:
        return None
    half = 0.5 * float(H)
    if len(fixed):
        mnx, mxx, mny, mxy = geo_bounds(fixed)
        if mnx < -half - 1e-7 or mxx > half + 1e-7 or mny < -half - 1e-7 or mxy > half + 1e-7:
            return None
    if need == 0:
        return center_layout(wrap_angles(np.asarray(fixed, dtype=float)))

    xs = lattice_positions(H)
    ys = lattice_positions(H)
    if not xs or not ys:
        return None
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    px = X.ravel()
    py = Y.ravel()

    if len(fixed):
        sep = _batch_sep(px, py, np.zeros(len(px), dtype=float), fixed)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            px = px[keep]
            py = py[keep]
    if len(px) < need:
        return None

    if order_mode == 0:
        score = -py * 1000.0 + px
    elif order_mode == 1:
        score = -py * 1000.0 - px
    elif order_mode == 2:
        score = py * 1000.0 + px
    elif order_mode == 3:
        score = py * 1000.0 - px
    elif order_mode == 4:
        score = -(np.abs(px) + np.abs(py))
    elif order_mode == 5:
        score = np.abs(px) + np.abs(py)
    elif order_mode == 6:
        score = -np.maximum(np.abs(px), np.abs(py))
    else:
        score = np.maximum(np.abs(px), np.abs(py))

    order = np.argsort(score)
    sel_x = np.empty(need, dtype=float)
    sel_y = np.empty(need, dtype=float)
    count = 0
    for idx in order:
        if count >= need:
            break
        x = float(px[idx])
        y = float(py[idx])
        if count:
            dx = np.abs(sel_x[:count] - x)
            dy = np.abs(sel_y[:count] - y)
            if np.any((dx < 1.0 - 1e-7) & (dy < 1.0 - 1e-7)):
                continue
        sel_x[count] = x
        sel_y[count] = y
        count += 1
    if count < need:
        return None

    axis = np.column_stack([sel_x[:count], sel_y[:count], np.zeros(count, dtype=float)])
    if len(fixed):
        arr = np.vstack([fixed, axis])
    else:
        arr = axis
    return center_layout(wrap_angles(arr))


def construct_candidate(n, H, kind, params, order_mode):
    if kind == "axis":
        fixed = np.zeros((0, 3), dtype=float)
        need = n
    elif kind == "band":
        m, angle, offset = params
        if m < 0 or m > n:
            return None
        fixed = make_band_squares(m, angle, offset, H)
        if fixed is None:
            return None
        need = n - int(m)
    elif kind == "block":
        P, Q, angle, xm, ym = params
        if P <= 0 or Q <= 0 or P * Q > n:
            return None
        fixed = make_block_squares(P, Q, angle, xm, ym, H)
        if fixed is None:
            return None
        need = n - int(P) * int(Q)
    else:
        return None
    return build_with_fixed(n, H, fixed, need, order_mode)


def make_templates(n, rng):
    templates = []
    angles = [
        math.pi / 4.0,
        -math.pi / 4.0,
        0.78,
        -0.78,
        0.62,
        -0.62,
        0.95,
        -0.95,
    ]
    orders = [0, 1, 2, 3, 4, 5, 6, 7]

    m_set = {
        1,
        2,
        3,
        max(1, int(0.08 * n)),
        max(1, int(0.12 * n)),
        max(1, int(0.17 * n)),
        max(1, int(0.23 * n)),
        max(1, int(0.31 * n)),
        max(1, int(0.42 * n)),
    }
    m_set = [m for m in sorted(m_set) if 1 <= m <= n - 1]
    offsets = [-0.35, 0.0, 0.35]
    for m in m_set:
        for a in angles:
            for off in offsets:
                for od in orders:
                    templates.append(("band", (m, a, off), od))

    anchors = [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 2),
        (0, 2),
        (2, 0),
        (1, 2),
        (2, 1),
    ]
    for P in range(1, 7):
        for Q in range(1, 7):
            if P * Q >= n:
                continue
            for a in angles[:6]:
                for xm, ym in anchors:
                    for od in [0, 3, 4, 5, 6]:
                        templates.append(("block", (P, Q, a, xm, ym), od))

    for od in orders:
        templates.append(("axis", (), od))

    if not templates:
        templates = [("axis", (), 0)]
    perm = rng.permutation(len(templates))
    return [templates[i] for i in perm]


def h_candidates(n, best_side):
    low = math.sqrt(float(n))
    hs = set()
    for d in [0.02, 0.06, 0.12, 0.20, 0.30, 0.45, 0.65, 0.90, 1.20, 1.60, 2.10]:
        hs.add(low + d)
    hs.add(float(math.ceil(low)))
    if math.isfinite(best_side) and best_side > 0.0:
        for f in [0.002, 0.005, 0.010, 0.020, 0.035, 0.055, 0.080, 0.110]:
            hs.add(best_side * (1.0 - f))
        hs.add(float(best_side))
    arr = sorted(h for h in hs if h >= low - 1e-9)
    return arr


def perturb_layout(layout, rng, strength=0.08):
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
        a[idx2, 0] += rng.normal(0.0, strength * 0.03, size=len(idx2))
        a[idx2, 1] += rng.normal(0.0, strength * 0.03, size=len(idx2))
    return wrap_angles(center_layout(a))


def shrink_relax(base, target, rng, max_iter=60, heat=0.0, stop_at=None):
    a = center_layout(wrap_angles(np.asarray(base, dtype=float)))
    n = len(a)
    if n <= 1:
        return None
    cur = layout_side(a)
    if cur <= 1e-15 or target <= 0.0:
        return None
    if target < cur - 1e-13:
        a[:, :2] *= float(target) / cur
        a = center_layout(wrap_angles(a))
    a = clamp_to_square(a, target)
    if a is None:
        return None

    first, second = np.triu_indices(n, 1)
    for it in range(int(max_iter)):
        if stop_at is not None and time.time() > stop_at:
            return None
        if time_left() < 0.02:
            return None
        sep, axes, dot_d, _ = pair_data(a, first, second)
        max_sep = np.max(sep, axis=1)
        ov = max_sep < -1e-9
        if not np.any(ov):
            if is_overlap_free(a, 5e-7):
                return center_layout(wrap_angles(a))
            a[:, 0] += rng.normal(0.0, 1e-4, size=n)
            a[:, 1] += rng.normal(0.0, 1e-4, size=n)
            a = clamp_to_square(a, target)
            if a is None:
                return None
            continue

        ids = np.nonzero(ov)[0]
        kaxis = np.argmax(sep[ids], axis=1)
        axis = axes[ids, kaxis]
        dot = dot_d[ids, kaxis]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.5)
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
        step = 0.65 + 0.20 * rng.random()
        a[:, :2] += step * disp

        if heat > 0.0 and it % 4 == 0:
            k = max(1, min(n, n // 20))
            idx = rng.choice(n, size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)

        a = clamp_to_square(a, target)
        if a is None:
            return None

    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, 5e-7):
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

        pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
        dui = np.stack(
            [np.ones(P), np.zeros(P), cij, sij],
            axis=1,
        )
        dvi = np.stack(
            [np.zeros(P), np.ones(P), -sij, cij],
            axis=1,
        )
        duj = np.stack(
            [cij, -sij, np.ones(P), np.zeros(P)],
            axis=1,
        )
        dvj = np.stack(
            [sij, cij, np.zeros(P), np.ones(P)],
            axis=1,
        )

        Hmat = 0.5 * (np.abs(dui) + np.abs(dvi) + np.abs(duj) + np.abs(dvj))
        sep = np.abs(pr) - Hmat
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


def penalty_compact(seed, n, rng, target, max_iter=24, stop_at=None):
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

    stages = (80.0, 1200.0)
    for rho in stages:
        if time_left() < 0.03 or (stop_at is not None and time.time() > stop_at):
            return None
        iters = int(max_iter) if rho < 1000.0 else max(8, int(max_iter) // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={"maxiter": iters, "maxfun": 3 * iters, "ftol": 1e-12, "gtol": 1e-8},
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
    out_val = None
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
    else:
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out_val = center_layout(old_res[0]).tolist()
            cache[key] = out_val
        else:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            cache[key] = out_val

    if out_val is None:
        g = center_layout(grid_layout(nv))
        out_val = g.tolist()
        cache[key] = out_val

    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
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
                    "cold_start": cold,
                    "final_best_side": layout_side(val) if val else None,
                    "elapsed": time.time() - PROCESS_START,
                }
            )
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

    def accept_candidate(cand, phase_name):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception as error:
            record_exception("accept_prepare", error)
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        s_candidate = layout_side(arr)
        if s_candidate >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            bump_phase(phase_name, accepted=1)
            return True
        return False

    # Initial global rotation of incumbent or grid.
    try:
        if time_left() > 1.2:
            t0 = time.time()
            rot = best_global_rotation(best_layout, coarse=64 if n <= 220 else 40, fine=20)
            bump_phase("global_rotation", calls=1, valid=1, seconds=time.time() - t0)
            if layout_side(rot) < best_side - 1e-12:
                accept_candidate(rot, "global_rotation")
    except Exception as error:
        record_exception("initial_rotation", error)

    diverse = [best_layout.copy()]

    # New-primitive phase: corner/diagonal/block lattice constructions.
    new_end = PROCESS_START + max(2.55, 0.37 * WALL_BUDGET)
    templates = make_templates(n, rng)
    t_index = 0
    hs = h_candidates(n, best_side)
    build_count = 0

    while time.time() < new_end and time_left() > 0.6:
        if t_index >= len(templates):
            templates = make_templates(n, rng)
            t_index = 0
        kind, params, order_mode = templates[t_index]
        t_index += 1

        for H in hs:
            if time.time() >= new_end or time_left() < 0.5:
                break
            t0 = time.time()
            cand = construct_candidate(n, H, kind, params, order_mode)
            build_count += 1
            bump_phase(
                "constructive_lattice",
                calls=1,
                valid=0 if cand is None else 1,
                seconds=time.time() - t0,
            )
            if cand is None:
                continue

            side_c = layout_side(cand)
            if len(diverse) < 16:
                diverse.append(cand.copy())

            if side_c < best_side - 1e-9:
                accept_candidate(cand, "constructive_lattice")
            break

        if build_count > 2200 and time.time() > PROCESS_START + 2.0:
            break

    # Local search phase: shrink-relax and occasional L-BFGS-B compaction.
    attempt = 0
    fracs = [0.003, 0.006, 0.012, 0.020, 0.032, 0.050, 0.075, 0.110]
    while time_left() > 0.45 and attempt < 80:
        attempt += 1
        if attempt % 5 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.035 + 0.09 * rng.random())
        else:
            base = best_layout.copy()

        low = math.sqrt(float(n))
        gap = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-9:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - 0.25 * frac)
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        stop_at = min(
            PROCESS_START + WALL_BUDGET - 0.15,
            time.time() + max(0.20, min(0.42, time_left() * 0.28)),
        )
        t0 = time.time()
        cand = shrink_relax(
            base,
            target,
            rng,
            max_iter=64 if n <= 150 else 44,
            heat=0.0035 if attempt % 5 == 0 else 0.0,
            stop_at=stop_at,
        )
        bump_phase("shrink_relax", calls=1, valid=0 if cand is None else 1, seconds=time.time() - t0)
        if cand is not None:
            accept_candidate(cand, "shrink_relax")

        if time_left() > 1.05 and attempt % 3 == 0:
            low = math.sqrt(float(n))
            gap = max(0.0, best_side - low)
            target2 = best_side - max(0.0, gap) * (0.02 + 0.05 * rng.random())
            if target2 <= low + 1e-7:
                target2 = low + 1e-6
            if target2 < best_side - 1e-10:
                t0 = time.time()
                cand2 = penalty_compact(
                    best_layout,
                    n,
                    rng,
                    target2,
                    max_iter=18 if n <= 120 else 14,
                    stop_at=min(
                        PROCESS_START + WALL_BUDGET - 0.10,
                        time.time() + 0.48,
                    ),
                )
                bump_phase(
                    "penalty_compact",
                    calls=1,
                    valid=0 if cand2 is None else 1,
                    seconds=time.time() - t0,
                )
                if cand2 is not None:
                    accept_candidate(cand2, "penalty_compact")

        if best_side <= low + 1e-5:
            break
        if time_left() < 0.55:
            break

    # Final global rotation and final certification.
    try:
        if time_left() > 0.35:
            t0 = time.time()
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 220 else 64,
                fine=28 if n <= 220 else 16,
            )
            bump_phase("final_rotation", calls=1, valid=1, seconds=time.time() - t0)
            if layout_side(rot) < best_side - 1e-12:
                accept_candidate(rot, "final_rotation")
    except Exception as error:
        record_exception("final_rotation", error)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("clear_alarm", error)

    final = best_layout
    res = certify_candidate(n, final)
    if res is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        final = res[0] if res is not None else g
    else:
        final = res[0]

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
