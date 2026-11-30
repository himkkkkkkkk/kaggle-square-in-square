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
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 7.9
HARD_BUDGET = 9.3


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


def track(name, fn, *args, **kwargs):
    st = phase_stats(name)
    st["calls"] += 1
    t0 = time.time()
    try:
        out = fn(*args, **kwargs)
        if out is not None:
            st["valid"] += 1
        return out
    except Exception as error:
        record_exception(name, error)
        return None
    finally:
        st["seconds"] += time.time() - t0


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


def neighbor_pairs(layout, radius=1.55, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 260:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        pairs = None
    if pairs is None or len(pairs) == 0:
        return np.triu_indices(n, 1)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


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


def gen_patch_indices(rows, cols, mask_type):
    idx = []
    if mask_type == 0:
        for i in range(rows):
            for j in range(cols):
                idx.append((i, j))
    elif mask_type == 1:
        cr = 0.5 * (rows - 1)
        cc = 0.5 * (cols - 1)
        rad = 0.5 * max(rows, cols)
        for i in range(rows):
            for j in range(cols):
                if abs(i - cr) + abs(j - cc) <= rad + 1e-9:
                    idx.append((i, j))
    elif mask_type == 2:
        for i in range(rows):
            for j in range(cols):
                if i + j < rows:
                    idx.append((i, j))
    return idx


def build_patch_at_H(n, H, spec, rng):
    theta = float(spec["theta"])
    rows = int(spec["rows"])
    cols = int(spec["cols"])
    mask = int(spec["mask"])
    fill = int(spec["fill"])
    ox, oy = spec["offset"]
    anchor = spec["anchor"]
    two = bool(spec["two"])

    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H < max(0.5, h) - 1e-12:
        return None

    idx = gen_patch_indices(rows, cols, mask)
    if not idx:
        return None

    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    pts = np.array([[i * ux + j * vx, i * uy + j * vy] for i, j in idx], dtype=float)
    if len(pts) == 0:
        return None

    if two:
        mir = -pts
        pa = np.column_stack([pts, np.full(len(pts), theta)])
        sep = _batch_sep(
            mir[:, 0], mir[:, 1], np.full(len(mir), theta), pa
        )
        if sep.size == 0 or np.min(sep) >= -1e-7:
            pts = np.vstack([pts, mir])

    mnx, mxx = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    mny, mxy = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    pts[:, 0] -= 0.5 * (mnx + mxx)
    pts[:, 1] -= 0.5 * (mny + mxy)
    w = mxx - mnx
    hgt = mxy - mny

    lo_x = -H + h + 0.5 * w
    hi_x = H - h - 0.5 * w
    lo_y = -H + h + 0.5 * hgt
    hi_y = H - h - 0.5 * hgt
    if lo_x > hi_x + 1e-9 or lo_y > hi_y + 1e-9:
        return None

    def clip_mid(v, lo, hi):
        return min(max(v, lo), hi)

    mid_x = clip_mid(0.0, lo_x, hi_x)
    mid_y = clip_mid(0.0, lo_y, hi_y)

    if anchor == "center":
        cx, cy = mid_x, mid_y
    elif anchor == "left":
        cx, cy = lo_x, mid_y
    elif anchor == "right":
        cx, cy = hi_x, mid_y
    elif anchor == "bottom":
        cx, cy = mid_x, lo_y
    elif anchor == "top":
        cx, cy = mid_x, hi_y
    elif anchor == "lb":
        cx, cy = lo_x, lo_y
    elif anchor == "rb":
        cx, cy = hi_x, lo_y
    elif anchor == "lt":
        cx, cy = lo_x, hi_y
    elif anchor == "rt":
        cx, cy = hi_x, hi_y
    else:
        cx, cy = mid_x, mid_y

    pts[:, 0] += cx
    pts[:, 1] += cy
    tol = 1e-8
    if np.any(np.abs(pts[:, 0]) + h > H + tol) or np.any(
        np.abs(pts[:, 1]) + h > H + tol
    ):
        return None

    R = len(pts)
    if R > n:
        return None
    patch_arr = np.column_stack([pts, np.full(R, theta)])

    ax_lo_x = -H + 0.5
    ax_hi_x = H - 0.5
    ax_lo_y = -H + 0.5
    ax_hi_y = H - 0.5
    if ax_lo_x > ax_hi_x + 1e-12 or ax_lo_y > ax_hi_y + 1e-12:
        return None

    imin = int(math.ceil(ax_lo_x - ox - 1e-12))
    imax = int(math.floor(ax_hi_x - ox + 1e-12))
    jmin = int(math.ceil(ax_lo_y - oy - 1e-12))
    jmax = int(math.floor(ax_hi_y - oy + 1e-12))
    if imin > imax or jmin > jmax:
        return None

    xs = np.arange(imin, imax + 1, dtype=float) + ox
    ys = np.arange(jmin, jmax + 1, dtype=float) + oy
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()

    if R > 0 and len(axx) > 0:
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), patch_arr)
        keep = np.min(sep, axis=1) >= -1e-7
        axx = axx[keep]
        axy = axy[keep]
        if len(axx) == 0:
            if R == n:
                return center_layout(wrap_angles(patch_arr))
            return None

    need = n - R
    if need < 0 or len(axx) < need:
        return None

    if need > 0:
        if fill == 0:
            score = np.minimum(np.abs(axx), np.abs(axy))
        elif fill == 1:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif fill == 2:
            score = axx * axx + axy * axy
        elif fill == 3:
            score = -axx - axy
        elif fill == 4:
            score = axx - axy
        elif fill == 5:
            score = -axx + axy
        elif fill == 6:
            score = axx + axy
        else:
            score = rng.random(len(axx))

        if fill == 7:
            order = rng.permutation(len(axx))[:need]
        else:
            order = np.argsort(score)[-need:]
        axis_pts = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
        arr = np.vstack([patch_arr, axis_pts]) if R > 0 else axis_pts
    else:
        arr = patch_arr

    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_patch_search(n, spec, rng, deadline):
    if time.time() > deadline:
        return None
    theta = float(spec["theta"])
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    lo = max(0.5, h, math.sqrt(max(1, n)) * 0.5)
    hi = max(lo + 0.5, 0.5 * math.ceil(math.sqrt(max(1, n))) + 1.0)

    cand = None
    for _ in range(12):
        if time.time() > deadline:
            return None
        cand = build_patch_at_H(n, hi, spec, rng)
        if cand is not None:
            break
        hi *= 1.3
    if cand is None:
        return None

    best = cand
    best_side = layout_side(cand)
    for _ in range(9):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        c = build_patch_at_H(n, mid, spec, rng)
        if c is not None:
            s = layout_side(c)
            if s < best_side - 1e-12:
                best, best_side = c, s
            hi = mid
        else:
            lo = mid
    return best


def candidate_specs(n, rng):
    if n <= 0:
        return
    s = max(1, int(round(math.sqrt(max(1, n) * 0.52))))

    def spec(theta, rows, cols, mask, fill, off, anchor="center", two=False):
        return {
            "theta": float(theta),
            "rows": int(rows),
            "cols": int(cols),
            "mask": int(mask),
            "fill": int(fill),
            "offset": (float(off[0]), float(off[1])),
            "anchor": str(anchor),
            "two": bool(two),
        }

    size_opts = sorted(
        set(
            [
                max(1, s - 2),
                max(1, s - 1),
                s,
                s + 1,
                s + 2,
                max(1, int(math.sqrt(max(1, n)))),
            ]
        )
    )

    for rows in size_opts:
        for cols in size_opts:
            if rows * cols < max(1, int(0.12 * n)) or rows * cols > n:
                continue
            for fill in [0, 1, 2, 3, 4, 5, 6]:
                yield spec(math.pi / 4.0, rows, cols, 0, fill, (0.0, 0.0), "center", False)

    for fill in [0, 1, 2]:
        for rows in [s, s - 1, s + 1]:
            for cols in [s, s - 1, s + 1]:
                if rows < 1 or cols < 1 or rows * cols > n:
                    continue
                yield spec(math.pi / 4.0, rows, cols, 0, fill, (0.5, 0.5), "center", False)

    for fill in [0, 1, 2, 3]:
        for rows in [s, s - 1, s + 1, s + 2]:
            for cols in [s, s - 1, s + 1, s + 2]:
                if rows < 2 or cols < 2 or rows * cols > n:
                    continue
                yield spec(math.pi / 4.0, rows, cols, 1, fill, (0.0, 0.0), "center", False)

    for theta in [1.16507, -1.16507, 0.6, -0.6, 0.78, -0.78]:
        for fill in [0, 1, 2]:
            for rows in [s, s - 1, s + 1]:
                for cols in [s, s - 1, s + 1]:
                    if rows < 1 or cols < 1 or rows * cols > n:
                        continue
                    yield spec(theta, rows, cols, 0, fill, (0.0, 0.0), "center", False)

    for theta in [math.pi / 4.0, -math.pi / 4.0]:
        for fill in [0, 1]:
            for rows in [s - 1, s, s + 1]:
                for cols in [s - 1, s, s + 1]:
                    if rows < 1 or cols < 1:
                        continue
                    if 2 * rows * cols > n or 2 * rows * cols < max(1, int(0.15 * n)):
                        continue
                    yield spec(theta, rows, cols, 0, fill, (0.0, 0.0), "center", True)

    for anchor in ["left", "right", "top", "bottom", "lb", "rb", "lt", "rt"]:
        for fill in [0, 1, 2]:
            for rows in [s, s + 1]:
                for cols in [s, s + 1]:
                    if rows * cols > n:
                        continue
                    yield spec(math.pi / 4.0, rows, cols, 0, fill, (0.0, 0.0), anchor, False)

    for _ in range(60):
        theta = [
            math.pi / 4.0,
            -math.pi / 4.0,
            1.16507,
            -1.16507,
            0.6,
            -0.6,
            0.78,
            -0.78,
        ][int(rng.integers(0, 8))]
        rows = int(rng.integers(1, max(2, int(math.sqrt(max(1, n))) + 3)))
        cols = int(rng.integers(1, max(2, int(math.sqrt(max(1, n))) + 3)))
        if rows * cols > n:
            continue
        fill = int(rng.integers(0, 8))
        off = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)][
            int(rng.integers(0, 4))
        ]
        anchor = ["center", "left", "right", "top", "bottom"][
            int(rng.integers(0, 5))
        ]
        two = bool(rng.integers(0, 2)) and (2 * rows * cols <= n)
        yield spec(theta, rows, cols, 0, fill, off, anchor, two)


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


def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target < 1.41421356237 and n > 1:
        return None
    hmax = 0.5 * float(
        np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    )
    if target < 2.0 * hmax + 1e-7:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        scale = float(target) / cur_side
        a[:, :2] *= scale
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (
            np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2]))
        )
        if np.any(hvec > 0.5 * target + 1e-9):
            return None

    if n <= 260:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.90, max_pairs=180000)
        if len(first) == 0 and n > 1:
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

    stages = (60.0, 600.0, 6000.0)
    for rho in stages:
        if time_left() < 0.03:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(12, iters // 2)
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
    for it in range(int(max_iter)):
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
            disp[:, d] = (
                np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=len(a))
                - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a))
            )
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(
            f2, minlength=len(a)
        )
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


def random_layout(n, L, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    half = 0.5 * float(L)
    angles = rng.uniform(-math.pi / 4.0, math.pi / 4.0, size=n)
    h = 0.5 * (np.abs(np.cos(angles)) + np.abs(np.sin(angles)))
    bad = h > half + 1e-9
    if np.any(bad):
        angles[bad] = 0.0
        h = 0.5 * (np.abs(np.cos(angles)) + np.abs(np.sin(angles)))
    x = rng.uniform(-half + h, half - h)
    y = rng.uniform(-half + h, half - h)
    return np.column_stack([x, y, angles])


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
                arr = old_res[0]
                side = old_res[1]
        if better:
            cache[key] = center_layout(arr).tolist()
        out_val = cache.get(key)
    else:
        if key not in cache:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = (
                    center_layout(gr[0]).tolist() if gr is not None else g.tolist()
                )
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
        else:
            out_val = cache.get(key)

    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
        except Exception as error:
            record_exception("write_state_none", error)
            out_val = []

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
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

    def accept(cand):
        nonlocal best_layout, best_side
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
        if not is_overlap_free(arr, tol=1e-7):
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            phase_stats("accept")["accepted"] += 1
            return True
        return False

    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if (
                arr.ndim == 2
                and arr.shape == (n, 3)
                and np.all(np.isfinite(arr))
            ):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS["best_side"] = layout_side(val)
            STATS["elapsed"] = time.time() - PROCESS_START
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

    try:
        rot = track(
            "initial_rotation",
            best_global_rotation,
            best_layout,
            coarse=64 if n <= 400 else 36,
            fine=18 if n <= 400 else 10,
        )
        if rot is not None:
            accept(rot)
    except Exception as error:
        record_exception("initial_rotation_outer", error)

    seeds = [best_layout.copy()]
    seen = set()
    construct_deadline = PROCESS_START + max(
        1.2, min(3.2, 0.35 * WALL_BUDGET)
    )

    for spec in candidate_specs(n, rng):
        if time.time() > construct_deadline or time_left() < 1.0:
            break
        skey = (
            round(spec["theta"], 10),
            spec["rows"],
            spec["cols"],
            spec["mask"],
            spec["fill"],
            spec["offset"],
            spec["anchor"],
            spec["two"],
        )
        if skey in seen:
            continue
        seen.add(skey)
        cand = track(
            "construct_patch",
            build_patch_search,
            n,
            spec,
            rng,
            construct_deadline,
        )
        if cand is not None:
            cs = layout_side(cand)
            if cs < best_side + 0.75 and len(seeds) < 10:
                seeds.append(cand.copy())
            accept(cand)
        if time_left() < 0.9:
            break

    local_deadline = PROCESS_START + WALL_BUDGET
    attempt = 0
    max_attempts = 24 if n <= 30 else 14 if n <= 100 else 8
    fracs = [0.005, 0.01, 0.02, 0.04, 0.08, 0.13, 0.19, 0.27, 0.36]

    while time_left() > 0.75 and attempt < max_attempts:
        attempt += 1
        base = best_layout.copy()
        if attempt % 4 == 0 and len(seeds) > 1:
            base = seeds[int(rng.integers(0, len(seeds)))].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.04 + 0.10 * rng.random())

        low = math.sqrt(n)
        gap = max(1e-6, best_side - low)
        frac = fracs[attempt % len(fracs)]
        target = best_side - gap * frac
        if target <= low + 1e-7:
            target = low + 1e-6
        if target >= best_side - 1e-10:
            target = best_side * 0.9992

        stop_at = min(local_deadline, time.time() + 0.45)
        cand = track(
            "penalty_compact",
            penalty_compact,
            base,
            n,
            rng,
            target,
            max_iter=42 if n <= 80 else 30 if n <= 160 else 22,
            stop_at=stop_at,
        )
        if cand is not None:
            accept(cand)

        if time_left() < 0.7:
            break

        cand = track(
            "shrink_relax",
            shrink_relax,
            base,
            target,
            rng,
            max_iter=80 if n <= 250 else 52,
            heat=0.006 if attempt % 3 == 0 else 0.0,
            stop_at=min(local_deadline, time.time() + 0.35),
        )
        if cand is not None:
            accept(cand)

    if n <= 18 and time_left() > 0.9:
        extra = 0
        while time_left() > 0.85 and extra < 20:
            extra += 1
            low = math.sqrt(n)
            L = best_side * (1.0 - rng.uniform(0.01, 0.22))
            if L <= low + 1e-6:
                L = low + 1e-4
            base = random_layout(n, L, rng)
            cand = track(
                "small_random",
                penalty_compact,
                base,
                n,
                rng,
                L,
                max_iter=30,
                stop_at=min(local_deadline, time.time() + 0.28),
            )
            if cand is not None:
                accept(cand)

    if time_left() > 0.35:
        rot = track(
            "final_rotation",
            best_global_rotation,
            best_layout,
            coarse=128 if n <= 220 else 64,
            fine=32 if n <= 220 else 14,
        )
        if rot is not None:
            accept(rot)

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
