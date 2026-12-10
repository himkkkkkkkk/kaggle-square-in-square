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

STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()

WALL_BUDGET = 6.80
HARD_BUDGET = 8.35


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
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
                return None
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
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))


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
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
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
        order = sorted(range(H), key=lambda i: (abs(i - (H - 1) / 2.0), i), reverse=True)
    for i in order[:rem]:
        counts[i] += 1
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
        def edge_score(ij):
            i, j = ij
            edge = min(i, j, k - 1 - i, k - 1 - j)
            return (edge, -(i + j), rng.random())

        order = sorted(cells, key=edge_score)
    elif variant % 4 == 2:
        def corner_score(ij):
            i, j = ij
            c = min(i + j, (k - 1 - i) + j, i + (k - 1 - j), (k - 1 - i) + (k - 1 - j))
            return (c, rng.random())

        order = sorted(cells, key=corner_score)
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


def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        pairs = None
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
    if n <= 260:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
        if len(first) == 0:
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
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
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


def _axis_cells_at_H(H):
    if H < 0.5 - 1e-12:
        return np.zeros((0, 2), dtype=float)
    pts = []
    max_k = int(2.0 * H) + 4
    for sx in (-1.0, 1.0):
        xs = []
        start = sx * (H - 0.5)
        for k in range(max_k):
            x = start - sx * k
            if abs(x) + 0.5 <= H + 1e-9:
                xs.append(x)
        for sy in (-1.0, 1.0):
            ys = []
            starty = sy * (H - 0.5)
            for k in range(max_k):
                y = starty - sy * k
                if abs(y) + 0.5 <= H + 1e-9:
                    ys.append(y)
            for x in xs:
                for y in ys:
                    pts.append((x, y))
    if not pts:
        return np.zeros((0, 2), dtype=float)
    arr = np.asarray(pts, dtype=float)
    key = np.round(arr, 8)
    _, idx = np.unique(key, axis=0, return_index=True)
    arr = arr[np.sort(idx)]
    return arr


def _greedy_axis_select(cand, need, order):
    if need <= 0:
        return np.zeros(0, dtype=int)
    sel_x = []
    sel_y = []
    selected = []
    for raw in order:
        idx = int(raw)
        x = float(cand[idx, 0])
        y = float(cand[idx, 1])
        if sel_x:
            ax = np.asarray(sel_x)
            ay = np.asarray(sel_y)
            conflict = np.any(
                (np.abs(ax - x) < 1.0 - 1e-7) & (np.abs(ay - y) < 1.0 - 1e-7)
            )
            if conflict:
                continue
        sel_x.append(x)
        sel_y.append(y)
        selected.append(idx)
        if len(selected) >= need:
            break
    return np.asarray(selected, dtype=int)


def build_band_at_H(n, H, theta, P, Q, padx, pady, two_patches=False, sel_mode=0, rng=None):
    if H <= 0.5 or P < 1 or Q < 1:
        return None
    s = P * Q
    if s > n:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H < hth + 1e-9:
        return None
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)

    rel = np.empty((s, 2), dtype=float)
    pos = 0
    for i in range(P):
        for j in range(Q):
            rel[pos, 0] = i * ux + j * vx
            rel[pos, 1] = i * uy + j * vy
            pos += 1
    minx = float(np.min(rel[:, 0]))
    miny = float(np.min(rel[:, 1]))
    base_x = -H + hth + float(padx) * H - minx
    base_y = -H + hth + float(pady) * H - miny
    strip_xy = rel + np.array([base_x, base_y], dtype=float)
    if np.any(np.abs(strip_xy[:, 0]) + hth > H + 1e-7):
        return None
    if np.any(np.abs(strip_xy[:, 1]) + hth > H + 1e-7):
        return None
    strip = np.column_stack([strip_xy, np.full(s, theta, dtype=float)])

    if two_patches and 2 * s <= n:
        upper = strip.copy()
        upper[:, 0] *= -1.0
        upper[:, 1] *= -1.0
        fit_upper = (
            np.all(np.abs(upper[:, 0]) + hth <= H + 1e-7)
            and np.all(np.abs(upper[:, 1]) + hth <= H + 1e-7)
        )
        if fit_upper:
            sep_cross = _batch_sep(
                strip[:, 0],
                strip[:, 1],
                strip[:, 2],
                upper,
            )
            if sep_cross.size == 0 or float(np.min(sep_cross)) >= -1e-7:
                strip = np.vstack([strip, upper])

    need = n - len(strip)
    if need < 0:
        return None
    if need == 0:
        return center_layout(wrap_angles(strip))

    cand = _axis_cells_at_H(H)
    if len(cand) < need:
        return None
    sep = _batch_sep(cand[:, 0], cand[:, 1], np.zeros(len(cand)), strip)
    if sep.shape[1]:
        keep = np.min(sep, axis=1) >= -1e-7
        cand = cand[keep]
    if len(cand) < need:
        return None

    modes = (sel_mode,) if sel_mode is not None else (0,)
    best_arr = None
    best_side = float("inf")
    for mode in modes:
        if mode == 0:
            sx = np.where(cand[:, 0] >= 0.0, 1.0, -1.0)
            sy = np.where(cand[:, 1] >= 0.0, 1.0, -1.0)
            score = np.maximum.reduce(
                [
                    cand[:, 0] + cand[:, 1],
                    -cand[:, 0] + cand[:, 1],
                    cand[:, 0] - cand[:, 1],
                    -cand[:, 0] - cand[:, 1],
                ]
            )
            order = np.argsort(-score)
        elif mode == 1:
            cenx = float(np.mean(strip[:, 0]))
            ceny = float(np.mean(strip[:, 1]))
            perp = np.abs((cand[:, 0] - cenx) * vx + (cand[:, 1] - ceny) * vy)
            order = np.argsort(-perp)
        elif mode == 2:
            score = cand[:, 1] * 1.7 + cand[:, 0] * 0.3
            order = np.argsort(-score)
        else:
            if rng is None:
                order = np.arange(len(cand))
            else:
                order = rng.permutation(len(cand))
        sel = _greedy_axis_select(cand, need, order)
        if len(sel) < need:
            continue
        axis_pts = np.column_stack([cand[sel, 0], cand[sel, 1], np.zeros(need, dtype=float)])
        arr = np.vstack([strip, axis_pts])
        if len(arr) != n or not np.all(np.isfinite(arr)):
            continue
        arr = center_layout(wrap_angles(arr))
        sd = layout_side(arr)
        if sd < best_side - 1e-12:
            best_side = sd
            best_arr = arr
    return best_arr


def auto_band(n, theta, P, Q, padx, pady, two_patches, rng, max_iter=14):
    if P < 1 or Q < 1 or P * Q >= n:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -math.sin(theta), math.cos(theta)
    range_x = (P - 1) * abs(ux) + (Q - 1) * abs(vx)
    range_y = (P - 1) * abs(uy) + (Q - 1) * abs(vy)
    denx = max(1e-6, 2.0 - float(padx))
    deny = max(1e-6, 2.0 - float(pady))
    hfit_x = (range_x + 2.0 * hth) / denx
    hfit_y = (range_y + 2.0 * hth) / deny
    h_lo = max(
        0.5 + 1e-9,
        hth + 1e-9,
        0.5 * math.sqrt(max(1, n)) * 0.94,
        hfit_x,
        hfit_y,
    )
    h_hi = max(
        h_lo + 0.25,
        0.5 * math.sqrt(max(1, n)) + 2.2,
        0.5 * max(P, Q) + 1.5,
        hfit_x + 1.0,
        hfit_y + 1.0,
    )
    feasible = None
    for _ in range(16):
        feasible = build_band_at_H(
            n, h_hi, theta, P, Q, padx, pady, two_patches, sel_mode=0, rng=rng
        )
        if feasible is not None:
            break
        h_hi += 0.9
    else:
        return None

    lo = h_lo
    hi = h_hi
    for _ in range(max(8, int(max_iter))):
        mid = 0.5 * (lo + hi)
        test = build_band_at_H(
            n, mid, theta, P, Q, padx, pady, two_patches, sel_mode=0, rng=rng
        )
        if test is not None:
            hi = mid
            feasible = test
        else:
            lo = mid

    best = None
    best_side = float("inf")
    for htest in (hi, hi * 1.0007, hi * 1.0025, h_hi):
        for mode in (0, 1, 2):
            arr = build_band_at_H(
                n, htest, theta, P, Q, padx, pady, two_patches, sel_mode=mode, rng=rng
            )
            if arr is None:
                continue
            sd = layout_side(arr)
            if sd < best_side - 1e-12:
                best_side = sd
                best = arr
    if best is None:
        return None
    return best, best_side


def band_templates(n):
    base = math.isqrt(n)
    pvals = sorted(
        {
            max(1, base + d)
            for d in range(-3, 8)
            if 1 <= base + d <= n
        }
    )
    qvals = [1, 2] if n < 28 else [1, 2, 3]
    thetas = [
        math.pi / 4.0,
        -math.pi / 4.0,
        0.44,
        -0.44,
        0.55,
        -0.55,
        0.78,
        -0.78,
        0.25,
        -0.25,
        0.66,
        -0.66,
        0.90,
        -0.90,
    ]
    pads = [(0.0, 0.0), (0.05, 0.04), (0.12, 0.09), (0.20, 0.15)]
    temps = []
    for p in pvals:
        for q in qvals:
            s = p * q
            if s >= n:
                continue
            for theta in thetas:
                hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
                ux, uy = math.cos(theta), math.sin(theta)
                vx, vy = -math.sin(theta), math.cos(theta)
                range_x = (p - 1) * abs(ux) + (q - 1) * abs(vx)
                range_y = (p - 1) * abs(uy) + (q - 1) * abs(vy)
                for padx, pady in pads:
                    hfit_x = (range_x + 2.0 * hth) / max(1e-6, 2.0 - padx)
                    hfit_y = (range_y + 2.0 * hth) / max(1e-6, 2.0 - pady)
                    est = max(
                        hfit_x,
                        hfit_y,
                        0.5 * math.sqrt(max(1, n - s)),
                    )
                    temps.append((est, theta, p, q, padx, pady, False))
    if n <= 90:
        for p in pvals[:6]:
            for q in (1, 2):
                s = p * q
                if 2 * s >= n:
                    continue
                for theta in (math.pi / 4.0, -math.pi / 4.0, 0.55, -0.55):
                    for padx, pady in ((0.02, 0.02), (0.10, 0.08)):
                        hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
                        est = max(
                            0.5 * math.sqrt(max(1, n - 2 * s)),
                            (p - 1) * abs(math.cos(theta)) * 0.5 + hth,
                        )
                        temps.append((est, theta, p, q, padx, pady, True))
    temps.sort(key=lambda x: x[0])
    return temps


@tracked_phase("band_generation")
def generate_band_seeds(n, rng, deadline, max_templates, initial_best):
    if n < 4:
        return []
    temps = band_templates(n)
    out = []
    calls = 0
    threshold = initial_best * 1.85 + 1.0
    for est, theta, p, q, padx, pady, two in temps:
        if calls >= max_templates:
            break
        if time.time() > deadline:
            break
        calls += 1
        res = auto_band(n, theta, p, q, padx, pady, two, rng, max_iter=12)
        if res is None:
            continue
        arr, side = res
        if side <= threshold:
            out.append((side, arr))
    out.sort(key=lambda item: item[0])
    if len(out) > 12:
        out = out[:12]
    return out


def pair_list(a, n, radius=1.90, max_pairs=120000):
    if n <= 70:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0 and n <= 160:
        return np.triu_indices(n, 1)
    return f, s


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
        gx = gx + np.bincount(first, weights=gxi, minlength=n) + np.bincount(
            second, weights=-gxi, minlength=n
        )
        gy = gy + np.bincount(first, weights=gyi, minlength=n) + np.bincount(
            second, weights=-gyi, minlength=n
        )
        gth = gth + np.bincount(first, weights=gthi, minlength=n) + np.bincount(
            second, weights=gthj, minlength=n
        )

    g = np.empty_like(z)
    g[0 : 3 * n : 3] = gx
    g[1 : 3 * n : 3] = gy
    g[2 : 3 * n : 3] = gth
    return F, g


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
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
        a[:, :2] *= float(target) / cur_side
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-9):
            return None

    first, second = pair_list(a, n)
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
        if time_left() < 0.05:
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


@tracked_phase("shrink_relax")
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
        if time_left() < 0.04:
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


@tracked_phase("lbfgsb_search")
def lbfgsb_search(seed, n, rng, stop_at=None):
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
        n_outer = 3
    elif n <= 150:
        n_outer = 2
    else:
        n_outer = 1
    for _ in range(n_outer):
        if time_left() < 0.50 or (stop_at is not None and time.time() > stop_at):
            break
        found = False
        if n <= 60:
            fracs = (0.90, 0.94, 0.97, 0.985, 0.993, 0.997)
        elif n <= 150:
            fracs = (0.95, 0.975, 0.988, 0.995, 0.998)
        else:
            fracs = (0.975, 0.990, 0.996)
        for frac in fracs:
            if time_left() < 0.45 or (stop_at is not None and time.time() > stop_at):
                break
            target = cur_side * frac
            cand = penalty_compact(
                cur,
                n,
                rng,
                target,
                max_iter=(60 if n <= 60 else 44 if n <= 150 else 30),
                stop_at=stop_at,
            )
            if cand is None:
                continue
            sd = layout_side(cand)
            if sd < cur_side - 1e-9 and is_overlap_free(cand, tol=5e-7):
                cur = cand
                cur_side = sd
                if sd < best_side - 1e-9:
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


def _valid_layout_for_n(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr, tol=1e-6):
        return None
    return arr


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
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out_val = center_layout(old_res[0]).tolist()
        else:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True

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
    try:
        best = layout_side(out_val) if out_val else None
    except Exception:
        best = None
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": best,
            "final_best_side": best,
            "valid_seeds": int(STATS.get("valid_seeds", 0)),
            "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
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

    STATS["n"] = n
    STATS["valid_seeds"] = 0
    STATS["accepted_improvements"] = 0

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
            arr = _valid_layout_for_n(n, best_layout)
            if arr is None:
                arr = center_layout(grid_layout(n))
            val = center_layout(arr).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update(
                {
                    "n": n,
                    "elapsed": time.time() - PROCESS_START,
                    "best_side": layout_side(val) if val else None,
                    "final_best_side": layout_side(val) if val else None,
                    "valid_seeds": int(STATS.get("valid_seeds", 0)),
                    "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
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

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 42,
                fine=18 if n <= 160 else 12,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    seed_pool = []
    diverse = []

    def ingest_seed(s, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            return None
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        if novel:
            st = phase_stats("novel_seed")
            st["calls"] += 1
            if is_overlap_free(arr, tol=1e-6):
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if len(diverse) < 18:
            diverse.append(arr.copy())
        if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
            accept(arr)
        if len(seed_pool) < 80:
            seed_pool.append(arr.copy())
        return arr

    try:
        ingest_seed(best_layout, novel=False)
        ingest_seed(center_layout(grid_layout(n)), novel=False)
        for v in range(3 if n <= 150 else 2):
            ingest_seed(row_stagger_seed(n, rng, v))
        for v in range(3 if n <= 150 else 2):
            ingest_seed(supergrid_seed(n, rng, v))
    except Exception as error:
        record_exception("simple_seed_phase", error)

    band_end = PROCESS_START + (2.55 if n >= 20 else 1.65)
    band_limit = 76 if n <= 60 else 64 if n <= 120 else 52
    try:
        if n >= 4 and time_left() > 1.0:
            bands = generate_band_seeds(
                n,
                rng,
                min(band_end, time.time() + max(0.4, time_left() - 3.2)),
                band_limit,
                best_side,
            )
            if bands:
                for _, arr in bands:
                    ingest_seed(arr)
    except Exception as error:
        record_exception("band_seed_phase", error)

    try:
        seed_pool.sort(key=lambda s: layout_side(s))
    except Exception:
        pass

    for s in seed_pool[:12]:
        if time_left() < 1.3:
            break
        if is_overlap_free(s, tol=1e-6) and layout_side(s) < best_side - 1e-9:
            accept(s)

    try:
        if time_left() > 1.05 and n <= 700:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 42,
                fine=16 if n <= 160 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("mid_rotation", error)

    if time_left() > 2.0 and n <= 200:
        for seed in seed_pool[:3]:
            if time_left() < 1.7:
                break
            target = best_side * (0.985 if n <= 80 else 0.992)
            cand = penalty_compact(
                seed,
                n,
                rng,
                target,
                max_iter=44 if n <= 100 else 30,
                stop_at=min(time.time() + 0.55, PROCESS_START + 5.6),
            )
            if cand is not None:
                accept(cand)
            if time_left() < 1.3:
                break

    max_lbfgs = 3 if n <= 100 else 2
    lbfgs_seeds = []
    for s in seed_pool:
        if len(lbfgs_seeds) >= max_lbfgs:
            break
        if is_overlap_free(s, tol=1e-6) and layout_side(s) < best_side * 1.6 + 1.0:
            lbfgs_seeds.append(s)
    if not lbfgs_seeds:
        lbfgs_seeds = [best_layout.copy()]

    for si, seed in enumerate(lbfgs_seeds):
        if time_left() < 1.15:
            break
        remain = max(1, len(lbfgs_seeds) - si)
        per = max(0.35, min(0.95, (time_left() - 0.85) / remain))
        stop_at = time.time() + per
        cand = lbfgsb_search(seed, n, rng, stop_at=stop_at)
        if cand is None:
            continue
        if n <= 180 and time_left() > 0.55:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=26 if n <= 110 else 20, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("lbfgs_rotation", error)
        if is_overlap_free(cand, tol=1e-7):
            accept(cand)
        if time_left() < 1.05:
            break

    try:
        if time_left() > 1.0 and n <= 700:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 36,
                fine=16 if n <= 160 else 8,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("pre_local_rotation", error)

    fracs = [0.05, 0.09, 0.14, 0.20, 0.27, 0.35, 0.44, 0.54, 0.64, 0.74, 0.84, 0.93]
    max_attempts = 52 if n <= 80 else 40 if n <= 140 else 30
    attempt = 0

    while time_left() > 0.78 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n) * 1.0001
        gap_total = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        if gap_total > 1e-10:
            target = best_side - gap_total * frac
        else:
            target = best_side * 0.9996
        if target <= low:
            target = low + 1e-7
        if target >= best_side - 1e-10:
            target = best_side * 0.9996

        if attempt % 5 == 0 and diverse:
            base = diverse[int(rng.integers(len(diverse)))].copy()
        elif attempt % 4 == 0 and seed_pool:
            base = seed_pool[int(rng.integers(min(len(seed_pool), 8)))].copy()
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.24, min(0.62, time_left() * 0.30))
        if n <= 80:
            heat = 0.010 if (attempt % 2 == 0) else 0.005 if (attempt % 3 == 0) else 0.0
        else:
            heat = 0.006 if (attempt % 3 == 0) else 0.0
        iters = 86 if n <= 120 else 62 if n <= 160 else 46
        cand = shrink_relax(
            base, target, rng, max_iter=iters, heat=heat, stop_at=stop_at
        )
        if cand is None and time_left() > 1.0:
            cand = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(44 if n <= 90 else 32 if n <= 155 else 22),
                stop_at=min(stop_at + 0.15, time.time() + 0.42),
            )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=5e-7):
            continue
        if n <= 175 and time_left() > 0.40:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=22 if n <= 120 else 16, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("attempt_rotation", error)
        accept(cand)
        if time_left() < 0.62:
            break

    try:
        if time_left() > 0.30:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 180 else 64,
                fine=32 if n <= 180 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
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
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        final = center_layout(res[0]) if res is not None else g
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
            key = str(n)
            old = cache.get(key)
            old_res = certify_candidate(n, old) if isinstance(old, list) else None
            if old_res is not None:
                final = center_layout(old_res[0])
            else:
                g = center_layout(grid_layout(n))
                gr = certify_candidate(n, g)
                final = center_layout(gr[0]) if gr is not None else g
            write_state(n, final, cache)
        except Exception as error2:
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
