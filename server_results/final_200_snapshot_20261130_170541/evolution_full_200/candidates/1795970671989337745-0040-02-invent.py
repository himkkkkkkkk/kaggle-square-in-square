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


def mark_phase(name, calls=0, valid=0, accepted=0, seconds=0.0):
    st = phase_stats(name)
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
    arr = np.array(pts, dtype=float)
    return center_layout(wrap_angles(arr))


def random_seed(n, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    r = 0.62 * math.sqrt(max(1, n))
    arr = np.column_stack(
        [
            rng.uniform(-r, r, n),
            rng.uniform(-r, r, n),
            rng.uniform(-math.pi / 4.0, math.pi / 4.0, n),
        ]
    )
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


def diag_band_build_at_H(n, H, p, q, fx, fy, sel_mode, axis_off):
    if n <= 0 or p < 1 or q < 1 or p * q > n:
        return None
    s = 1.0 / math.sqrt(2.0)
    h = s
    if H <= h + 1e-9:
        return None
    ii, jj = np.meshgrid(np.arange(p), np.arange(q), indexing="ij")
    rx = (ii + jj).astype(float).ravel() * s
    ry = (jj - ii).astype(float).ravel() * s
    minx, maxx = float(rx.min()), float(rx.max())
    miny, maxy = float(ry.min()), float(ry.max())
    lo_x = -H + h - minx
    hi_x = H - h - maxx
    lo_y = -H + h - miny
    hi_y = H - h - maxy
    if lo_x > hi_x + 1e-12 or lo_y > hi_y + 1e-12:
        return None
    bx = lo_x + float(fx) * (hi_x - lo_x)
    by = lo_y + float(fy) * (hi_y - lo_y)
    rots = np.column_stack(
        [rx + bx, ry + by, np.full(len(rx), math.pi / 4.0, dtype=float)]
    )
    need = int(n - len(rots))
    if need < 0:
        return None
    if need == 0:
        arr = rots
    else:
        amp = H - 0.5
        if amp < -1e-9:
            return None
        offx, offy = float(axis_off[0]), float(axis_off[1])
        imin = int(math.ceil(-amp - offx - 1e-12))
        imax = int(math.floor(amp - offx + 1e-12))
        jmin = int(math.ceil(-amp - offy - 1e-12))
        jmax = int(math.floor(amp - offy + 1e-12))
        if imin > imax or jmin > jmax:
            return None
        xs = np.arange(imin, imax + 1, dtype=float) + offx
        ys = np.arange(jmin, jmax + 1, dtype=float) + offy
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        axx = X.ravel()
        axy = Y.ravel()
        if len(rots):
            sep = _batch_sep(axx, axy, np.zeros(len(axx)), rots)
            if sep.shape[1]:
                keep = np.min(sep, axis=1) >= -1e-7
                axx = axx[keep]
                axy = axy[keep]
        if len(axx) < need:
            return None
        if sel_mode == 0:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 1:
            score = -(np.abs(axx) + np.abs(axy))
        elif sel_mode == 2:
            score = -(np.abs(axx + axy))
        elif sel_mode == 3:
            score = -(np.abs(axx - axy))
        else:
            score = 0.7 * axx + 0.3 * axy
        score = score + 1e-9 * (0.123 * axx + 0.456 * axy)
        order = np.argsort(score)[:need]
        axis = np.column_stack([axx[order], axy[order], np.zeros(need, dtype=float)])
        arr = np.vstack([rots, axis])
    arr = center_layout(wrap_angles(arr))
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if max_overlap_layout(arr) > 5e-6:
        return None
    return arr


def diag_seed_for(n, p, q, fx, fy, sel_mode, axis_off, deadline):
    hi = max(1.0, 0.65 * math.sqrt(max(1, n)) + 2.0)
    best = None
    for _ in range(6):
        if time.time() > deadline:
            return None
        arr = diag_band_build_at_H(n, hi, p, q, fx, fy, sel_mode, axis_off)
        if arr is not None:
            best = arr
            break
        hi *= 1.35
    if best is None:
        return None
    lo = max(0.45, 0.28 * math.sqrt(max(1, n)))
    if lo >= hi:
        lo = 0.5 * hi
    for _ in range(11):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        cand = diag_band_build_at_H(n, mid, p, q, fx, fy, sel_mode, axis_off)
        if cand is not None:
            hi = mid
            best = cand
        else:
            lo = mid
    return best


def generate_diag_seeds(n, rng, deadline, limit=10):
    started = time.time()
    pairs = []
    maxp = min(18, n)
    sum_lim = max(8, min(28, int(2 + 1.45 * math.sqrt(max(1, n)))))
    for p in range(1, maxp + 1):
        for q in range(1, min(18, n // p) + 1):
            if p + q > sum_lim:
                continue
            pairs.append((p, q, p * q))
    if not pairs:
        return []
    pairs.sort(
        key=lambda t: (
            abs(t[2] / float(max(1, n)) - 0.21),
            0.04 * abs(t[0] - t[1]),
            t[0] + t[1],
        )
    )
    selected = list(pairs[:18])
    for p in range(2, 17):
        if p > n:
            continue
        q = int(round(0.18 * n / float(max(1, p))))
        q = max(1, min(18, q, n // p))
        if p + q <= sum_lim and not any(pp == p and qq == q for pp, qq, _ in selected):
            selected.append((p, q, p * q))
    rng.shuffle(pairs)
    for item in pairs:
        if len(selected) >= 34:
            break
        if not any(pp == item[0] and qq == item[1] for pp, qq, _ in selected):
            selected.append(item)
    offs = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
    configs = []
    for idx, (p, q, area) in enumerate(selected):
        configs.append((p, q, 0.5, 0.5, 0, offs[0]))
        if idx < 16:
            configs.append(
                (
                    p,
                    q,
                    float(rng.uniform(0.36, 0.64)),
                    float(rng.uniform(0.36, 0.64)),
                    int(rng.integers(0, 4)),
                    offs[int(rng.integers(0, len(offs)))],
                )
            )
        if idx % 4 == 0:
            configs.append(
                (
                    p,
                    q,
                    float(rng.uniform(0.28, 0.72)),
                    float(rng.uniform(0.28, 0.72)),
                    int(rng.integers(0, 4)),
                    offs[0],
                )
            )
    seeds = []
    for p, q, fx, fy, mode, off in configs:
        if time.time() > deadline:
            break
        arr = diag_seed_for(n, p, q, fx, fy, mode, off, deadline)
        if arr is not None:
            sd = layout_side(arr)
            if np.isfinite(sd):
                seeds.append((sd, arr))
    seeds.sort(key=lambda item: item[0])
    mark_phase(
        "diagonal_band",
        calls=len(configs),
        valid=len(seeds),
        seconds=time.time() - started,
    )
    return seeds[:limit]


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
            kmax == 0, dx * vix + dy * viy, np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0)
        )
        dproj_dth_j = np.where(
            kmax == 2, dx * vjx + dy * vjy, np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0)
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


def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
    started = time.time()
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
    mark_phase("penalty_compact", calls=1, valid=1, seconds=time.time() - started)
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
    started = time.time()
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
                mark_phase("shrink_relax", calls=1, valid=1, seconds=time.time() - started)
                return center_layout(wrap_angles(a))
            continue
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
                mark_phase("shrink_relax", calls=1, valid=1, seconds=time.time() - started)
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
        mark_phase("shrink_relax", calls=1, valid=1, seconds=time.time() - started)
        return center_layout(wrap_angles(a))
    mark_phase("shrink_relax", calls=1, valid=0, seconds=time.time() - started)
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

    new_res = certify_candidate(nv, arr) if arr is not None else None
    old = cache.get(key)
    old_res = certify_candidate(nv, old) if isinstance(old, list) else None

    if old_res is not None and (new_res is None or old_res[1] <= new_res[1] + 1e-12):
        out_val = center_layout(old_res[0]).tolist()
        cache[key] = out_val
    elif new_res is not None:
        out_val = center_layout(new_res[0]).tolist()
        cache[key] = out_val
    else:
        try:
            g = center_layout(grid_layout(nv))
            gr = certify_candidate(nv, g)
            out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
        except Exception as error:
            record_exception("write_state_grid", error)
            out_val = []
        cache[key] = out_val

    _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    best = layout_side(out_val) if out_val else None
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
            arr = best_layout if best_layout is not None else center_layout(grid_layout(n))
            write_state(n, arr, cache)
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
        st = phase_stats("accept")
        st["calls"] += 1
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
            st["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    raw_pool = []

    def consider(seed, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
        except Exception:
            return None
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        if len(raw_pool) < 90:
            raw_pool.append(arr.copy())
        if is_overlap_free(arr, tol=1e-6):
            if novel:
                st = phase_stats("valid_seed")
                st["calls"] += 1
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
            if layout_side(arr) < best_side - 1e-9:
                accept(arr)
        return arr

    try:
        rot0 = best_global_rotation(
            best_layout, coarse=64 if n <= 160 else 42, fine=18 if n <= 160 else 12
        )
        if layout_side(rot0) < best_side - 1e-12:
            accept(rot0)
    except Exception as error:
        record_exception("initial_rotation", error)

    consider(best_layout, novel=False)
    consider(center_layout(grid_layout(n)), novel=False)

    novel_deadline = PROCESS_START + 0.42 * WALL_BUDGET

    try:
        seeds = generate_diag_seeds(n, rng, novel_deadline, limit=12)
        for _, arr in seeds:
            consider(arr)
    except Exception as error:
        record_exception("diagonal_band_generation", error)

    try:
        nvar = 4 if n <= 150 else 3
        for v in range(nvar):
            consider(row_stagger_seed(n, rng, v))
        for v in range(nvar):
            consider(supergrid_seed(n, rng, v))
        for v in range(3 if n <= 130 else 2):
            consider(pinwheel_seed(n, rng, v))
        if n <= 80:
            for _ in range(4):
                consider(perturb_layout(best_layout, rng, 0.08 + 0.14 * rng.random()))
        if n <= 50 and time_left() > 2.6:
            for _ in range(3):
                consider(random_seed(n, rng), novel=False)
    except Exception as error:
        record_exception("structural_seed_phase", error)

    try:
        raw_pool.sort(key=lambda a: layout_side(a))
    except Exception:
        pass

    top_rot = list(raw_pool[: min(14, len(raw_pool))])
    for s in top_rot:
        if time_left() < 1.05:
            break
        try:
            rot = best_global_rotation(
                s, coarse=48 if n <= 160 else 32, fine=12 if n <= 160 else 8
            )
            if layout_side(rot) < layout_side(s) - 1e-12:
                consider(rot, novel=False)
        except Exception as error:
            record_exception("seed_rotation", error)

    try:
        raw_pool.sort(key=lambda a: layout_side(a))
    except Exception:
        pass

    low = max(1.0, math.sqrt(max(1, n)) * 1.0001)
    fracs = [0.05, 0.09, 0.14, 0.20, 0.27, 0.35, 0.46, 0.58, 0.70, 0.82, 0.92]
    max_attempts = 10 if n <= 80 else 7 if n <= 160 else 5
    attempt = 0

    while time_left() > 0.78 and attempt < max_attempts:
        attempt += 1
        if best_side <= low + 1e-9:
            break
        gap = max(1e-9, best_side - low)
        frac = fracs[attempt % len(fracs)]
        target = best_side - gap * frac
        if target < low:
            target = low + 1e-7
        if target >= best_side - 1e-10:
            target = best_side * 0.9996

        if attempt % 4 == 0 and raw_pool:
            idx = int(rng.integers(min(len(raw_pool), 10)))
            base = raw_pool[idx].copy()
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng, 0.04 + 0.10 * rng.random())
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.26, min(0.74, time_left() * 0.34))
        cand = None
        if time_left() > 1.15:
            heat = 0.008 if (attempt % 2 == 0) else 0.0
            cand = shrink_relax(
                base,
                target,
                rng,
                max_iter=92 if n <= 120 else 64 if n <= 160 else 48,
                heat=heat,
                stop_at=stop_at,
            )
        if cand is None and time_left() > 0.82:
            cand = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(44 if n <= 90 else 32 if n <= 155 else 22),
                stop_at=min(stop_at + 0.16, time.time() + 0.48),
            )
        if cand is None:
            continue
        if not is_overlap_free(cand, tol=5e-7):
            continue
        if n <= 175 and time_left() > 0.42:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=24 if n <= 120 else 18, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("attempt_rotation", error)
        accept(cand)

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
