import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.35
START_TIME = time.time()
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8
LOCAL_N_MAX = 360


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(a):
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
    minx, maxx, miny, maxy = bounds(a)
    return float(max(maxx - minx, maxy - miny))


def center_layout(layout):
    a = np.asarray(layout, dtype=float).copy()
    if a.ndim != 2 or len(a) == 0:
        return a
    minx, maxx, miny, maxy = bounds(a)
    a[:, 0] -= 0.5 * (minx + maxx)
    a[:, 1] -= 0.5 * (miny + maxy)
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


def best_global_rotation(layout, coarse=96, fine=24):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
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
    best_angle, best_side = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8 if cnum >= 64 else 3)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda a: rotated_side(arr, float(a)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 48},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_side - 1e-13:
                best_side, best_angle = s_test, a_test
    for a in np.linspace(best_angle - span, best_angle + span,
                         max(4, int(fine)), endpoint=True):
        s = rotated_side(arr, float(a))
        if s < best_side - 1e-13:
            best_side, best_angle = s, float(a)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    return center_layout(arr)


def _vertex_coords(layout):
    arr = np.asarray(layout, dtype=float)
    if len(arr) == 0:
        return np.array([]), np.array([])
    c, s = np.cos(arr[:, 2]), np.sin(arr[:, 2])
    xs, ys = [], []
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            xs.append(arr[:, 0] + 0.5 * (a * c - b * s))
            ys.append(arr[:, 1] + 0.5 * (a * s + b * c))
    return np.concatenate(xs), np.concatenate(ys)


def l1_min_radius(layout):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) == 0:
        return 0.0
    X, Y = _vertex_coords(arr)
    U, V = X + Y, X - Y
    return float(0.5 * max(U.max() - U.min(), V.max() - V.min()))


def center_l1(layout):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) == 0:
        return arr, 0.0
    X, Y = _vertex_coords(arr)
    U, V = X + Y, X - Y
    uc = 0.5 * (U.min() + U.max())
    vc = 0.5 * (V.min() + V.max())
    arr[:, 0] -= 0.5 * (uc + vc)
    arr[:, 1] -= 0.5 * (uc - vc)
    return arr, float(0.5 * max(U.max() - U.min(), V.max() - V.min()))


def best_l1_rotation(layout, coarse=48, fine=16):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return rotate_layout(arr, math.pi / 4.0) if len(arr) == 1 else arr
    cn = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cn, endpoint=False)
    vals = np.array([l1_min_radius(rotate_layout(arr, float(a))) for a in angles])
    order = np.argsort(vals)
    minima = [
        i for i in range(cn)
        if vals[i] <= vals[(i - 1) % cn] + 1e-12
        and vals[i] <= vals[(i + 1) % cn] + 1e-12
    ]
    minima = sorted(minima or [int(order[0])], key=lambda i: vals[i])
    span = math.pi / (2.0 * cn)
    ba, bv = float(angles[int(order[0])]), float(vals[int(order[0])])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            r = minimize_scalar(lambda v: l1_min_radius(rotate_layout(arr, float(v))),
                                bounds=(a0 - span, a0 + span), method="bounded",
                                options={"xatol": 1e-12, "maxiter": 40})
            ar, sr = float(r.x), float(r.fun)
        except Exception:
            ar, sr = a0, float(vals[idx])
        for at, st in ((ar, sr), (a0, float(vals[idx]))):
            if st < bv - 1e-13:
                bv, ba = st, at
    for v in np.linspace(ba - span, ba + span, max(4, int(fine)), endpoint=True):
        s = l1_min_radius(rotate_layout(arr, float(v)))
        if s < bv - 1e-13:
            bv, ba = s, float(v)
    return rotate_layout(arr, ba)


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=40000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        return np.array([], dtype=int), np.array([], dtype=int)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


def _pair_terms(x, y, c, s, first, second):
    ci, si, cj, sj = c[first], s[first], c[second], s[second]
    ui = np.stack((ci, si), axis=1)
    vi = np.stack((-si, ci), axis=1)
    uj = np.stack((cj, sj), axis=1)
    vj = np.stack((-sj, cj), axis=1)
    axes = np.stack((ui, vi, uj, vj), axis=1)
    dui = np.sum(axes * ui[:, None, :], axis=2)
    dvi = np.sum(axes * vi[:, None, :], axis=2)
    duj = np.sum(axes * uj[:, None, :], axis=2)
    dvj = np.sum(axes * vj[:, None, :], axis=2)
    hi = 0.5 * (np.abs(dui) + np.abs(dvi))
    hj = 0.5 * (np.abs(duj) + np.abs(dvj))
    delta = np.stack((x[first] - x[second], y[first] - y[second]), axis=1)
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    sep = hi + hj - np.abs(dot_d)
    return axes, delta, dui, dvi, duj, dvj, hi, hj, dot_d, sep


def max_overlap(layout, first, second):
    a = np.asarray(layout, dtype=float)
    if len(a) <= 1 or len(first) == 0:
        return -1.0
    th = a[:, 2]
    sep = _pair_terms(a[:, 0], a[:, 1], np.cos(th), np.sin(th), first, second)[-1]
    return float(np.max(np.min(sep, axis=1)))


def is_overlap_free(layout, radius=CHECK_RADIUS, tol=1e-7):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return True
    f, s = neighbor_pairs(a, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(a, f, s) <= tol)


def perturb_layout(layout, rng, pos_sigma, ang_sigma, rotate_prob=0.0):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(a)
    a[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    a[:, 2] += rng.normal(0.0, ang_sigma, n)
    if rotate_prob > 0.0 and n:
        mask = rng.random(n) < rotate_prob
        if np.any(mask):
            a[mask, 2] += rng.choice(
                [-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0],
                size=int(np.sum(mask)),
            )
    return wrap_angles(center_layout(a))


def contact_components(layout, radius=1.18, max_pairs=60000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return []
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        return []
    if pairs is None or len(pairs) == 0:
        return []
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    adj = [[] for _ in range(n)]
    for i, j in pairs:
        adj[int(i)].append(int(j))
        adj[int(j)].append(int(i))
    seen = np.zeros(n, dtype=bool)
    comps = []
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        if len(comp) > 1:
            comps.append(comp)
    return comps


def rigid_cluster_reassembly(layout, rng):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n < 2:
        return arr, np.array([], dtype=int)
    comps = contact_components(arr, radius=1.18, max_pairs=60000)
    candidates = [c for c in comps if 2 <= len(c) <= max(2, int(0.70 * n))]
    if candidates and rng.random() < 0.88:
        sizes = np.array([len(c) for c in candidates], dtype=float)
        weights = 1.0 / (1.0 + 0.045 * sizes)
        weights = weights / float(np.sum(weights))
        idx = np.asarray(candidates[int(rng.choice(len(candidates), p=weights))],
                         dtype=int)
    else:
        hi = min(n, max(3, int(math.sqrt(n)) + 3))
        k = int(rng.integers(2, hi + 1)) if hi >= 2 else n
        k = max(2, min(n, k))
        idx = np.asarray(rng.choice(n, size=k, replace=False), dtype=int)
    if idx.size < 2:
        return arr, idx
    center = np.mean(arr[idx, :2], axis=0)
    rel = arr[idx, :2] - center
    mode = int(rng.integers(0, 5))
    if mode in (0, 1, 3):
        if mode == 0:
            ang = float(rng.normal(0.0, 0.16))
        elif mode == 1:
            ang = float(rng.choice([-np.pi / 2.0, np.pi / 2.0]))
        else:
            ang = float(rng.normal(0.0, 0.05))
        c, s = math.cos(ang), math.sin(ang)
        x, y = rel[:, 0].copy(), rel[:, 1].copy()
        rel[:, 0] = c * x - s * y
        rel[:, 1] = s * x + c * y
        arr[idx, 2] += ang
    elif mode == 2:
        phi = float(rng.uniform(0.0, math.pi))
        c2, s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
        x, y = rel[:, 0].copy(), rel[:, 1].copy()
        rel[:, 0] = c2 * x + s2 * y
        rel[:, 1] = s2 * x - c2 * y
        arr[idx, 2] = 2.0 * phi - arr[idx, 2]
    shift = rng.normal(0.0, 0.05, 2)
    arr[idx, :2] = center + rel + shift
    return wrap_angles(center_layout(arr)), idx


def orientation_scramble(layout, rng, frac=0.45):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n <= 1:
        return arr
    k = max(2, min(n, int(math.ceil(frac * n))))
    idx = np.asarray(rng.choice(n, size=k, replace=False), dtype=int)
    pos = arr[idx, :2].copy()
    rng.shuffle(pos, axis=0)
    arr[idx, :2] = pos
    angles = np.array([0.0, math.pi / 4.0, -math.pi / 4.0,
                       math.pi / 2.0, -math.pi / 2.0,
                       math.pi / 6.0, -math.pi / 6.0])
    arr[idx, 2] = rng.choice(angles, size=k)
    arr[:, :2] += rng.normal(0.0, 0.02 / math.sqrt(n + 1.0), (n, 2))
    return wrap_angles(center_layout(arr))


def pick_cluster(arr, rng, mode=None):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n <= 2:
        return np.arange(n, dtype=int)
    if mode is None:
        mode = int(rng.integers(0, 5))
    if mode == 0:
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        proj = arr[:, 0] * math.cos(theta) + arr[:, 1] * math.sin(theta)
        cut = float(np.quantile(proj, rng.uniform(0.28, 0.72)))
        idx = np.where(proj >= cut)[0]
    elif mode == 1:
        minx, maxx, miny, maxy = bounds(arr)
        cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        sx, sy = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
        idx = np.where(((arr[:, 0] >= cx) == sx) &
                       ((arr[:, 1] >= cy) == sy))[0]
    elif mode == 2:
        seed = int(rng.integers(0, n))
        d = (arr[:, 0] - arr[seed, 0]) ** 2 + (arr[:, 1] - arr[seed, 1]) ** 2
        k = max(2, int(round(n * rng.uniform(0.15, 0.5))))
        idx = np.argsort(d)[:min(k, n)]
    elif mode == 3:
        minx, maxx, miny, maxy = bounds(arr)
        edge = np.minimum.reduce([
            arr[:, 0] - minx, maxx - arr[:, 0],
            arr[:, 1] - miny, maxy - arr[:, 1],
        ])
        k = max(2, int(round(n * rng.uniform(0.2, 0.5))))
        idx = np.argsort(edge)[:min(k, n)]
    else:
        order = np.argsort(arr[:, 1])
        k = min(max(2, int(round(n * rng.uniform(0.2, 0.6)))), n)
        start = int(rng.integers(0, max(1, n - k + 1)))
        idx = order[start:start + k]
    return np.asarray(idx, dtype=int)


def rigid_transform(layout, idx, angle, shift=(0.0, 0.0)):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    idx = np.asarray(idx, dtype=int)
    if len(idx) == 0 or len(idx) > len(a):
        return wrap_angles(a)
    sub = a[idx].copy()
    piv = sub[:, :2].mean(axis=0)
    c, s = math.cos(angle), math.sin(angle)
    x = sub[:, 0] - piv[0]
    y = sub[:, 1] - piv[1]
    sub[:, 0] = c * x - s * y + piv[0] + float(shift[0])
    sub[:, 1] = s * x + c * y + piv[1] + float(shift[1])
    sub[:, 2] += angle
    a[idx] = sub
    return wrap_angles(center_layout(a))


def split_cluster_shake(layout, rng, strength=1.0):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(a)
    if n <= 2:
        return perturb_layout(a, rng, 0.006 * strength, 0.010 * strength)
    k = int(rng.integers(2, max(3, n // 3) + 1))
    idx = rng.choice(n, size=min(n, k), replace=False)
    ang = float(rng.choice([-math.pi / 2.0, -math.pi / 4.0,
                            math.pi / 4.0, math.pi / 2.0]))
    ang += float(rng.normal(0.0, 0.05))
    piv = a[idx, :2].mean(axis=0)
    c, s = math.cos(ang), math.sin(ang)
    x = a[idx, 0] - piv[0]
    y = a[idx, 1] - piv[1]
    a[idx, 0] = c * x - s * y + piv[0]
    a[idx, 1] = s * x + c * y + piv[1]
    a[idx, 2] += ang
    a[idx, :2] += rng.normal(0.0, 0.012 * strength, (len(idx), 2))
    a[idx, 2] += rng.normal(0.0, 0.025 * strength, len(idx))
    return wrap_angles(center_layout(a))


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003, soft=False):
    if n <= 1 or target_side <= 1e-9:
        return None
    if time_left() <= 0.05:
        return None
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target_side)
    if half <= 0.0:
        return None
    tol = 1e-9
    prev_max = float("inf")
    stuck = 0
    for it_no in range(int(iters)):
        if (it_no & 3) == 0 and time_left() <= 0.06:
            return None
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if soft:
            mid = 0.5 * (lo + hi)
            wid = np.maximum(0.5 * (hi - lo), 0.0)
            arr[:, 0] = np.clip(arr[:, 0], mid - wid, mid + wid)
            arr[:, 1] = np.clip(arr[:, 1], mid - wid, mid + wid)
        else:
            if np.any(lo > hi + 1e-12):
                return None
            arr[:, 0] = np.clip(arr[:, 0], lo, hi)
            arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, _, sep = _pair_terms(
            arr[:, 0], arr[:, 1], c, s, first, second
        )
        min_sep = np.min(sep, axis=1)
        cur_max = float(np.max(min_sep))
        if cur_max <= tol:
            break
        if cur_max > prev_max - 1e-7:
            stuck += 1
        else:
            stuck, prev_max = 0, cur_max
        if stuck > 14 and rng is not None:
            arr[:, :2] += rng.normal(0.0, shake, (n, 2))
            arr[:, 2] += rng.normal(0.0, 0.018, n)
            if n > 24 and time_left() > 0.25:
                f_new, s_new = neighbor_pairs(arr, radius=OPT_RADIUS, max_pairs=50000)
                if len(f_new):
                    first, second = f_new, s_new
            if n <= 120 and rng.random() < 0.32:
                kk = max(1, min(n, int(0.08 * n) + 1))
                pick = rng.choice(n, size=kk, replace=False)
                arr[pick, 2] += rng.choice(
                    [-math.pi / 2.0, -math.pi / 4.0,
                     math.pi / 4.0, math.pi / 2.0], size=kk
                )
            stuck, prev_max = 0, float("inf")
            continue
        active = min_sep > tol
        if not np.any(active):
            break
        idx = np.where(active)[0]
        k = np.argmin(sep[idx], axis=1)
        a = axes[idx, k]
        sign_s = np.where(np.sum(a * delta[idx], axis=1) >= 0.0, 1.0, -1.0)
        push = (0.5 * damp * min_sep[idx])[:, None] * sign_s[:, None] * a
        np.add.at(arr[:, 0], first[idx], push[:, 0])
        np.add.at(arr[:, 1], first[idx], push[:, 1])
        np.add.at(arr[:, 0], second[idx], -push[:, 0])
        np.add.at(arr[:, 1], second[idx], -push[:, 1])
    if soft:
        return wrap_angles(center_layout(arr))
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lo, hi = -half + h, half - h
    if np.any(lo > hi + 1e-12):
        return None
    arr[:, 0] = np.clip(arr[:, 0], lo, hi)
    arr[:, 1] = np.clip(arr[:, 1], lo, hi)
    if max_overlap(arr, first, second) <= 2e-8:
        arr = center_layout(arr)
        side = layout_side(arr)
        if side <= target_side + 1e-6:
            return arr, side
    return None


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(
        x, y, cos, sin, first, second
    )
    e = np.maximum(np.min(sep, axis=1), 0.0)
    energy += penalty * float(np.sum(e ** 2))
    active = e > 0.0
    if not np.any(active):
        return energy
    idx = np.where(active)[0]
    k = np.argmin(sep[idx], axis=1)
    coeff = 2.0 * penalty * e[idx]
    a = axes[idx, k]
    d = delta[idx]
    sg = np.sign(dot_d[idx, k])
    ax, ay = a[:, 0], a[:, 1]
    np.add.at(gx, first[idx], coeff * (-sg * ax))
    np.add.at(gy, first[idx], coeff * (-sg * ay))
    np.add.at(gx, second[idx], coeff * (sg * ax))
    np.add.at(gy, second[idx], coeff * (sg * ay))
    du, dv = dui[idx, k], dvi[idx, k]
    duj_s, dvj_s = duj[idx, k], dvj[idx, k]
    owner_i = k <= 1
    if np.any(owner_i):
        ii, kk, cf = idx[owner_i], k[owner_i], coeff[owner_i]
        ss, dd = sg[owner_i], d[owner_i]
        duj_i, dvj_i = duj_s[owner_i], dvj_s[owner_i]
        c_i, s_i = cos[first[ii]], sin[first[ii]]
        c_j, s_j = cos[second[ii]], sin[second[ii]]
        apx = np.where(kk == 0, -s_i, -c_i)
        apy = np.where(kk == 0, c_i, -s_i)
        h_a = 0.5 * (np.sign(duj_i) * (apx * c_j + apy * s_j) +
                     np.sign(dvj_i) * (apx * (-s_j) + apy * c_j))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, first[ii], cf * (h_a - ss * ap_d))
        np.add.at(gth, second[ii],
                  cf * 0.5 * (np.sign(duj_i) * dvj_i -
                              np.sign(dvj_i) * duj_i))
    owner_j = ~owner_i
    if np.any(owner_j):
        jj, kk, cf = idx[owner_j], k[owner_j], coeff[owner_j]
        ss, dd = sg[owner_j], d[owner_j]
        du_i, dv_i = du[owner_j], dv[owner_j]
        c_j, s_j = cos[second[jj]], sin[second[jj]]
        c_i, s_i = cos[first[jj]], sin[first[jj]]
        apx = np.where(kk == 2, -s_j, -c_j)
        apy = np.where(kk == 2, c_j, -s_j)
        h_i = 0.5 * (np.sign(du_i) * (apx * c_i + apy * s_i) +
                     np.sign(dv_i) * (apx * (-s_i) + apy * c_i))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(gth, first[jj],
                  cf * 0.5 * (np.sign(du_i) * dv_i -
                              np.sign(dv_i) * du_i))
    return energy


def energy_grad(flat, n, first, second, half_side):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    bx, by = np.abs(x) + h - half_side, np.abs(y) + h - half_side
    bx_pos, by_pos = np.maximum(bx, 0.0), np.maximum(by, 0.0)
    energy = float(np.sum(bx_pos ** 2) + np.sum(by_pos ** 2))
    gx = 2.0 * bx_pos * np.sign(x)
    gy = 2.0 * by_pos * np.sign(y)
    gth = 2.0 * (bx_pos + by_pos) * h_prime
    if n > 1 and len(first):
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s,
                                   first, second, 1.0, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_energy(layout, side, n, first, second, maxiter=90):
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            energy_grad, x0, args=(n, first, second, half),
            method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 35, "maxcor": 20},
        )
        return center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)), res
    except Exception:
        return layout, None


def direct_energy_grad(flat, n, first, second, penalty):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    xmin, xmax, ymin, ymax = x - h, x + h, y - h, y + h
    ixmin, ixmax = int(np.argmin(xmin)), int(np.argmax(xmax))
    iymin, iymax = int(np.argmin(ymin)), int(np.argmax(ymax))
    wx, wy = float(xmax[ixmax] - xmin[ixmin]), float(ymax[iymax] - ymin[iymin])
    gx, gy, gth = np.zeros(n), np.zeros(n), np.zeros(n)
    if wx >= wy:
        side, coeff = wx, 2.0 * wx
        gx[ixmax] += coeff
        gx[ixmin] -= coeff
        gth[ixmax] += coeff * h_prime[ixmax]
        gth[ixmin] += coeff * h_prime[ixmin]
    else:
        side, coeff = wy, 2.0 * wy
        gy[iymax] += coeff
        gy[iymin] -= coeff
        gth[iymax] += coeff * h_prime[iymax]
        gth[iymin] += coeff * h_prime[iymin]
    energy = side * side
    if n > 1 and len(first):
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s,
                                   first, second, penalty, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def direct_relax(layout, n, first, second, penalty=80.0, maxiter=140):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 0:
        return arr, 0.0, -1.0
    if n <= 1:
        return arr, layout_side(arr), -1.0
    if time_left() <= 0.05:
        return arr, layout_side(arr), 1.0
    limit = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def repair_chain(layout, target_side, n, first, second, rng, iters=130):
    out = pbd_repair(layout, target_side, n, first, second, rng, iters=iters)
    if out is not None:
        return out
    if time_left() <= 0.35:
        return None
    soft = pbd_repair(layout, target_side, n, first, second, rng,
                      iters=max(34, int(iters) // 2), soft=True)
    if soft is None:
        return None
    if time_left() <= 0.25:
        return None
    try:
        rel, _ = relax_energy(soft, target_side, n, first, second,
                              maxiter=max(45, int(iters) // 2))
    except Exception:
        rel = soft
    f2, s2 = neighbor_pairs(rel, radius=OPT_RADIUS + 0.5, max_pairs=50000)
    if len(f2) == 0 and n > 1:
        f2, s2 = np.triu_indices(n, 1)
    return pbd_repair(rel, target_side, n, f2, s2, rng,
                      iters=max(55, int(iters) // 2))


def cluster_move(layout, target_side, n, rng, iters=140):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(a) != n or n < 3 or target_side <= 1e-9:
        return None
    idx = pick_cluster(a, rng)
    tries = 0
    while (len(idx) < 2 or len(idx) > n - 1) and tries < 3:
        idx = pick_cluster(a, rng, mode=int(rng.integers(0, 5)))
        tries += 1
    if len(idx) < 2 or len(idx) > n - 1:
        return None
    pool = [-math.pi / 4.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 2.0,
            -math.pi / 2.0, math.pi / 2.0, 0.0, 0.0]
    ang = float(rng.choice(pool))
    if abs(ang) < 1e-12:
        ang = float(rng.normal(0.0, 0.06))
    moved = rigid_transform(a, idx, ang,
                            (float(rng.normal(0.0, 0.03)),
                             float(rng.normal(0.0, 0.03))))
    f, s = neighbor_pairs(moved, radius=OPT_RADIUS)
    if len(f) == 0:
        return None
    cand = pbd_repair(moved, target_side, n, f, s, rng, iters=iters)
    if cand is not None:
        return cand
    if time_left() < 1.2:
        return None
    return repair_chain(moved, target_side, n, f, s, rng,
                        iters=max(60, iters // 2))


def scale_shrink(layout, target_side, n, rng, iters=110):
    a = center_layout(np.asarray(layout, dtype=float))
    if len(a) != n or n < 2 or target_side <= 1e-9:
        return None
    if time_left() < 0.55:
        return None
    minx, maxx, miny, maxy = bounds(a)
    w, h = maxx - minx, maxy - miny
    if w <= 1e-12 and h <= 1e-12:
        return None

    def cl(f):
        return float(np.clip(f, 0.45, 1.65))

    mode = int(rng.integers(0, 3))
    b = a.copy()
    if mode == 0:
        span = max(w, h)
        f = cl(target_side / span) if span > 1e-12 else 1.0
        b[:, 0] *= f
        b[:, 1] *= f
    elif mode == 1:
        if w > 1e-12:
            b[:, 0] *= cl(target_side / w)
        if h > 1e-12:
            b[:, 1] *= cl(target_side / h)
    else:
        if w >= h and w > 1e-12:
            b[:, 0] *= cl(target_side / w)
        elif h > 1e-12:
            b[:, 1] *= cl(target_side / h)
    b = wrap_angles(center_layout(b))
    b[:, :2] += rng.normal(0.0, 0.0045, (n, 2))
    b[:, 2] += rng.normal(0.0, 0.006, n)
    b = wrap_angles(center_layout(b))
    f, s = neighbor_pairs(b, radius=OPT_RADIUS + 0.7, max_pairs=50000)
    if len(f) == 0:
        if n <= 1:
            return None
        f, s = np.triu_indices(n, 1)
    out = repair_chain(b, target_side, n, f, s, rng, iters=iters)
    return None if out is None else out[0]


def compression_move(layout, target_side, n, rng, iters=130):
    a = center_layout(np.asarray(layout, dtype=float))
    if len(a) != n or n < 2 or target_side <= 1e-9:
        return None
    cur = layout_side(a)
    if cur <= 1e-9:
        return None
    base = max(0.88, min(0.998, float(target_side) / cur))
    scales = (base, max(0.86, base - 0.015), min(0.999, base + 0.008))
    for si, scale in enumerate(scales):
        if time_left() < 0.75:
            break
        try:
            b = a.copy()
            b[:, 0] *= float(scale)
            b[:, 1] *= float(scale)
            b[:, 2] += rng.normal(0.0, 0.015 + 0.008 * si, n)
            if si > 0:
                b = rotate_layout(b, float(rng.normal(0.0, 0.012)))
            b = wrap_angles(center_layout(b))
            f, s = neighbor_pairs(b, radius=3.2, max_pairs=60000)
            if len(f) == 0:
                continue
            rel, _ = relax_energy(b, target_side, n, f, s, maxiter=110)
            cand = pbd_repair(rel, target_side, n, f, s, rng, iters=iters)
            if cand is not None and layout_side(cand[0]) < cur - 1e-12:
                return cand[0]
            out, sd, ov = direct_relax(b, n, f, s, penalty=170.0, maxiter=130)
            if ov <= 1e-7 and layout_side(out) < cur - 1e-12:
                return out
            c2 = pbd_repair(out, target_side, n, f, s, rng,
                            iters=max(60, iters // 2))
            if c2 is not None and layout_side(c2[0]) < cur - 1e-12:
                return c2[0]
        except Exception:
            continue
    return None


def _vacancy_candidates(idx, arr, half, rng, count=120):
    theta0 = float(arr[idx, 2])
    angles = np.array([theta0, 0.0, math.pi / 4.0, -math.pi / 4.0], dtype=float)
    grid_n = 8 if count < 220 else 10
    parts = []
    for a in angles:
        h = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        lo_x, hi_x = -half + h, half - h
        lo_y, hi_y = -half + h, half - h
        if lo_x > hi_x + 1e-12 or lo_y > hi_y + 1e-12:
            continue
        xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, grid_n),
                             np.linspace(lo_y, hi_y, grid_n))
        parts.append(np.column_stack([xx.ravel(), yy.ravel(),
                                      np.full(xx.size, a)]))
    rcount = max(20, int(count) // 2)
    a_rand = rng.normal(theta0, 0.18, rcount)
    mix = max(4, rcount // 3)
    a_rand[:mix] = rng.choice(angles, size=mix)
    parts.append(np.column_stack([rng.uniform(-half, half, rcount),
                                  rng.uniform(-half, half, rcount),
                                  a_rand]))
    cand = np.vstack(parts)
    th = cand[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    ok = ((np.abs(cand[:, 0]) + h <= half + 1e-9) &
          (np.abs(cand[:, 1]) + h <= half + 1e-9) &
          np.all(np.isfinite(cand), axis=1))
    return cand[ok]


def _candidate_overlap(cands, existing, arr):
    C, M = len(cands), len(existing)
    if C == 0:
        return np.array([], dtype=float)
    if M == 0:
        return np.full(C, -1.0)
    allsq = np.vstack([cands, arr[np.asarray(existing, dtype=int)]])
    th = allsq[:, 2]
    first = np.repeat(np.arange(C), M)
    second = np.tile(np.arange(C, C + M), C)
    sep = _pair_terms(allsq[:, 0], allsq[:, 1],
                      np.cos(th), np.sin(th), first, second)[-1]
    return np.max(np.min(sep, axis=1).reshape(C, M), axis=1)


def vacancy_reinsert(layout, target_side, n, rng, iters=110, max_candidates=120):
    if n <= 1 or target_side <= 1e-9:
        return None
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    half = 0.5 * float(target_side)
    if half <= 0.0:
        return None
    max_k = min(6, n - 1)
    k = n if max_k < 2 else int(rng.integers(2, max_k + 1))
    minx, maxx, miny, maxy = bounds(a)
    edge = np.minimum.reduce([
        a[:, 0] - minx, maxx - a[:, 0],
        a[:, 1] - miny, maxy - a[:, 1],
    ])
    if rng.random() < 0.70:
        pool = np.where(edge <= np.percentile(edge, 45.0))[0]
        seed = int(rng.choice(pool)) if len(pool) else int(rng.integers(n))
    else:
        seed = int(rng.integers(n))
    d = (a[:, 0] - a[seed, 0]) ** 2 + (a[:, 1] - a[seed, 1]) ** 2
    d[seed] = -1.0
    removed = [seed] + [int(i) for i in np.argsort(d)[:max(0, k - 1)]]
    if rng.random() < 0.25:
        removed = list(rng.choice(n, size=k, replace=False))
    removed = np.asarray(removed, dtype=int)
    keep = np.ones(n, dtype=bool)
    keep[removed] = False
    existing = [int(i) for i in np.where(keep)[0]]
    out = a.copy()
    order = removed.tolist()
    rng.shuffle(order)
    for idx in order:
        cands = _vacancy_candidates(int(idx), out, half, rng,
                                    count=max_candidates)
        if len(cands) == 0:
            return None
        out[idx] = cands[int(np.argmin(_candidate_overlap(cands, existing, out)))]
        existing.append(int(idx))
    out = center_layout(wrap_angles(out))
    f, s = neighbor_pairs(out, radius=OPT_RADIUS)
    if len(f) == 0 or max_overlap(out, f, s) <= 1e-7:
        side = layout_side(out)
        if side <= target_side + 1e-6:
            return out, side
    cand = pbd_repair(out, target_side, n, f, s, rng, iters=iters)
    if cand is not None:
        return cand
    return repair_chain(out, target_side, n, f, s, rng,
                        iters=max(60, int(iters) // 2))


def get_cached(m, layouts):
    key = str(m)
    if key in layouts and isinstance(layouts[key], (list, np.ndarray)):
        try:
            arr = np.asarray(layouts[key], dtype=float)
        except Exception:
            arr = None
        if (arr is not None and arr.ndim == 2 and arr.shape[1] == 3 and
                len(arr) == m and np.all(np.isfinite(arr))):
            return center_layout(wrap_angles(arr))
    if m > 0:
        r = math.isqrt(m)
        if r * r == m and m <= 900:
            return center_layout(grid_layout(m))
    return None


def base_layout_for_growth(m, layouts):
    if m <= 0:
        return None
    arr = get_cached(m, layouts)
    if arr is not None and len(arr) == m:
        return center_layout(wrap_angles(arr))
    return None


def grow_by_vacancy(n, layouts, add_count, target_side, rng,
                    iters=120, max_candidates=140):
    if n <= add_count or target_side <= 1e-9:
        return None
    m = n - add_count
    base = base_layout_for_growth(m, layouts)
    if base is None or len(base) != m or not np.all(np.isfinite(base)):
        return None
    arr = center_layout(base)
    if layout_side(arr) <= 1e-9:
        return None
    box = max(float(target_side), float(layout_side(arr)))
    half = 0.5 * box
    if half <= 0.0:
        return None
    for _ in range(int(add_count)):
        if time_left() < 0.55:
            return None
        theta0 = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0]))
        tmp = np.vstack([arr, np.array([[0.0, 0.0, theta0]], dtype=float)])
        cands = _vacancy_candidates(len(arr), tmp, half, rng,
                                    count=max(48, int(max_candidates)))
        if len(cands) == 0:
            half *= 1.04
            cands = _vacancy_candidates(len(arr), tmp, half, rng,
                                        count=max(48, int(max_candidates)))
        if len(cands) == 0:
            return None
        ov = _candidate_overlap(cands, np.arange(len(arr), dtype=int), arr)
        order = np.argsort(ov)
        if rng.random() < 0.82:
            pick = int(order[0])
        else:
            top = min(4, len(order))
            pick = int(order[int(rng.integers(0, top))])
        arr = np.vstack([arr, cands[pick]])
    arr = center_layout(wrap_angles(arr))
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    cur = layout_side(arr)
    if is_overlap_free(arr) and cur <= target_side + 1e-6:
        return arr, cur
    f, s = neighbor_pairs(arr, radius=OPT_RADIUS, max_pairs=60000)
    if len(f):
        try:
            cand = pbd_repair(arr, target_side, n, f, s, rng, iters=iters)
        except Exception:
            cand = None
        if cand is not None:
            return cand
    if time_left() < 0.75:
        return None
    try:
        if len(f):
            out = repair_chain(arr, target_side, n, f, s, rng, iters=iters)
            if out is not None:
                return out
        f2, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=60000)
        out, sd, ov = direct_relax(arr, n, f2, s2, penalty=130.0, maxiter=120)
        if is_overlap_free(out):
            if sd > target_side + 1e-9 and time_left() > 0.65:
                f3, s3 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=60000)
                if len(f3):
                    cand = pbd_repair(out, target_side, n, f3, s3, rng,
                                      iters=max(60, int(iters) // 2))
                    if cand is not None:
                        return cand
            return center_layout(out), float(sd)
    except Exception:
        return None
    return None


def compose_central(n, b, block_layout):
    m = n - 4 * b * b
    if b < 1 or m <= 0 or m >= n:
        return None
    blk = center_layout(np.asarray(block_layout, dtype=float))
    if len(blk) != m or not np.all(np.isfinite(blk)):
        return None
    try:
        blk = best_l1_rotation(blk, coarse=48, fine=16)
    except Exception:
        pass
    blk, c = center_l1(blk)
    X, Y = _vertex_coords(blk)
    S = max(2.0 * b + c, 2.0 * float(np.max(np.abs(X))),
            2.0 * float(np.max(np.abs(Y)))) + 1e-9
    if S <= 1e-9:
        return None
    blk[:, 0] += S / 2.0
    blk[:, 1] += S / 2.0
    parts = [blk]
    for sx in (0, 1):
        for sy in (0, 1):
            xs = (0.0 if sx == 0 else S - b) + np.arange(b) + 0.5
            ys = (0.0 if sy == 0 else S - b) + np.arange(b) + 0.5
            xx, yy = np.meshgrid(xs, ys)
            parts.append(np.column_stack([xx.ravel(), yy.ravel(),
                                          np.zeros(xx.size)]))
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_central_seeds(n, layouts):
    seeds = []
    if n < 5:
        return seeds
    b = int(round(math.sqrt((n - 1) / 4.0)))
    if b < 1 or 4 * b * b + 1 != n:
        return seeds
    blk = get_cached(1, layouts)
    if blk is None or len(blk) != 1:
        blk = grid_layout(1)
    try:
        cand = compose_central(n, b, blk)
    except Exception:
        cand = None
    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
        seeds.append(cand)
    return seeds


def compose_corner(n, b, block_layout, corner=0,
                   mirror_x=False, mirror_y=False):
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0:
        return None
    m = b * b + r
    blk = center_layout(np.asarray(block_layout, dtype=float)).copy()
    if b < 1 or b >= k or len(blk) != m or not np.all(np.isfinite(blk)):
        return None
    if mirror_x:
        blk[:, 0] *= -1.0
        blk[:, 2] *= -1.0
    if mirror_y:
        blk[:, 1] *= -1.0
        blk[:, 2] *= -1.0
    try:
        blk = best_global_rotation(wrap_angles(center_layout(blk)),
                                   coarse=40, fine=12)
    except Exception:
        blk = wrap_angles(center_layout(blk))
    minx, maxx, miny, maxy = bounds(blk)
    x0 = 0 if corner in (0, 2) else k - b
    y0 = 0 if corner in (0, 1) else k - b
    blk[:, 0] += (b - maxx) if x0 == 0 else ((k - b) - minx)
    blk[:, 1] += (b - maxy) if y0 == 0 else ((k - b) - miny)
    rest = [[col + 0.5, row + 0.5, 0.0]
            for row in range(k) for col in range(k)
            if not (x0 <= col < x0 + b and y0 <= row < y0 + b)]
    arr = np.vstack([blk, np.asarray(rest, dtype=float)]) if rest else blk
    return wrap_angles(center_layout(arr))


def build_composition_seeds(n, layouts, rng, deadline, budget=48):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = list(range(k - 1, max(1, k - 7), -1)) + \
        [b for b in (2, 3, 4, 5, 6, 7, 8) if b < k]
    seen_b = set()
    for b in b_candidates:
        if b in seen_b or b < 2 or b >= k:
            continue
        seen_b.add(b)
        m = b * b + r
        if m <= 0 or m >= n:
            continue
        blk = get_cached(m, layouts)
        if blk is None or len(blk) != m:
            continue
        for mx in (False, True):
            for my in (False, True):
                for corner in range(4):
                    if budget <= 0:
                        return seeds
                    if time_left() < 2.0 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner,
                                          mirror_x=mx, mirror_y=my)
                    if (cand is not None and len(cand) == n and
                            np.all(np.isfinite(cand))):
                        seeds.append(cand)
                        budget -= 1
    return seeds


def _deflate_removal(k, q, rng, mode):
    if q <= 0:
        return set()
    if q >= k * k:
        return set((r, c) for r in range(k) for c in range(k))
    allcells = [(r, c) for r in range(k) for c in range(k)]
    if mode == 0:
        best = None
        for w in range(1, k + 1):
            h = (q + w - 1) // w
            if h <= k and w * h >= q:
                score = (w * h - q) + 0.02 * abs(w - h)
                if best is None or score < best[0]:
                    best = (score, w, h)
        if best is None:
            return set(allcells[:q])
        _, w, h = best
        r0 = max(0, (k - h) // 2)
        c0 = max(0, (k - w) // 2)
        rect = [(r, c) for r in range(r0, min(k, r0 + h))
                for c in range(c0, min(k, c0 + w))]
        rect.sort(key=lambda rc: (abs(rc[0] - (k - 1) / 2.0) +
                                  abs(rc[1] - (k - 1) / 2.0)))
        return set(rect[:q])
    if mode == 1:
        best = None
        for w in range(1, k + 1):
            h = (q + w - 1) // w
            if h <= k and w * h >= q:
                score = (w * h - q) + 0.02 * abs(w - h)
                if best is None or score < best[0]:
                    best = (score, w, h)
        if best is None:
            return set(allcells[:q])
        _, w, h = best
        corner = int(rng.integers(0, 4))
        r0 = 0 if corner < 2 else k - h
        c0 = 0 if corner % 2 == 0 else k - w
        rect = [(r, c) for r in range(r0, min(k, r0 + h))
                for c in range(c0, min(k, c0 + w))]
        rect.sort(key=lambda rc: ((rc[0] - r0) ** 2 + (rc[1] - c0) ** 2))
        return set(rect[:q])
    if mode == 2:
        if q <= k:
            row = int(rng.integers(0, k))
            cols = rng.permutation(k)[:q]
            return {(row, int(c)) for c in cols}
        rem = set()
        row1 = int(rng.integers(0, k))
        for c in range(k):
            rem.add((row1, c))
        row2 = (row1 + 1) % k if rng.random() < 0.5 else (row1 - 1) % k
        need = q - k
        if need > 0:
            cols = rng.permutation(k)[:need]
            for c in cols:
                rem.add((row2, int(c)))
        return rem
    if mode == 3:
        rem = set()
        cur = (int(rng.integers(0, k)), int(rng.integers(0, k)))
        rem.add(cur)
        frontier = []

        def add_neigh(rc):
            r, c = rc
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if (0 <= rr < k and 0 <= cc < k and
                        (rr, cc) not in rem and (rr, cc) not in frontier):
                    frontier.append((rr, cc))

        add_neigh(cur)
        while len(rem) < q and frontier:
            idx = int(rng.integers(0, len(frontier)))
            cur = frontier.pop(idx)
            if cur in rem:
                continue
            rem.add(cur)
            add_neigh(cur)
        while len(rem) < q:
            rc = allcells[int(rng.integers(0, len(allcells)))]
            if rc not in rem:
                rem.add(rc)
        return rem
    cells = allcells[:]
    if rng.random() < 0.5:
        cells.sort(key=lambda rc: abs((rc[0] - rc[1]) - (k - 1) / 2.0))
    else:
        cells.sort(key=lambda rc: abs((rc[0] + rc[1]) - (k - 1)))
    return set(cells[:q])


def deflate_repack(n, rng, target_side=None, mode=None, maxiter=120):
    if n <= 1:
        return None
    k = math.isqrt(n - 1) + 1
    if k * k == n:
        return None
    q = k * k - n
    if q <= 0 or q >= k * k:
        return None
    if mode is None:
        mode = int(rng.integers(0, 5))
    rem = _deflate_removal(k, q, rng, int(mode))
    if len(rem) != q:
        return None
    cells = [(r, c) for r in range(k) for c in range(k) if (r, c) not in rem]
    if len(cells) != n:
        return None
    arr = np.array([[c + 0.5, r + 0.5, 0.0] for r, c in cells], dtype=float)
    arr = center_layout(arr)
    if n <= 140:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(arr, radius=4.2, max_pairs=90000)
    if len(first) == 0:
        return None
    out, sd, ov = direct_relax(arr, n, first, second, penalty=190.0,
                               maxiter=max(60, int(maxiter)))
    if not np.all(np.isfinite(out)):
        return None
    best = None
    if ov <= 1e-7 and is_overlap_free(out):
        best = (center_layout(wrap_angles(out)), float(layout_side(out)))
        if target_side is not None and best[1] <= float(target_side) + 1e-9:
            return best
    side0 = layout_side(out)
    goals = []
    if target_side is not None and target_side > 1e-9:
        goals.append(float(target_side))
    goals.append(max(1e-9, side0 * 0.997))
    goals.append(max(1e-9, side0 * 0.985))
    if target_side is None or target_side > k * 0.95:
        goals.append(max(1e-9, k * 0.985))
    goals = sorted(set(goals))
    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=90000)
    if len(f2) == 0:
        return best
    for goal in goals:
        if time_left() < 0.65:
            break
        if best is not None and best[1] <= goal + 1e-7:
            continue
        cand = pbd_repair(out, goal, n, f2, s2, rng,
                          iters=min(150, max(50, int(maxiter))))
        if cand is not None and is_overlap_free(cand[0]):
            if best is None or cand[1] < best[1] - 1e-12:
                best = (center_layout(wrap_angles(cand[0])), float(cand[1]))
                continue
        if time_left() < 0.55:
            break
        rel, _ = relax_energy(out, goal, n, f2, s2,
                              maxiter=max(50, int(maxiter) // 2))
        cand = pbd_repair(rel, goal, n, f2, s2, rng,
                          iters=min(140, max(50, int(maxiter))))
        if cand is not None and is_overlap_free(cand[0]):
            if best is None or cand[1] < best[1] - 1e-12:
                best = (center_layout(wrap_angles(cand[0])), float(cand[1]))
    if best is None and time_left() > 0.95:
        goal = (float(target_side) if (target_side is not None and
                                       target_side > 1e-9)
                else max(1.0, k * 0.98))
        try:
            cm = compression_move(arr, goal, n, rng,
                                  iters=max(60, int(maxiter) // 2))
        except Exception:
            cm = None
        if cm is not None and is_overlap_free(cm):
            sd = layout_side(cm)
            best = (center_layout(wrap_angles(cm)), float(sd))
    if best is None:
        return None
    arr2, side2 = best
    if len(arr2) != n or not np.all(np.isfinite(arr2)):
        return None
    return center_layout(wrap_angles(arr2)), float(side2)


def frame_place(a, b, c, d, s, scan=16):
    if s < 0.0:
        return None
    lower = max(a + b, a + c, a + d, b + c, b + d, c + d, a, b, c, d, s)
    start = int(math.floor(lower))
    for si in range(start, start + int(scan)):
        S = float(si)
        if S < s - 1e-9:
            continue
        xs = [0.0, a, b, c, d, S - a - s, S - b - s, S - c - s, S - d - s, S - s]
        ys = list(xs)
        xs = sorted({round(v, 12) for v in xs if -1e-9 <= v <= S - s + 1e-9})
        ys = sorted({round(v, 12) for v in ys if -1e-9 <= v <= S - s + 1e-9})
        for x in xs:
            for y in ys:
                ok = True
                if x < a - 1e-9 and y < a - 1e-9:
                    ok = False
                if x + s > S - b + 1e-9 and y < b - 1e-9:
                    ok = False
                if x < c - 1e-9 and y + s > S - c + 1e-9:
                    ok = False
                if x + s > S - d + 1e-9 and y + s > S - d + 1e-9:
                    ok = False
                if ok:
                    return S, x, y
    return None


def five_block_candidates(n, rng, layouts, deadline, max_candidates=24,
                          random_tries=120):
    found = []
    sides = {}

    def bs(m):
        if m <= 0:
            return 0.0
        if m in sides:
            return sides[m]
        arr = get_cached(m, layouts)
        if arr is None or len(arr) != m:
            s = float(math.ceil(math.sqrt(m)))
        else:
            s = layout_side(arr)
        sides[m] = s
        return s

    def consider(m1, m2, m3, m4, m5):
        if min(m1, m2, m3, m4, m5) < 0:
            return
        if m1 + m2 + m3 + m4 + m5 != n:
            return
        if time_left() < 1.5 or time.time() > deadline:
            return
        res = frame_place(bs(m1), bs(m2), bs(m3), bs(m4), bs(m5))
        if res is not None:
            found.append((res[0], m1, m2, m3, m4, m5, res[1], res[2]))

    for k in range(1, min(n // 4, 40) + 1):
        if time_left() < 1.5 or time.time() > deadline:
            break
        consider(k, k, k, k, n - 4 * k)

    proto = sorted({1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 25, 36, 49,
                    64, 81, 100, 121, 144, 169, 196, 225})
    single = [m for m in proto if 1 <= m < n]
    for div in (2, 3, 4, 5, 8):
        if n // div >= 1:
            single.append(n // div)
    if n - 1 >= 1:
        single.append(n - 1)
    for m in sorted(set(single)):
        if time_left() < 1.5 or time.time() > deadline:
            break
        consider(m, 0, 0, 0, n - m)

    for k in range(1, min(n // 2, 24) + 1):
        if time_left() < 1.5 or time.time() > deadline:
            break
        consider(k, 0, 0, k, n - 2 * k)

    for _ in range(int(random_tries)):
        if time_left() < 1.5 or time.time() > deadline:
            break
        if n < 4:
            break
        cuts = sorted(int(v) for v in rng.integers(0, n + 1, 4))
        m1 = cuts[0]
        m2 = cuts[1] - cuts[0]
        m3 = cuts[2] - cuts[1]
        m4 = cuts[3] - cuts[2]
        m5 = n - cuts[3]
        if m5 < 0:
            continue
        consider(m1, m2, m3, m4, m5)
        if m2 > 0 and m1 > 0:
            consider(m1, 0, m2, m3, n - m1 - m2 - m3)

    found.sort(key=lambda t: t[0])
    uniq, seen = [], set()
    for rec in found:
        key = (round(rec[0], 8), tuple(rec[1:6]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(rec)
        if len(uniq) >= max_candidates:
            break
    return uniq


def build_five_block(n, m1, m2, m3, m4, m5, x, y, S, layouts):
    parts = []
    for i, m in enumerate((m1, m2, m3, m4)):
        if m <= 0:
            continue
        arr = get_cached(m, layouts)
        if arr is None or len(arr) != m:
            arr = grid_layout(m)
        arr = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
        s = layout_side(arr)
        minx, maxx, miny, maxy = bounds(arr)
        x0 = 0.0 if i in (0, 2) else S - s
        y0 = 0.0 if i in (0, 1) else S - s
        arr[:, 0] += x0 - minx
        arr[:, 1] += y0 - miny
        parts.append(arr)
    if m5 > 0:
        arr = get_cached(m5, layouts)
        if arr is None or len(arr) != m5:
            arr = grid_layout(m5)
        arr = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x - minx
        arr[:, 1] += y - miny
        parts.append(arr)
    if not parts:
        return None
    out = np.vstack(parts)
    if len(out) != n or not np.all(np.isfinite(out)):
        return None
    return wrap_angles(center_layout(out))


def build_five_block_seeds(n, layouts, rng, deadline, target_side, budget=5):
    seeds = []
    if n < 4 or time_left() < 2.6:
        return seeds
    try:
        cands = five_block_candidates(n, rng, layouts, deadline,
                                      max_candidates=32, random_tries=180)
    except Exception:
        return seeds
    for S, m1, m2, m3, m4, m5, x, y in cands[:budget]:
        if time_left() < 1.4 or time.time() > deadline:
            break
        try:
            arr = build_five_block(n, m1, m2, m3, m4, m5, x, y, S, layouts)
        except Exception:
            arr = None
        if arr is None:
            continue
        try:
            if time_left() > 1.9:
                f, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=50000)
                if len(f):
                    out, sd, ov = direct_relax(arr, n, f, s2,
                                               penalty=150.0, maxiter=110)
                    if ov <= 1e-8:
                        arr = out
                    else:
                        adj = repair_chain(arr, target_side, n, f, s2,
                                           rng, iters=100)
                        if adj is not None:
                            arr = adj[0]
        except Exception:
            pass
        if (len(arr) == n and np.all(np.isfinite(arr)) and
                is_overlap_free(arr)):
            seeds.append(center_layout(wrap_angles(arr)))
    return seeds


def _normalise_block(arr):
    arr = wrap_angles(np.asarray(arr, dtype=float).copy())
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0 or
            not np.all(np.isfinite(arr))):
        raise ValueError
    minx, maxx, miny, maxy = bounds(arr)
    w, h = maxx - minx, maxy - miny
    if w <= 1e-12 or h <= 1e-12:
        raise ValueError
    arr[:, 0] -= minx
    arr[:, 1] -= miny
    return arr, float(w), float(h)


def _grid_block(m, cols):
    cols = max(1, int(cols))
    arr = np.zeros((m, 3), dtype=float)
    for idx in range(m):
        arr[idx, 0] = idx % cols + 0.5
        arr[idx, 1] = idx // cols + 0.5
    return arr


def _add_spec(specs, seen, m, arr, tag, n):
    if m <= 0 or m >= n:
        return
    try:
        arr, w, h = _normalise_block(arr)
    except Exception:
        return
    if len(arr) != m:
        return
    key = (int(m), int(round(w * 1e6)), int(round(h * 1e6)))
    if key in seen:
        return
    seen.add(key)
    specs.append({"m": int(m), "arr": arr, "w": float(w), "h": float(h),
                  "id": str(tag), "tf": {}})


def _prune_specs(specs, max_specs):
    if len(specs) <= max_specs:
        return specs

    def score(sp):
        maxd = max(sp["w"], sp["h"])
        density = sp["m"] / (sp["w"] * sp["h"] + 1e-12)
        return (sp["m"] ** 0.5) / (maxd + 1.0) * (0.4 + 0.6 * min(1.0, density))

    selected = []
    ids = set()

    def add(sp):
        if sp["id"] not in ids:
            ids.add(sp["id"])
            selected.append(sp)

    for sp in sorted(specs, key=score, reverse=True)[:max_specs - 12]:
        add(sp)
    for sp in sorted(specs, key=lambda s: -s["m"])[:8]:
        add(sp)
    for sp in sorted(specs, key=lambda s: -(s["m"] / (s["w"] * s["h"] + 1e-12)))[:6]:
        add(sp)
    for sp in sorted(specs, key=lambda s: -s["m"])[:min(12, len(specs))]:
        add(sp)
    return selected[:max_specs]


def collect_block_specs(n, layouts, max_specs=38):
    specs = []
    seen = set()

    for key, val in layouts.items():
        try:
            m = int(key)
        except Exception:
            continue
        if m < 1 or m >= n:
            continue
        try:
            arr = np.asarray(val, dtype=float)
        except Exception:
            continue
        if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and
                np.all(np.isfinite(arr))):
            _add_spec(specs, seen, m, arr, "c" + str(key), n)

    def cols_set(m):
        root = max(1, int(math.sqrt(m)))
        return {
            root,
            root + 1,
            max(1, int(math.ceil(m / max(1, root)))),
            max(1, int(math.ceil(m / max(1, root + 1)))),
        }

    for m in range(1, min(96, n)):
        for cols in cols_set(m):
            _add_spec(specs, seen, m, _grid_block(m, cols),
                      "g%d_%d" % (m, cols), n)

    set_m = set()
    rmax = min(40, n - 1)
    for r in range(1, rmax + 1):
        set_m.add(n - r)

    rt = max(1, int(math.sqrt(n)))
    for p in range(max(1, rt - 6), rt + 1):
        for off in (-2, -1, 0, 1, 2):
            mm = p * p + off
            if 1 <= mm < n:
                set_m.add(mm)

    for div in (2, 3, 4, 5, 6, 8):
        mm = int(n / div)
        if 1 <= mm < n:
            set_m.add(mm)

    for m in set_m:
        if m < 1 or m >= n:
            continue
        cs = cols_set(m)
        for extra in range(1, min(6, m) + 1):
            cs.add(extra)
        for cols in cs:
            _add_spec(specs, seen, m, _grid_block(m, cols),
                      "H%d_%d" % (m, cols), n)

    return _prune_specs(specs, max_specs)


def _block_transform(sp, orient):
    orient = 1 if int(orient) % 2 else 0
    if orient in sp["tf"]:
        return sp["tf"][orient]
    arr = sp["arr"].copy()
    if orient:
        x, y = arr[:, 0].copy(), arr[:, 1].copy()
        arr[:, 0] = -y
        arr[:, 1] = x
        arr[:, 2] += math.pi / 2.0
        arr = wrap_angles(arr)
    minx, maxx, miny, maxy = bounds(arr)
    w, h = maxx - minx, maxy - miny
    arr[:, 0] -= minx
    arr[:, 1] -= miny
    sp["tf"][orient] = (arr, float(w), float(h))
    return sp["tf"][orient]


def _dim_placements(dims, S):
    boxes = []
    eps = 1e-8
    for w, h, c in dims:
        if c == 0:
            x0, y0 = 0.0, 0.0
        elif c == 1:
            x0, y0 = S - w, 0.0
        elif c == 2:
            x0, y0 = 0.0, S - h
        else:
            x0, y0 = S - w, S - h
        if x0 < -eps or y0 < -eps or x0 + w > S + eps or y0 + h > S + eps:
            return None
        boxes.append((float(x0), float(y0), float(x0 + w), float(y0 + h)))
    return boxes


def _overlap_boxes(boxes):
    m = len(boxes)
    for i in range(m):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, m):
            bx0, by0, bx1, by1 = boxes[j]
            if (min(ax1, bx1) - max(ax0, bx0) > 1e-9 and
                    min(ay1, by1) - max(ay0, by0) > 1e-9):
                return True
    return False


def _subtract_rect(rects, bx):
    bx0, by0, bx1, by1 = bx
    out = []
    for r in rects:
        x0, y0, x1, y1 = r
        ix0, ix1 = max(x0, bx0), min(x1, bx1)
        iy0, iy1 = max(y0, by0), min(y1, by1)
        if ix1 <= ix0 + 1e-10 or iy1 <= iy0 + 1e-10:
            out.append(r)
            continue
        if x0 < ix0 - 1e-12:
            out.append((x0, y0, ix0, y1))
        if ix1 < x1 - 1e-12:
            out.append((ix1, y0, x1, y1))
        if y0 < iy0 - 1e-12:
            out.append((ix0, y0, ix1, iy0))
        if iy1 < y1 - 1e-12:
            out.append((ix0, iy1, ix1, y1))
    return out


def _free_rects(S, boxes):
    rects = [(0.0, 0.0, float(S), float(S))]
    for b in boxes:
        rects = _subtract_rect(rects, b)
    return [(x0, y0, x1, y1) for x0, y0, x1, y1 in rects
            if x1 - x0 > 1e-9 and y1 - y0 > 1e-9]


def _filler_count(rects):
    total = 0
    for x0, y0, x1, y1 in rects:
        nx = int(math.floor(x1 - x0 + 1e-8))
        ny = int(math.floor(y1 - y0 + 1e-8))
        if nx > 0 and ny > 0:
            total += nx * ny
    return total


def _state_min_side(assign, specs, n):
    if not assign:
        return float(math.ceil(math.sqrt(max(1, n))))
    dims = []
    sum_m = 0
    maxd = 0.0
    for si, orient, corner in assign:
        sp = specs[si]
        _, w, h = _block_transform(sp, orient)
        dims.append((w, h, corner))
        sum_m += sp["m"]
        maxd = max(maxd, w, h)
    if sum_m > n:
        return float("inf")
    g = n - sum_m

    by = {}
    for w, h, c in dims:
        by[c] = (w, h)

    L = maxd
    if 0 in by and 1 in by:
        L = max(L, by[0][0] + by[1][0])
    if 2 in by and 3 in by:
        L = max(L, by[2][0] + by[3][0])
    if 0 in by and 2 in by:
        L = max(L, by[0][1] + by[2][1])
    if 1 in by and 3 in by:
        L = max(L, by[1][1] + by[3][1])

    def feasible(S):
        boxes = _dim_placements(dims, S)
        if boxes is None:
            return False
        if _overlap_boxes(boxes):
            return False
        if g == 0:
            return True
        return _filler_count(_free_rects(S, boxes)) >= g

    if feasible(L):
        return float(L)

    U = max(L, math.ceil(math.sqrt(max(1, n))) + maxd + 2.0, 2.0)
    ok = False
    for _ in range(10):
        if feasible(U):
            ok = True
            break
        U = max(U * 1.8, U + 5.0)
    if not ok:
        return float("inf")

    lo, hi = L, U
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


def _build_assign_candidate(assign, specs, n, side_hint=None):
    if not assign:
        return None
    if side_hint is None or not np.isfinite(side_hint):
        side_hint = _state_min_side(assign, specs, n)
    if not np.isfinite(side_hint):
        return None
    S = float(side_hint) + 1e-7

    parts = []
    dims = []
    sum_m = 0
    for si, orient, corner in assign:
        sp = specs[si]
        arr, w, h = _block_transform(sp, orient)
        dims.append((w, h, corner))
        sum_m += sp["m"]
        if corner == 0:
            x0, y0 = 0.0, 0.0
        elif corner == 1:
            x0, y0 = S - w, 0.0
        elif corner == 2:
            x0, y0 = 0.0, S - h
        else:
            x0, y0 = S - w, S - h
        part = arr.copy()
        part[:, 0] += x0
        part[:, 1] += y0
        parts.append(part)

    g = n - sum_m
    if g < 0:
        return None

    boxes = _dim_placements(dims, S)
    if boxes is None or _overlap_boxes(boxes):
        return None

    cells = []
    if g > 0:
        free = _free_rects(S, boxes)
        free.sort(key=lambda r: -((r[2] - r[0]) * (r[3] - r[1])))
        for x0, y0, x1, y1 in free:
            if len(cells) >= g:
                break
            nx = int(math.floor(x1 - x0 + 1e-8))
            ny = int(math.floor(y1 - y0 + 1e-8))
            for j in range(ny):
                if len(cells) >= g:
                    break
                for i in range(nx):
                    if len(cells) >= g:
                        break
                    cells.append([x0 + i + 0.5, y0 + j + 0.5, 0.0])
    if len(cells) < g:
        return None

    if cells:
        parts.append(np.asarray(cells, dtype=float))
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return wrap_angles(center_layout(arr))


def corner_pack_candidates(n, layouts, rng, deadline):
    if n <= 1:
        return []
    if n <= 700:
        max_specs, beam = 38, 8
    else:
        max_specs, beam = 26, 5

    specs = collect_block_specs(n, layouts, max_specs=max_specs)
    if not specs:
        return []

    states = [((), 0)]
    built = set()
    raw = []

    for layer in range(4):
        if time.time() > deadline:
            break
        new = []
        for assign, sum_m in states:
            used = set(si for si, _, _ in assign)
            new.append((assign, sum_m))
            for si, sp in enumerate(specs):
                if si in used:
                    continue
                nm = sum_m + sp["m"]
                if nm > n:
                    continue
                for orient in (0, 1):
                    new.append((assign + ((si, orient, layer),), nm))

        uniq = {}
        for assign, sum_m in new:
            key = tuple(sorted(assign, key=lambda t: (t[2], t[0], t[1])))
            if key not in uniq:
                uniq[key] = (assign, sum_m)

        evals = []
        for key, (assign, sum_m) in uniq.items():
            if time.time() > deadline:
                break
            ms = _state_min_side(assign, specs, n)
            if np.isfinite(ms):
                evals.append((float(ms), -float(sum_m), key, assign, sum_m))
        if not evals:
            break

        evals.sort(key=lambda t: (t[0], t[1]))
        for ms, _, key, assign, sum_m in evals[:10]:
            if time.time() > deadline:
                break
            if not assign or key in built:
                continue
            built.add(key)
            cand = _build_assign_candidate(assign, specs, n, ms)
            if cand is not None and len(cand) == n:
                raw.append((layout_side(cand), cand))

        states = [(a, s) for _, _, _, a, s in evals[:beam]]

    raw.sort(key=lambda t: t[0])
    out = []
    seen_sides = []
    for side, cand in raw:
        if all(abs(side - s0) > 1e-8 for s0 in seen_sides):
            seen_sides.append(side)
            out.append(cand)
            if len(out) >= 24:
                break
    return out


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
        return None
    if not is_overlap_free(arr):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return arr, float(er.side_length), er


def improve_local(n, best_layout, best_side, rng, deadline,
                  layouts=None, start_layout=None):
    if n <= 1:
        return center_layout(np.asarray(best_layout, dtype=float)), float(best_side)

    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)
    if start_layout is None:
        cur_layout = best_layout.copy()
    else:
        cur_layout = center_layout(np.asarray(start_layout, dtype=float)).copy()
    cur_side = layout_side(cur_layout)
    first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)

    def set_current(arr, s=None):
        nonlocal cur_layout, cur_side, first, second
        cur_layout = center_layout(np.asarray(arr, dtype=float))
        cur_side = float(layout_side(cur_layout)) if s is None else float(s)
        first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)

    def try_best(arr):
        nonlocal best_layout, best_side
        res = certify_candidate(n, arr)
        if res is None or res[1] >= best_side - 1e-12:
            return False
        best_layout = center_layout(res[0]).copy()
        best_side = float(res[1])
        return True

    def consider(cand, allow_drift=True):
        try:
            arr = center_layout(np.asarray(cand, dtype=float))
        except Exception:
            return False, False
        if len(arr) != n or not np.all(np.isfinite(arr)):
            return False, False
        if not is_overlap_free(arr):
            return False, False
        s = layout_side(arr)
        if s < best_side - 1e-12 and try_best(arr):
            set_current(best_layout, best_side)
            return True, True
        if (allow_drift and s < cur_side - 1e-12 and
                s <= best_side * 1.015 + 1e-12):
            set_current(arr, s)
            return False, True
        if allow_drift and s <= best_side * 1.010 + 1e-12 and rng.random() < 0.12:
            set_current(arr, s)
            return False, True
        return False, False

    try:
        rot = best_global_rotation(cur_layout, coarse=96, fine=30)
        consider(rot)
    except Exception:
        pass

    if n <= 220 and time_left() > 2.0:
        try:
            for frac in (0.006, 0.015):
                if time_left() < 1.8:
                    break
                cand = vacancy_reinsert(cur_layout, best_side * (1.0 - frac),
                                        n, rng, iters=100)
                if cand is not None:
                    consider(cand[0])
        except Exception:
            pass

    if n >= 4 and time_left() > 1.9:
        try:
            for frac in (0.004, 0.012):
                if time_left() < 1.6:
                    break
                cand = cluster_move(cur_layout, best_side * (1.0 - frac),
                                    n, rng, iters=130)
                if cand is not None:
                    consider(cand[0])
        except Exception:
            pass

    base_sigma = 0.003 + 0.012 / math.sqrt(n)
    delta, fails, it = 0.003, 0, 0
    boost = 1.0

    while time.time() < deadline and time_left() > 0.6 and it < 440:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        cf, cs = first, second
        best_improved = False
        accepted_cur = False
        move = int(rng.integers(0, 118))
        sig = base_sigma * boost
        asig = 0.006 + 0.012 * math.sqrt(max(0.0, boost - 1.0))
        asig = min(0.06, asig)
        try:
            if move < 18:
                start = perturb_layout(cur_layout, rng, sig, asig,
                                       rotate_prob=0.03)
                cand = pbd_repair(start, target, n, cf, cs, rng, iters=150)
                if cand is not None:
                    bi, ac = consider(cand[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 34:
                start = perturb_layout(cur_layout, rng, 0.6 * sig, 0.6 * asig)
                out, s, ov = direct_relax(start, n, cf, cs,
                                          penalty=110.0, maxiter=110)
                if ov <= 1e-8:
                    bi, ac = consider(out)
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
                    if not bi and s < best_side - 1e-9 and time_left() > 0.9:
                        cand = pbd_repair(out, min(s, target), n, cf, cs,
                                          rng, iters=120)
                        if cand is not None:
                            bi2, ac2 = consider(cand[0])
                            best_improved = best_improved or bi2
                            accepted_cur = accepted_cur or ac2
            elif move < 50:
                start = perturb_layout(cur_layout, rng,
                                       sig * (1.0 + rng.random()),
                                       asig * (1.0 + rng.random()),
                                       rotate_prob=0.05)
                rel, _ = relax_energy(start, target, n, cf, cs, maxiter=110)
                cand = pbd_repair(rel, target, n, cf, cs, rng, iters=130)
                if cand is not None:
                    bi, ac = consider(cand[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 58:
                cand = compression_move(cur_layout, target, n, rng, iters=130)
                if cand is not None:
                    bi, ac = consider(cand)
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 66:
                got = deflate_repack(n, rng, target_side=target,
                                     mode=None, maxiter=90)
                if got is not None:
                    bi, ac = consider(got[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 74:
                cand = vacancy_reinsert(cur_layout, target, n, rng, iters=120)
                if cand is not None:
                    bi, ac = consider(cand[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 82:
                cand = cluster_move(cur_layout, target, n, rng, iters=140)
                if cand is not None:
                    bi, ac = consider(cand[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 90:
                cand = scale_shrink(cur_layout, target, n, rng, iters=115)
                if cand is not None:
                    bi, ac = consider(cand)
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 96:
                start = split_cluster_shake(cur_layout, rng, 1.0)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.6,
                                        max_pairs=50000)
                if len(f2):
                    out = repair_chain(start, target, n, f2, s2,
                                       rng, iters=120)
                    if out is not None:
                        bi, ac = consider(out[0])
                        best_improved = best_improved or bi
                        accepted_cur = accepted_cur or ac
            elif move < 102:
                start, _ = rigid_cluster_reassembly(cur_layout, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.8,
                                        max_pairs=50000)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=120 if n < 400 else 70)
                if out is not None:
                    bi, ac = consider(out[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 108:
                start = orientation_scramble(cur_layout, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.8,
                                        max_pairs=50000)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=110 if n < 400 else 65)
                if out is not None:
                    bi, ac = consider(out[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 112:
                start = rotate_layout(cur_layout,
                                      float(rng.normal(0.0, 0.03 * boost)))
                rel, _ = relax_energy(start, target, n, cf, cs, maxiter=100)
                cand = pbd_repair(rel, target, n, cf, cs, rng, iters=120)
                if cand is not None:
                    bi, ac = consider(cand[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            elif move < 116:
                got = grow_by_vacancy(n, layouts or {}, 1, target, rng,
                                      iters=90, max_candidates=90)
                if got is not None:
                    bi, ac = consider(got[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
            else:
                f2, s2 = neighbor_pairs(cur_layout,
                                        radius=OPT_RADIUS + 0.5,
                                        max_pairs=50000)
                out = pbd_repair(cur_layout, target, n, f2, s2,
                                 rng, iters=130)
                if out is not None:
                    bi, ac = consider(out[0])
                    best_improved = best_improved or bi
                    accepted_cur = accepted_cur or ac
        except Exception:
            best_improved = False
            accepted_cur = False

        if best_improved:
            fails, delta, boost = 0, min(0.05, delta * 1.5), 1.0
        elif accepted_cur:
            fails = max(0, fails - 1)
            boost = min(5.0, boost * 1.06)
            if delta < 2e-6:
                delta = 0.0025
            if cur_side > best_side * 1.015:
                set_current(best_layout, best_side)
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.003
            boost = min(5.0, boost * 1.1)
            if fails > 100:
                break
            if fails % 30 == 0 and cur_side > best_side * 1.002:
                set_current(best_layout, best_side)

    return best_layout, best_side


def large_shrink(n, layout, side, rng, deadline, layouts, attempts=220):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS,
                                   max_pairs=50000)
    delta = 0.004
    fails = 0
    for _ in range(int(attempts)):
        if time_left() < 0.45 or time.time() > deadline:
            break
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 100))
        cand = None
        try:
            if move < 26:
                cand = scale_shrink(best_layout, target, n, rng, iters=75)
            elif move < 48:
                start = split_cluster_shake(best_layout, rng, 1.0)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.6,
                                        max_pairs=45000)
                if len(f2):
                    out = repair_chain(start, target, n, f2, s2,
                                       rng, iters=75)
                    cand = None if out is None else out[0]
            elif move < 68 and n <= 1500:
                out = cluster_move(best_layout, target, n, rng, iters=60)
                cand = None if out is None else out[0]
            elif move < 82 and n <= 900:
                out = vacancy_reinsert(best_layout, target, n, rng,
                                       iters=50, max_candidates=44)
                cand = None if out is None else out[0]
            elif move < 90:
                start, _ = rigid_cluster_reassembly(best_layout, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.7,
                                        max_pairs=45000)
                out = pbd_repair(start, target, n, f2, s2, rng,
                                 iters=80 if n < 1000 else 55)
                cand = None if out is None else out[0]
            else:
                out = repair_chain(best_layout, target, n, first, second,
                                   rng, iters=75)
                cand = None if out is None else out[0]
            if cand is not None:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    first, second = neighbor_pairs(best_layout,
                                                   radius=OPT_RADIUS,
                                                   max_pairs=50000)
                    fails = 0
                    delta = min(0.05, delta * 1.5)
                    continue
        except Exception:
            pass
        fails += 1
        delta *= 0.85
        if delta < 2e-5:
            delta = 0.004
        if fails > 30:
            break
    try:
        if time_left() > 0.35:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            res = certify_candidate(n, rot)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
    except Exception:
        pass
    return best_layout, best_side


def write_output(nv, layout):
    key = str(nv)
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = center_layout(grid_layout(nv))

    res = certify_candidate(nv, arr)
    if res is None:
        g = center_layout(grid_layout(nv))
        res = certify_candidate(nv, g)
        if res is not None:
            arr = res[0]

    merged = {}
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                merged = loaded
    except Exception:
        merged = {}

    if res is not None:
        arr, side, _ = res
        old = merged.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            merged[key] = arr.tolist()
    elif key not in merged:
        merged[key] = center_layout(grid_layout(nv)).tolist()

    try:
        INCUMBENTS.write_text(json.dumps(merged))
    except Exception:
        pass

    out = {}
    try:
        if RESULT.exists():
            prev = json.loads(RESULT.read_text())
            if isinstance(prev, dict):
                out = prev
    except Exception:
        out = {}
    if key in merged:
        out[key] = merged[key]
    elif res is not None:
        out[key] = center_layout(res[0]).tolist()
    else:
        out[key] = center_layout(grid_layout(nv)).tolist()
    try:
        RESULT.write_text(json.dumps(out))
    except Exception:
        pass


def main():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}

    layouts = {str(k): v for k, v in cached.items() if isinstance(v, list)}
    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")
    if key in layouts:
        res = certify_candidate(n, layouts[key])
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
        write_output(n, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and (not np.isfinite(best_side) or
                                res[1] < best_side - 1e-12):
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.70
    seed_cap = min(deadline - 1.65, START_TIME + 5.65)

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
    except Exception:
        pass

    seeds = []

    if n >= 5 and time_left() > 2.8:
        try:
            seeds.extend(build_central_seeds(n, layouts))
        except Exception:
            pass

    if n > 1 and time_left() > 2.6:
        try:
            dl = min(seed_cap, time.time() + 1.25)
            from_deflate = []
            for mode in (0, 1, 2, 3, 4):
                if time_left() < 2.35 or time.time() > dl:
                    break
                got = deflate_repack(n, rng,
                                     target_side=best_side * 0.998,
                                     mode=mode,
                                     maxiter=110 if n <= 450 else 75)
                if got is not None:
                    arr, sd = got
                    if (len(arr) == n and np.all(np.isfinite(arr)) and
                            is_overlap_free(arr)):
                        from_deflate.append(center_layout(wrap_angles(arr)))
                if len(from_deflate) >= (3 if n <= 500 else 2):
                    break
            seeds.extend(from_deflate)
        except Exception:
            pass

    if n >= 6 and time_left() > 2.4:
        try:
            dl = min(seed_cap, time.time() + 0.85)
            seeds.extend(build_composition_seeds(
                n, layouts, rng, dl,
                budget=36 if n <= 500 else 20
            ))
        except Exception:
            pass

    if n >= 5 and time_left() > 2.2:
        try:
            corner_budget = 2.25 if n <= 700 else 1.45
            cd = min(seed_cap, time.time() + corner_budget)
            seeds.extend(corner_pack_candidates(n, layouts, rng, cd))
        except Exception:
            pass

    if 2 <= n <= 1200 and time_left() > 2.25:
        try:
            dl = min(seed_cap, time.time() + 0.75)
            from_growth = []
            adds = [1, 2] if n <= 500 else [1]
            for add in adds:
                if add >= n or time_left() < 2.0 or time.time() > dl:
                    break
                if base_layout_for_growth(n - add, layouts) is None:
                    continue
                got = grow_by_vacancy(
                    n, layouts, add, best_side * 0.998, rng,
                    iters=105 if add == 1 else 80,
                    max_candidates=120 if add == 1 else 80
                )
                if got is not None:
                    arr = center_layout(wrap_angles(np.asarray(got[0],
                                                               dtype=float)))
                    if (len(arr) == n and np.all(np.isfinite(arr)) and
                            is_overlap_free(arr)):
                        from_growth.append(arr)
            seeds.extend(from_growth)
        except Exception:
            pass

    if n >= 4 and time_left() > 2.25:
        try:
            dl = min(seed_cap, time.time() + 0.70)
            seeds.extend(build_five_block_seeds(
                n, layouts, rng, dl, best_side * 0.998,
                budget=5 if n <= 400 else 2
            ))
        except Exception:
            pass

    clean = []
    for s in seeds:
        try:
            arr = np.asarray(s, dtype=float)
        except Exception:
            continue
        if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and
                np.all(np.isfinite(arr))):
            clean.append(center_layout(wrap_angles(arr)))
    clean.sort(key=layout_side)
    uniq = []
    seen_sides = []
    for arr in clean:
        sd = layout_side(arr)
        if all(abs(sd - u) > 1e-9 for u in seen_sides):
            seen_sides.append(sd)
            uniq.append(arr)
    seeds = uniq[:42]

    for idx, seed in enumerate(seeds):
        if time_left() < 1.15:
            break
        sd = layout_side(seed)
        if sd >= best_side - 1e-9:
            continue
        if idx < 4:
            try:
                rot = best_global_rotation(seed, coarse=56, fine=16)
                if layout_side(rot) < layout_side(seed):
                    seed = rot
            except Exception:
                pass
        res = certify_candidate(n, seed)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]

    start_layout = None
    if seeds and time_left() > 2.0:
        for seed in seeds[:8]:
            sd = layout_side(seed)
            if (best_side * 0.999 < sd < best_side * 1.025 and
                    is_overlap_free(seed) and rng.random() < 0.55):
                start_layout = center_layout(seed)
                break

    if n <= LOCAL_N_MAX and time_left() > 1.0:
        try:
            sl, ss = improve_local(n, best_layout, best_side, rng, deadline,
                                   layouts, start_layout)
            if ss < best_side - 1e-12:
                res = certify_candidate(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass
    elif n > LOCAL_N_MAX and time_left() > 1.35:
        try:
            sl, ss = large_shrink(n, best_layout, best_side, rng, deadline,
                                  layouts,
                                  attempts=240 if n <= 1200 else 145)
            if ss < best_side - 1e-12:
                res = certify_candidate(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.42:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
    except Exception:
        pass

    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        final = center_layout(grid_layout(n))
    else:
        final = center_layout(res[0])

    write_output(n, final)


if __name__ == "__main__":
    main()
