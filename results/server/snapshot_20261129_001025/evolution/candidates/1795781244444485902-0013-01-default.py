import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parents[1]
INCUMBENTS = Path(__file__).with_name("incumbents.json")
BLOCKS_FILE = Path(__file__).with_name("blocks.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.2
START_TIME = time.time()
EXTRA_BLOCKS = {}

LOCAL_N_MAX = 360
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(arr):
    xy = arr[:, :2]
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)),
        float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)),
        float(np.max(xy[:, 1] + h)),
    )


def layout_side(layout):
    arr = np.asarray(layout, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
        return 0.0
    minx, maxx, miny, maxy = bounds(arr)
    return float(max(maxx - minx, maxy - miny))


def center_layout(layout):
    arr = np.asarray(layout, dtype=float).copy()
    if arr.ndim != 2 or len(arr) == 0:
        return arr
    minx, maxx, miny, maxy = bounds(arr)
    arr[:, 0] -= 0.5 * (minx + maxx)
    arr[:, 1] -= 0.5 * (miny + maxy)
    return arr


def wrap_angles(layout):
    arr = np.asarray(layout, dtype=float).copy()
    if len(arr):
        arr[:, 2] = (arr[:, 2] + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
    return arr


def rotate_layout(layout, angle):
    arr = np.asarray(layout, dtype=float).copy()
    if len(arr) and abs(angle) > 1e-15:
        c = math.cos(angle)
        s = math.sin(angle)
        x = arr[:, 0].copy()
        y = arr[:, 1].copy()
        arr[:, 0] = c * x - s * y
        arr[:, 1] = s * x + c * y
        arr[:, 2] += angle
    return wrap_angles(center_layout(arr))


def rotated_side(arr, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    xr = c * arr[:, 0] - s * arr[:, 1]
    yr = s * arr[:, 0] + c * arr[:, 1]
    th = arr[:, 2] + angle
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(max(
        np.max(xr + h) - np.min(xr - h),
        np.max(yr + h) - np.min(yr - h),
    ))


def best_global_rotation(layout, coarse=96, fine=24):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    minima = []
    for idx in range(cnum):
        if sides[idx] <= sides[(idx - 1) % cnum] + 1e-12 and sides[idx] <= sides[(idx + 1) % cnum] + 1e-12:
            minima.append(idx)
    minima = sorted(minima or [int(order[0])], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[int(order[0])])
    best_side = float(sides[int(order[0])])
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
    for a in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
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


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=40000):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        tree = cKDTree(np.ascontiguousarray(arr[:, :2]))
        pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
    except Exception:
        return np.array([], dtype=int), np.array([], dtype=int)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = arr[pairs[:, 0], :2] - arr[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        keep = np.argsort(dd)[:max_pairs]
        pairs = pairs[keep]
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
    arr = np.asarray(layout, dtype=float)
    if len(arr) <= 1 or len(first) == 0:
        return -1.0
    th = arr[:, 2]
    sep = _pair_terms(arr[:, 0], arr[:, 1], np.cos(th), np.sin(th), first, second)[-1]
    return float(np.max(np.min(sep, axis=1)))


def is_overlap_free(layout, radius=CHECK_RADIUS, tol=1e-7):
    arr = np.asarray(layout, dtype=float)
    if len(arr) <= 1:
        return True
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(arr, f, s) <= tol)


def perturb_layout(layout, rng, pos_sigma, ang_sigma, rotate_prob=0.0):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    arr[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    arr[:, 2] += rng.normal(0.0, ang_sigma, n)
    if rotate_prob > 0.0 and n:
        mask = rng.random(n) < rotate_prob
        if np.any(mask):
            arr[mask, 2] += rng.choice(
                [-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0],
                size=int(np.sum(mask)),
            )
    return wrap_angles(center_layout(arr))


def contact_pairs(layout, gap=0.065, radius=None, max_pairs=50000):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        f, s = np.triu_indices(n, 1)
    else:
        f, s = neighbor_pairs(
            arr,
            radius=OPT_RADIUS + 0.45 if radius is None else float(radius),
            max_pairs=max_pairs,
        )
    if len(f) == 0:
        return f, s
    th = arr[:, 2]
    sep = _pair_terms(arr[:, 0], arr[:, 1], np.cos(th), np.sin(th), f, s)[-1]
    min_sep = np.min(sep, axis=1)
    keep = min_sep > -float(gap)
    return np.ascontiguousarray(f[keep]), np.ascontiguousarray(s[keep])


def contacts_to_adjacency(n, first, second):
    adj = [[] for _ in range(n)]
    for a, b in zip(first.tolist(), second.tolist()):
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    return adj


def random_contact_subset(layout, rng, min_frac=0.16, max_frac=0.63):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 2:
        return np.arange(n, dtype=int)
    f, s = contact_pairs(arr, gap=0.085)
    adj = contacts_to_adjacency(n, f, s)
    good_starts = [i for i in range(n) if len(adj[i]) > 0]
    if good_starts and rng.random() < 0.86:
        start = int(good_starts[int(rng.integers(len(good_starts)))])
        lo = max(1, int(math.floor(min_frac * n)))
        hi = max(lo + 1, int(math.ceil(max_frac * n)))
        target = int(rng.integers(lo, min(n, hi) + 1))
        target = max(1, min(n, target))
        visited = {start}
        frontier = [start]
        guard = 0
        while frontier and len(visited) < target and guard < 8 * n:
            guard += 1
            v = int(frontier[int(rng.integers(len(frontier)))])
            neigh = [u for u in adj[v] if u not in visited]
            if not neigh:
                frontier.remove(v)
                continue
            u = int(neigh[int(rng.integers(len(neigh)))])
            visited.add(u)
            frontier.append(u)
        idx = sorted(visited)
    else:
        k = int(rng.integers(max(1, int(0.18 * n)), max(2, int(0.82 * n)) + 1))
        idx = sorted(int(i) for i in rng.choice(n, min(n, k), replace=False))
    if len(idx) >= n and n > 3:
        drop = int(idx[int(rng.integers(len(idx)))])
        idx = [i for i in idx if i != drop]
    if not idx:
        idx = [int(rng.integers(n))]
    return np.asarray(idx, dtype=int)


def cluster_transform(layout, idx, rng):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n == 0:
        return arr
    sel = np.asarray(sorted(set(int(i) for i in idx)), dtype=int)
    if len(sel) == 0:
        return arr
    side = max(1e-6, layout_side(arr))
    cx = float(np.mean(arr[sel, 0]))
    cy = float(np.mean(arr[sel, 1]))
    op = int(rng.integers(0, 100))
    if op < 54:
        ang = float(rng.choice([
            -math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0,
        ])) + float(rng.normal(0.0, 0.055))
        c = math.cos(ang)
        s = math.sin(ang)
        dx = arr[sel, 0] - cx
        dy = arr[sel, 1] - cy
        arr[sel, 0] = cx + c * dx - s * dy
        arr[sel, 1] = cy + s * dx + c * dy
        arr[sel, 2] += ang
    elif op < 76:
        axis = int(rng.integers(0, 3))
        dx = arr[sel, 0] - cx
        dy = arr[sel, 1] - cy
        if axis == 0:
            arr[sel, 0] = cx - dx
        elif axis == 1:
            arr[sel, 1] = cy - dy
        else:
            arr[sel, 0] = cx + dy
            arr[sel, 1] = cy + dx
        arr[sel, 2] = -arr[sel, 2]
    else:
        shift = rng.normal(0.0, 0.18 * side, 2)
        arr[sel, 0] += float(shift[0])
        arr[sel, 1] += float(shift[1])
        arr[sel, 2] += rng.normal(0.0, 0.13, len(sel))
    return wrap_angles(center_layout(arr))


def cluster_perturb(layout, rng, strength=1.0):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n <= 1:
        return arr
    idx = random_contact_subset(arr, rng)
    arr = cluster_transform(arr, idx, rng)
    if len(idx):
        arr[idx, :2] += rng.normal(0.0, 0.012 * float(strength), (len(idx), 2))
        arr[idx, 2] += rng.normal(0.0, 0.025 * float(strength), len(idx))
    return wrap_angles(center_layout(arr))


def rigid_rotate_subset(layout, idx, angle, shift, rng=None):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    idx = np.asarray(sorted(set(int(i) for i in idx)), dtype=int)
    if len(idx) == 0 or len(idx) > len(arr):
        return wrap_angles(arr)
    sub = arr[idx].copy()
    piv = sub[:, :2].mean(axis=0)
    c = math.cos(angle)
    s = math.sin(angle)
    x = sub[:, 0] - piv[0]
    y = sub[:, 1] - piv[1]
    sub[:, 0] = c * x - s * y + piv[0] + float(shift[0])
    sub[:, 1] = s * x + c * y + piv[1] + float(shift[1])
    sub[:, 2] += angle
    arr[idx] = sub
    return wrap_angles(center_layout(arr))


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003):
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
    for it_no in range(iters):
        if (it_no & 3) == 0 and time_left() <= 0.06:
            return None
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if np.any(lo > hi + 1e-12):
            return None
        arr[:, 0] = np.clip(arr[:, 0], lo, hi)
        arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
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
                if len(f_new) > 0:
                    first, second = f_new, s_new
            if n <= 120 and rng.random() < 0.32:
                kk = max(1, min(n, int(0.08 * n) + 1))
                pick = rng.choice(n, size=kk, replace=False)
                arr[pick, 2] += rng.choice(
                    [-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0],
                    size=kk,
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


def pbd_soft(layout, target_side, n, first, second, rng=None,
             iters=70, damp=0.72, shake=0.004):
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
        if (it_no & 7) == 0 and time_left() <= 0.06:
            return None
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        mid = 0.5 * (lo + hi)
        wid = np.maximum(0.5 * (hi - lo), 0.0)
        arr[:, 0] = np.clip(arr[:, 0], mid - wid, mid + wid)
        arr[:, 1] = np.clip(arr[:, 1], mid - wid, mid + wid)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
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
        if stuck > 12 and rng is not None:
            arr[:, :2] += rng.normal(0.0, shake, (n, 2))
            arr[:, 2] += rng.normal(0.0, 0.02, n)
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
    return wrap_angles(center_layout(arr))


def repair_chain(layout, target_side, n, first, second, rng, iters=130):
    out = pbd_repair(layout, target_side, n, first, second, rng, iters=iters)
    if out is not None:
        return out
    if time_left() <= 0.22:
        return None
    soft = pbd_soft(
        layout, target_side, n, first, second, rng,
        iters=max(32, iters // 2),
    )
    if soft is None:
        return None
    f2, s2 = neighbor_pairs(soft, radius=OPT_RADIUS + 0.4, max_pairs=50000)
    if len(f2) == 0 and n > 1:
        f2, s2 = np.triu_indices(n, 1)
    rel, _ = relax_energy(soft, target_side, n, f2, s2, maxiter=max(42, iters // 2), penalty=8.0)
    return pbd_repair(rel, target_side, n, f2, s2, rng, iters=max(55, iters // 2))


def cluster_move(layout, target_side, n, rng, iters=130):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or n < 3 or target_side <= 1e-9:
        return None
    idx = random_contact_subset(arr, rng)
    if len(idx) < 2 or len(idx) >= n:
        k = int(rng.integers(2, min(n, max(3, n // 2)) + 1))
        idx = np.asarray(rng.choice(n, size=k, replace=False), dtype=int)
    ang = float(rng.choice([
        -math.pi / 4.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 2.0,
        0.0, 0.0,
    ]))
    if abs(ang) < 1e-12:
        ang = float(rng.normal(0.0, 0.055))
    moved = rigid_rotate_subset(
        arr, idx, ang,
        (float(rng.normal(0.0, 0.025)), float(rng.normal(0.0, 0.025))),
    )
    f, s = neighbor_pairs(moved, radius=OPT_RADIUS + 0.45, max_pairs=50000)
    if len(f) == 0 and n > 1:
        f, s = np.triu_indices(n, 1)
    return repair_chain(moved, target_side, n, f, s, rng, iters=iters)


def hinge_rotate_layout(layout, idx, pivot, angle):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    idx = np.asarray(sorted(set(int(i) for i in idx)), dtype=int)
    if len(idx) == 0 or len(arr) == 0:
        return wrap_angles(arr)
    c = math.cos(angle)
    s = math.sin(angle)
    dx = arr[idx, 0] - float(pivot[0])
    dy = arr[idx, 1] - float(pivot[1])
    arr[idx, 0] = float(pivot[0]) + c * dx - s * dy
    arr[idx, 1] = float(pivot[1]) + s * dx + c * dy
    arr[idx, 2] += angle
    return wrap_angles(center_layout(arr))


def hinge_move_params(layout, rng):
    arr = center_layout(np.asarray(layout, dtype=float))
    n = len(arr)
    if n < 3:
        return None
    try:
        f, s = contact_pairs(arr, gap=0.14, radius=OPT_RADIUS + 0.25, max_pairs=50000)
    except Exception:
        return None
    if len(f) == 0:
        return None
    adj = contacts_to_adjacency(n, f, s)
    starts = [i for i in range(n) if len(adj[i]) > 0]
    if not starts:
        return None
    seed = int(starts[int(rng.integers(len(starts)))])
    lo = max(2, int(math.floor(0.10 * n)))
    hi = max(lo + 1, int(math.ceil(0.56 * n)) + 1)
    target = int(rng.integers(lo, min(n, hi) + 1))
    target = max(2, min(n - 1, target))
    sel = {seed}
    frontier = [seed]
    guard = 0
    while frontier and len(sel) < target and guard < 8 * n:
        guard += 1
        v = int(frontier[int(rng.integers(len(frontier)))])
        neigh = [u for u in adj[v] if u not in sel]
        if not neigh:
            frontier.remove(v)
            continue
        u = int(neigh[int(rng.integers(len(neigh)))])
        sel.add(u)
        frontier.append(u)
    if len(sel) >= n:
        sel.discard(seed)
    idx = np.asarray(sorted(sel), dtype=int)
    if len(idx) == 0 or len(idx) >= n:
        return None
    inside = np.zeros(n, dtype=bool)
    inside[idx] = True
    boundary = []
    for a, b in zip(f.tolist(), s.tolist()):
        if inside[a] and not inside[b]:
            boundary.append((int(a), int(b)))
        elif inside[b] and not inside[a]:
            boundary.append((int(b), int(a)))
    if boundary:
        u, v = boundary[int(rng.integers(len(boundary)))]
    else:
        a, b = int(f[int(rng.integers(len(f)))]), int(s[int(rng.integers(len(f)))])
        u, v = a, b
    pivot = 0.5 * (arr[u, :2] + arr[v, :2]) + rng.normal(0.0, 0.035, 2)
    if rng.random() < 0.10:
        ang = math.pi if rng.random() < 0.5 else -math.pi
    else:
        ang = (math.pi / 2.0) if rng.random() < 0.5 else (-math.pi / 2.0)
    ang += float(rng.normal(0.0, 0.045))
    return idx, pivot, ang


def hinge_contact_candidates(n, layout, side, rng, deadline, count=8):
    if n <= 2 or side <= 1e-9:
        return []
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return []
    deltas = [0.0025, 0.005, 0.009, 0.014, 0.022, 0.032, 0.045, 0.06]
    results = []
    attempts = max(4, int(count) * 2)
    for a in range(attempts):
        if time_left() <= 0.34 or time.time() > deadline:
            break
        params = hinge_move_params(arr, rng)
        if params is None:
            continue
        idx, pivot, ang = params
        start = hinge_rotate_layout(arr, idx, pivot, ang)
        target = float(side) * (1.0 - deltas[a % len(deltas)])
        if target <= 1e-9:
            break
        f, s = neighbor_pairs(start, radius=OPT_RADIUS + 0.75, max_pairs=50000)
        if len(f) == 0 and n > 1:
            f, s = np.triu_indices(n, 1)
        iters = 150 if n <= 300 else 85
        out = repair_chain(start, target, n, f, s, rng, iters=iters)
        if out is not None:
            results.append(out[0])
        if n <= 240 and a % 3 == 0 and time_left() > 0.50:
            try:
                rel, _, ov = direct_relax_adaptive(
                    start, n, f, s,
                    target_side=target,
                    maxiter=60 if n <= 140 else 48,
                )
                if ov <= 1e-7:
                    results.append(rel)
                else:
                    f2, s2 = neighbor_pairs(rel, radius=OPT_RADIUS + 0.65, max_pairs=50000)
                    if len(f2) == 0 and n > 1:
                        f2, s2 = np.triu_indices(n, 1)
                    out2 = repair_chain(rel, target, n, f2, s2, rng, iters=75)
                    if out2 is not None:
                        results.append(out2[0])
            except Exception:
                pass
    uniq = []
    for cand in sorted(results, key=layout_side):
        if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
            continue
        sd = layout_side(cand)
        if all(abs(sd - layout_side(u)) > 1e-9 for u in uniq):
            uniq.append(cand)
            if len(uniq) >= int(count):
                break
    return uniq


def _vacancy_candidates(idx, arr, half, rng, count=120):
    theta0 = float(arr[idx, 2])
    angles = np.array([theta0, 0.0, math.pi / 4.0, -math.pi / 4.0], dtype=float)
    g = 8 if count < 220 else 10
    parts = []
    for a in angles:
        h = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        lo_x, hi_x = -half + h, half - h
        lo_y, hi_y = -half + h, half - h
        if lo_x > hi_x + 1e-12 or lo_y > hi_y + 1e-12:
            continue
        xs = np.linspace(lo_x, hi_x, g)
        ys = np.linspace(lo_y, hi_y, g)
        xx, yy = np.meshgrid(xs, ys)
        parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, a)]))
    rcount = max(20, int(count) // 2)
    a_rand = rng.normal(theta0, 0.18, rcount)
    mix = max(4, rcount // 3)
    a_rand[:mix] = rng.choice(angles, size=mix)
    x = rng.uniform(-half, half, rcount)
    y = rng.uniform(-half, half, rcount)
    parts.append(np.column_stack([x, y, a_rand]))
    cand = np.vstack(parts)
    th = cand[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    ok = ((np.abs(cand[:, 0]) + h <= half + 1e-9) &
          (np.abs(cand[:, 1]) + h <= half + 1e-9) &
          np.all(np.isfinite(cand), axis=1))
    return cand[ok]


def _candidate_overlap(cands, existing, arr):
    C = len(cands)
    M = len(existing)
    if C == 0:
        return np.array([], dtype=float)
    if M == 0:
        return np.full(C, -1.0)
    ex = arr[np.asarray(existing, dtype=int)]
    allsq = np.vstack([cands, ex])
    th = allsq[:, 2]
    first = np.repeat(np.arange(C), M)
    second = np.tile(np.arange(C, C + M), C)
    sep = _pair_terms(
        allsq[:, 0], allsq[:, 1], np.cos(th), np.sin(th), first, second
    )[-1]
    minsep = np.min(sep, axis=1).reshape(C, M)
    return np.max(minsep, axis=1)


def vacancy_reinsert(layout, target_side, n, rng, iters=110, max_candidates=120):
    if n <= 1 or target_side <= 1e-9:
        return None
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target_side)
    if half <= 0.0:
        return None

    max_k = min(6, n - 1)
    if max_k < 2:
        k = n
    else:
        k = int(rng.integers(2, max_k + 1))

    minx, maxx, miny, maxy = bounds(arr)
    edge = np.minimum.reduce([
        arr[:, 0] - minx, maxx - arr[:, 0],
        arr[:, 1] - miny, maxy - arr[:, 1],
    ])
    if rng.random() < 0.70:
        cutoff = np.percentile(edge, 45.0)
        pool = np.where(edge <= cutoff)[0]
        seed = int(rng.choice(pool)) if len(pool) else int(rng.integers(n))
    else:
        seed = int(rng.integers(n))
    d = (arr[:, 0] - arr[seed, 0]) ** 2 + (arr[:, 1] - arr[seed, 1]) ** 2
    d[seed] = -1.0
    order = np.argsort(d)
    removed = [seed] + [int(i) for i in order[:max(0, k - 1)]]
    if rng.random() < 0.25:
        removed = list(rng.choice(n, size=k, replace=False))
    removed = np.asarray(removed, dtype=int)

    keep = np.ones(n, dtype=bool)
    keep[removed] = False
    existing = [int(i) for i in np.where(keep)[0]]
    out = arr.copy()
    order = removed.tolist()
    rng.shuffle(order)

    for idx in order:
        cands = _vacancy_candidates(int(idx), out, half, rng, count=max_candidates)
        if len(cands) == 0:
            return None
        ov = _candidate_overlap(cands, existing, out)
        best = int(np.argmin(ov))
        out[idx] = cands[best]
        existing.append(int(idx))

    out = center_layout(wrap_angles(out))
    f, s = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=50000)
    if len(f) == 0 and n > 1:
        f, s = np.triu_indices(n, 1)
    if len(f) == 0 or max_overlap(out, f, s) <= 1e-7:
        side = layout_side(out)
        if side <= target_side + 1e-6:
            return out, side
    return repair_chain(out, target_side, n, f, s, rng, iters=iters)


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
        np.add.at(gth, second[ii], cf * 0.5 * (np.sign(duj_i) * dvj_i - np.sign(dvj_i) * duj_i))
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
        np.add.at(gth, first[jj], cf * 0.5 * (np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
    return energy


def energy_grad(flat, n, first, second, half_side, penalty=1.0):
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, float(penalty), energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_energy(layout, side, n, first, second, maxiter=90, penalty=1.0):
    if time_left() <= 0.08:
        return center_layout(np.asarray(layout, dtype=float)), None
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    max_it = int(maxiter)
    if time_left() < 0.9:
        max_it = max(10, min(max_it, 10 + int(70 * max(0.0, time_left()))))
    try:
        res = minimize(
            energy_grad, x0, args=(n, first, second, half, float(penalty)), method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": max_it, "ftol": 1e-15, "gtol": 1e-10, "maxls": 35, "maxcor": 20},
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, penalty, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def direct_relax(layout, n, first, second, penalty=80.0, maxiter=140):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 0:
        return arr, 0.0, -1.0
    if n <= 1:
        return arr, layout_side(arr), -1.0
    if time_left() <= 0.08:
        return arr, layout_side(arr), 1.0
    limit = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    max_it = int(maxiter)
    if time_left() < 0.9:
        max_it = max(12, min(max_it, 12 + int(80 * max(0.0, time_left()))))
    try:
        res = minimize(
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": max_it, "ftol": 1e-15, "gtol": 1e-10, "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def direct_relax_adaptive(layout, n, first, second, target_side=None, maxiter=100):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 1 or len(first) == 0:
        return direct_relax(arr, n, first, second, penalty=120.0, maxiter=maxiter)
    if time_left() <= 0.08:
        return arr, layout_side(arr), 0.0
    penalties = [45.0, 160.0, 520.0] if n <= 120 else [70.0, 260.0]
    stage_it = max(12, int(maxiter) // (len(penalties) + 1))
    cur = arr
    best_arr = arr
    best_side = layout_side(arr)
    best_ov = max_overlap(arr, first, second)
    if best_ov <= 1e-7 and target_side is not None and best_side <= float(target_side) + 1e-6:
        return best_arr, best_side, best_ov
    for pen in penalties:
        if time_left() <= 0.08:
            break
        out, s, ov = direct_relax(cur, n, first, second, penalty=float(pen), maxiter=stage_it)
        if out is None or len(out) != n or not np.all(np.isfinite(out)):
            continue
        if ov <= 1e-7:
            if best_ov > 1e-7 or s < best_side - 1e-12:
                best_arr, best_side, best_ov = out, s, ov
            if target_side is None or s <= float(target_side) + 1e-6:
                return out, s, ov
            cur = out
        else:
            cur = out
            if best_ov > 1e-7 and s < best_side - 1e-12:
                best_arr, best_side, best_ov = out, s, ov
    if time_left() > 0.10:
        out, s, ov = direct_relax(cur, n, first, second, penalty=700.0,
                                  maxiter=max(12, int(maxiter) // 3))
        if ov <= 1e-7 and (best_ov > 1e-7 or s < best_side - 1e-12):
            return out, s, ov
    return best_arr, best_side, best_ov


def get_cached(m, layouts):
    key = str(m)
    for pool in (layouts, EXTRA_BLOCKS):
        if key in pool and isinstance(pool[key], (list, np.ndarray)) and len(pool[key]) == m:
            try:
                arr = np.asarray(pool[key], dtype=float)
            except Exception:
                continue
            if arr.ndim == 2 and arr.shape[1] == 3 and np.all(np.isfinite(arr)):
                return center_layout(wrap_angles(arr))
    return None


def _vertex_coords(layout):
    arr = np.asarray(layout, dtype=float)
    if len(arr) == 0:
        return np.array([]), np.array([])
    c = np.cos(arr[:, 2])
    s = np.sin(arr[:, 2])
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
    cx = 0.5 * (uc + vc)
    cy = 0.5 * (uc - vc)
    arr[:, 0] -= cx
    arr[:, 1] -= cy
    return arr, float(0.5 * max(U.max() - U.min(), V.max() - V.min()))


def best_l1_rotation(layout, coarse=48, fine=16):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        if len(arr) == 1:
            return rotate_layout(arr, math.pi / 4.0)
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    vals = np.array([l1_min_radius(rotate_layout(arr, float(a))) for a in angles])
    order = np.argsort(vals)
    minima = []
    for idx in range(cnum):
        if vals[idx] <= vals[(idx - 1) % cnum] + 1e-12 and vals[idx] <= vals[(idx + 1) % cnum] + 1e-12:
            minima.append(idx)
    minima = sorted(minima or [int(order[0])], key=lambda i: vals[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[int(order[0])])
    best_val = float(vals[int(order[0])])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda a: l1_min_radius(rotate_layout(arr, float(a))),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(vals[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(vals[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s = l1_min_radius(rotate_layout(arr, float(a)))
        if s < best_val - 1e-13:
            best_val, best_angle = s, float(a)
    return rotate_layout(arr, best_angle)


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
    max_abs_x = float(np.max(np.abs(X)))
    max_abs_y = float(np.max(np.abs(Y)))
    S = max(2.0 * b + c, 2.0 * max_abs_x, 2.0 * max_abs_y) + 1e-9
    if S <= 1e-9:
        return None
    blk[:, 0] += S / 2.0
    blk[:, 1] += S / 2.0
    parts = [blk]
    for sx in (0, 1):
        x0 = 0.0 if sx == 0 else S - b
        for sy in (0, 1):
            y0 = 0.0 if sy == 0 else S - b
            xs = x0 + np.arange(b) + 0.5
            ys = y0 + np.arange(b) + 0.5
            xx, yy = np.meshgrid(xs, ys)
            parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]))
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_central_seeds(n, layouts, rng, deadline, budget=1):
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


def compose_corner(n, b, block_layout, corner=0, mirror_x=False, mirror_y=False):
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
        blk = best_global_rotation(wrap_angles(center_layout(blk)), coarse=40, fine=12)
    except Exception:
        blk = wrap_angles(center_layout(blk))
    minx, maxx, miny, maxy = bounds(blk)
    x0 = 0 if corner in (0, 2) else k - b
    y0 = 0 if corner in (0, 1) else k - b
    if x0 == 0:
        blk[:, 0] += b - maxx
    else:
        blk[:, 0] += (k - b) - minx
    if y0 == 0:
        blk[:, 1] += b - maxy
    else:
        blk[:, 1] += (k - b) - miny
    rest = []
    for row in range(k):
        for col in range(k):
            if x0 <= col < x0 + b and y0 <= row < y0 + b:
                continue
            rest.append([col + 0.5, row + 0.5, 0.0])
    if rest:
        arr = np.vstack([blk, np.asarray(rest, dtype=float)])
    else:
        arr = blk
    return wrap_angles(center_layout(arr))


def build_composition_seeds(n, layouts, rng, deadline, budget=56):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = []
    for b in range(k - 1, max(1, k - 7), -1):
        b_candidates.append(b)
    for b in (2, 3, 4, 5, 6, 7, 8):
        if b < k:
            b_candidates.append(b)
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
                    if time_left() < 1.55 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner, mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(cand)
                        budget -= 1
    base = get_cached(n - 1, layouts) if n > 1 else None
    if base is not None and len(base) == n - 1 and budget > 0:
        arr = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr)
        for kk in range(8):
            if time_left() < 1.55:
                break
            if kk < 4:
                x = rng.uniform(minx - 0.3, maxx + 0.3)
                y = rng.uniform(miny - 0.3, maxy + 0.3)
            else:
                side_id, u, off = kk % 4, rng.uniform(miny, maxy), 0.55
                if side_id == 0:
                    x, y = maxx + off, u
                elif side_id == 1:
                    x, y = minx - off, u
                elif side_id == 2:
                    x, y = rng.uniform(minx, maxx), maxy + off
                else:
                    x, y = rng.uniform(minx, maxx), miny - off
            theta = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0])) + rng.normal(0.0, 0.02)
            cand = np.vstack([arr, [x, y, theta]])
            seeds.append(wrap_angles(center_layout(cand)))
    return seeds


def collect_block_specs(n, layouts, limit=42):
    specs = []
    for key, val in layouts.items():
        try:
            m = int(key)
        except Exception:
            continue
        if m < 1 or m >= n or not isinstance(val, list):
            continue
        try:
            arr = np.asarray(val, dtype=float)
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
            continue
        arr = center_layout(wrap_angles(arr))
        s = layout_side(arr)
        if s <= 1e-9:
            continue
        specs.append((m, arr, s, "c" + key))
    for m in range(1, min(40, n)):
        arr = grid_layout(m)
        s = layout_side(arr)
        specs.append((m, arr, s, "g" + str(m)))
    best = {}
    for item in specs:
        m = item[0]
        if m not in best or item[2] < best[m][2] - 1e-9:
            best[m] = item
    specs = list(best.values())
    specs.sort(key=lambda it: (-(it[0] / max(it[2] * it[2], 1e-9)), -it[0]))
    if len(specs) > limit:
        top = specs[:limit]
        ids = set(it[3] for it in top)
        extra = sorted(specs, key=lambda it: -it[0])[:min(12, len(specs))]
        for it in extra:
            if it[3] not in ids:
                top.append(it)
                ids.add(it[3])
        specs = top
    return [{"m": m, "arr": arr, "side": s, "id": sid} for m, arr, s, sid in specs]


def place_items(items, S):
    out = []
    for sp, corner in items:
        s = sp["side"]
        if corner == 0:
            x0, y0 = 0.0, 0.0
        elif corner == 1:
            x0, y0 = S - s, 0.0
        elif corner == 2:
            x0, y0 = 0.0, S - s
        else:
            x0, y0 = S - s, S - s
        out.append((sp, corner, float(x0), float(y0), float(x0 + s), float(y0 + s)))
    return out


def free_cells_for(K, placed, need=None, collect=False):
    count = 0
    free = []
    for i in range(K):
        cx0, cx1 = float(i), float(i + 1)
        for j in range(K):
            cy0, cy1 = float(j), float(j + 1)
            blocked = False
            for _, _, x0, y0, x1, y1 in placed:
                if x0 < cx1 - 1e-12 and x1 > cx0 + 1e-12 and y0 < cy1 - 1e-12 and y1 > cy0 + 1e-12:
                    blocked = True
                    break
            if not blocked:
                count += 1
                if collect:
                    free.append((i, j))
                if need is not None and count >= need and not collect:
                    return count, free
    return count, free


def pack_set_S(n, items, maxK=None):
    if not items:
        return None
    sum_m = sum(sp["m"] for sp, corner in items)
    g = n - sum_m
    if g < 0:
        return None
    max_s = max(sp["side"] for sp, corner in items)
    baseK = int(math.ceil(math.sqrt(max(1, n)))) + 8
    if maxK is None:
        maxK = max(baseK, int(math.ceil(max_s)) + 2)
    for K in range(0, maxK + 1):
        S = max(float(K), max_s)
        placed = place_items(items, S)
        ok = True
        for a in range(len(placed)):
            _, _, ax0, ay0, ax1, ay1 = placed[a]
            for b in range(a + 1, len(placed)):
                _, _, bx0, by0, bx1, by1 = placed[b]
                if min(ax1, bx1) - max(ax0, bx0) > 1e-9 and min(ay1, by1) - max(ay0, by0) > 1e-9:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if g == 0:
            return S, K, placed
        cnt, _ = free_cells_for(K, placed, need=g, collect=False)
