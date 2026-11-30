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
    rel, _ = relax_energy(soft, target_side, n, f2, s2, maxiter=max(42, iters // 2))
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
                rel, _, ov = direct_relax(
                    start, n, f, s,
                    penalty=160.0 if n <= 140 else 120.0,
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, 1.0, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_energy(layout, side, n, first, second, maxiter=90):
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
            energy_grad, x0, args=(n, first, second, half), method="L-BFGS-B", jac=True,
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
        if cnt >= g:
            return S, K, placed
    return None


def build_mosaic(n, items, rng=None):
    res = pack_set_S(n, items)
    if res is None:
        return None
    S, K, placed = res
    sum_m = sum(sp["m"] for sp, corner in items)
    g = n - sum_m
    if g < 0:
        return None
    free = []
    if g > 0:
        _, free = free_cells_for(K, placed, collect=True)
        if len(free) < g:
            return None
        cx = cy = 0.5 * K
        free.sort(key=lambda ij: ((ij[0] + 0.5 - cx) ** 2 + (ij[1] + 0.5 - cy) ** 2))
        free = free[:g]
    parts = []
    for sp, corner, x0, y0, x1, y1 in placed:
        arr = np.asarray(sp["arr"], dtype=float).copy()
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x0 - minx
        arr[:, 1] += y0 - miny
        parts.append(arr)
    if g > 0:
        grid = np.array([[i + 0.5, j + 0.5, 0.0] for i, j in free], dtype=float)
        parts.append(grid)
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n:
        return None
    return wrap_angles(center_layout(arr))


def mosaic_candidates(n, layouts, rng, deadline, max_candidates=20, beam=7):
    specs = collect_block_specs(n, layouts, limit=42)
    if not specs:
        return []
    corners = [0, 1, 2, 3]
    states = [((), 0)]
    results = []
    built_keys = set()
    cache = {}
    for layer in range(4):
        if time.time() > deadline or time_left() < 1.2:
            break
        new = list(states)
        for items, sum_m in states:
            used = set(sp["id"] for sp, _ in items)
            for sp in specs:
                if sp["id"] in used:
                    continue
                nm = sum_m + sp["m"]
                if nm > n:
                    continue
                new.append((items + ((sp, corners[layer]),), nm))
        seen = set()
        evals = []
        for items, sum_m in new:
            key = tuple((sp["id"], c) for sp, c in items)
            if key in seen:
                continue
            seen.add(key)
            if key in cache:
                S = cache[key]
            else:
                if not items:
                    S = float(math.ceil(math.sqrt(n)))
                else:
                    res = pack_set_S(n, items)
                    S = float(res[0]) if res is not None else float("inf")
                cache[key] = S
            if S < float("inf"):
                evals.append((S, -float(sum_m), items, sum_m))
        if not evals:
            break
        evals.sort(key=lambda t: (t[0], t[1]))
        for S, neg, items, sum_m in evals[:6]:
            if not items:
                continue
            key = tuple((sp["id"], c) for sp, c in items)
            if key in built_keys:
                continue
            built_keys.add(key)
            arr = build_mosaic(n, items, rng)
            if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
                results.append(arr)
        states = [(items, sum_m) for S, neg, items, sum_m in evals[:beam]]
        if time.time() > deadline:
            break
    uniq = []
    seen_sides = []
    for arr in sorted(results, key=layout_side):
        side = layout_side(arr)
        if all(abs(side - s) > 1e-8 for s in seen_sides):
            seen_sides.append(side)
            uniq.append(arr)
            if len(uniq) >= max_candidates:
                break
    return uniq


def random_start_layout(n, target, rng):
    if n <= 1:
        return grid_layout(n)
    if rng.random() < 0.55:
        arr = grid_layout(n).copy()
        w = math.isqrt(n - 1) + 1
        scale = max(1e-6, float(target) / float(w))
        arr[:, :2] *= scale
        arr[:, :2] += rng.normal(0.0, 0.025 * target / math.sqrt(n + 1.0), (n, 2))
    else:
        arr = np.zeros((n, 3), dtype=float)
        rad = max(0.5, 0.45 * target)
        arr[:, 0] = rng.uniform(-rad, rad, n)
        arr[:, 1] = rng.uniform(-rad, rad, n)
    mask = rng.random(n) < 0.45
    if np.any(mask):
        k = int(np.sum(mask))
        arr[mask, 2] = rng.choice(
            [0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0],
            size=k,
        )
        arr[mask, 2] += rng.normal(0.0, 0.03, k)
    rest = ~mask
    if np.any(rest):
        arr[rest, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0, int(np.sum(rest)))
    return wrap_angles(center_layout(arr))


def structured_starts(n, target, rng, count=10):
    if n <= 0:
        return []
    target = float(max(target, 1.0))
    out = []
    base_r = max(1, int(round(math.sqrt(n))))
    for _ in range(max(2, int(count))):
        r = int(rng.integers(max(1, base_r - 2), min(n, base_r + 4) + 1))
        counts = [1] * r
        rem = n - r
        if rem < 0:
            r = n
            counts = [1] * r
            rem = 0
        for _k in range(rem):
            counts[int(rng.integers(r))] += 1
        if rng.random() < 0.5:
            counts = sorted(counts, reverse=True)
        rows = []
        y = 0.0
        for c in counts:
            if c <= 0:
                continue
            xs = np.arange(c, dtype=float) - 0.5 * (c - 1)
            xs += rng.uniform(-0.15, 0.15)
            th = np.zeros(c, dtype=float)
            if rng.random() < 0.65:
                frac = rng.uniform(0.0, 0.55)
                mask = rng.random(c) < frac
                if np.any(mask):
                    th[mask] = rng.choice(
                        [-math.pi / 4.0, math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0],
                        size=int(np.sum(mask)),
                    )
            row = np.column_stack((xs, np.full(c, y), th))
            rows.append(row)
            y += 1.0 + rng.uniform(-0.06, 0.06)
        if not rows:
            continue
        arr = np.vstack(rows)
        arr = center_layout(wrap_angles(arr))
        s = layout_side(arr)
        if s > 1e-9:
            arr[:, :2] *= target / (s * 1.02)
        arr = wrap_angles(center_layout(arr))
        out.append(arr)

    for _ in range(max(2, int(count) // 2)):
        arr = grid_layout(n).copy()
        w = math.isqrt(max(1, n - 1)) + 1
        if w > 0:
            arr[:, :2] *= target / (w + 0.15)
        mask = rng.random(n) < 0.45
        if np.any(mask):
            arr[mask, 2] = rng.choice(
                [0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0],
                size=int(np.sum(mask)),
            )
        arr[:, 2] += rng.normal(0.0, 0.04, n)
        arr = wrap_angles(center_layout(arr))
        out.append(arr)
    return out


def clamp_to_box(arr, side):
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    half = 0.5 * float(side)
    lo = -half + h
    hi = half - h
    bad = lo > hi + 1e-12
    if np.any(bad):
        mid = 0.5 * (lo + hi)
        lo = np.where(bad, mid, lo)
        hi = np.where(bad, mid, hi)
    arr[:, 0] = np.clip(arr[:, 0], lo, hi)
    arr[:, 1] = np.clip(arr[:, 1], lo, hi)
    return arr


def scale_for_target(layout, target, mode, rng=None):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) == 0 or target <= 1e-12:
        return arr
    minx, maxx, miny, maxy = bounds(arr)
    w = max(0.0, maxx - minx)
    h = max(0.0, maxy - miny)
    if w <= 1e-12 and h <= 1e-12:
        return arr

    def cl(f):
        return float(np.clip(f, 0.45, 1.65))

    if mode == 0:
        span = max(w, h)
        f = cl(target / span) if span > 1e-12 else 1.0
        arr[:, 0] *= f
        arr[:, 1] *= f
    elif mode == 1:
        if w >= h and w > 1e-12:
            arr[:, 0] *= cl(target / w)
        elif h > 1e-12:
            arr[:, 1] *= cl(target / h)
    elif mode == 2:
        if w > 1e-12:
            arr[:, 0] *= cl(target / w)
        if h > 1e-12:
            arr[:, 1] *= cl(target / h)
    else:
        span = max(w, h)
        f = cl(target / span) if span > 1e-12 else 1.0
        arr[:, 0] *= f
        arr[:, 1] *= f
        if rng is not None:
            arr[:, 0] += float(rng.normal(0.0, 0.006)) * arr[:, 1]
    arr = center_layout(arr)
    if rng is not None and mode == 2:
        mask = rng.random(len(arr)) < 0.15
        if np.any(mask):
            arr[mask, 2] += rng.normal(0.0, 0.006, int(np.sum(mask)))
    return wrap_angles(arr)


def scaled_shrink_candidates(n, layout, side, rng, deadline, count=10):
    if n <= 1 or side <= 1e-9:
        return []
    base = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(base) != n or not np.all(np.isfinite(base)):
        return []
    lower = math.sqrt(max(1.0, float(n)))
    deltas = [0.004, 0.008, 0.014, 0.022, 0.032, 0.045, 0.06, 0.08, 0.10, 0.13]
    modes = [0, 2, 1, 0, 2, 2, 1, 0, 2, 1]
    attempts = max(4, int(count))
    if n <= 90:
        attempts = max(attempts, int(count) + 4)
    if n > 300:
        attempts = min(attempts, 6)
    elif n > 150:
        attempts = min(attempts, 9)
    iters = 230 if n <= 80 else (170 if n <= 180 else (120 if n <= 300 else 85))
    results = []
    for a in range(attempts):
        if time_left() <= 0.34 or time.time() > deadline:
            break
        delta = deltas[a % len(deltas)]
        target = side * (1.0 - delta)
        if target < lower * 1.0005:
            target = lower * 1.0005
        if target >= side * (1.0 - 1e-7):
            target = side * (1.0 - 0.003)
        mode = modes[a % len(modes)]
        start = scale_for_target(base, target, mode, rng)
        if a % 4 == 3:
            start = rotate_layout(start, float(rng.normal(0.0, 0.009)))
            start = scale_for_target(start, target, mode, rng)
        f, s = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=60000)
        if len(f) == 0 and n > 1:
            f, s = np.triu_indices(n, 1)
        out = repair_chain(start, target, n, f, s, rng, iters=iters)
        if out is not None:
            results.append(out[0])
            if n <= 160 and a % 2 == 0 and time_left() > 0.52:
                try:
                    f_cur, s_cur = neighbor_pairs(out[0], radius=OPT_RADIUS + 0.45, max_pairs=50000)
                    if len(f_cur) == 0 and n > 1:
                        f_cur, s_cur = np.triu_indices(n, 1)
                    rel, rel_side, rel_ov = direct_relax(
                        out[0], n, f_cur, s_cur,
                        penalty=170.0 if n <= 120 else 130.0,
                        maxiter=70 if n <= 120 else 55,
                    )
                    if rel_ov <= 1e-7:
                        results.append(rel)
                    else:
                        f_rel, s_rel = neighbor_pairs(rel, radius=OPT_RADIUS + 0.6, max_pairs=50000)
                        if len(f_rel) == 0 and n > 1:
                            f_rel, s_rel = np.triu_indices(n, 1)
                        out_rel = repair_chain(rel, target, n, f_rel, s_rel, rng,
                                               iters=max(70, iters // 2))
                        if out_rel is not None:
                            results.append(out_rel[0])
                except Exception:
                    pass
            cur, cur_side = out[0], float(out[1])
            chain_reps = 4 if n <= 80 else (3 if n <= 140 else (1 if n <= 240 else 0))
            for c in range(chain_reps):
                if time_left() <= 0.38 or time.time() > deadline:
                    break
                t2 = cur_side * (1.0 - 0.006)
                if t2 < lower * 1.0005:
                    t2 = lower * 1.0005
                if t2 >= cur_side - 1e-6:
                    break
                st2 = scale_for_target(cur, t2, modes[(a + c + 1) % len(modes)], rng)
                f2, s2 = neighbor_pairs(st2, radius=OPT_RADIUS + 0.9, max_pairs=50000)
                if len(f2) == 0 and n > 1:
                    f2, s2 = np.triu_indices(n, 1)
                out2 = repair_chain(st2, t2, n, f2, s2, rng,
                                    iters=max(60, iters // 2))
                if out2 is None:
                    break
                cur, cur_side = out2[0], float(out2[1])
                results.append(cur)
        if n <= 200 and a % 2 == 1 and time_left() > 0.48:
            try:
                rel, _ = relax_energy(start, target, n, f, s, maxiter=60)
                f3, s3 = neighbor_pairs(rel, radius=OPT_RADIUS + 0.9, max_pairs=50000)
                if len(f3) == 0 and n > 1:
                    f3, s3 = np.triu_indices(n, 1)
                out3 = repair_chain(rel, target, n, f3, s3, rng,
                                    iters=max(70, iters // 2))
                if out3 is not None:
                    results.append(out3[0])
            except Exception:
                pass
    uniq = []
    for cand in sorted(results, key=layout_side):
        if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
            continue
        sd = layout_side(cand)
        if all(abs(sd - layout_side(u)) > 1e-9 for u in uniq):
            uniq.append(cand)
    return uniq


def contact_cluster_candidates(n, layout, side, rng, deadline, count=10):
    if n <= 1 or side <= 1e-9:
        return []
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    deltas = [0.0025, 0.005, 0.009, 0.014, 0.022, 0.032]
    results = []
    attempts = max(4, int(count) * 2)
    for a in range(attempts):
        if time_left() <= 0.34 or time.time() > deadline:
            break
        start = cluster_perturb(arr, rng, 1.0)
        f, s = neighbor_pairs(start, radius=OPT_RADIUS + 0.6, max_pairs=50000)
        if len(f) == 0 and n > 1:
            f, s = np.triu_indices(n, 1)
        target = float(side) * (1.0 - deltas[a % len(deltas)])
        if target <= 1e-9:
            break
        iters = 150 if n < 300 else 85
        out = repair_chain(start, target, n, f, s, rng, iters=iters)
        if out is not None:
            results.append(out[0])
        if n <= 260 and a % 2 == 0 and time_left() > 0.48:
            rel, _ = relax_energy(start, target, n, f, s, maxiter=60)
            f2, s2 = neighbor_pairs(rel, radius=OPT_RADIUS + 0.6, max_pairs=50000)
            if len(f2) == 0 and n > 1:
                f2, s2 = np.triu_indices(n, 1)
            out = repair_chain(rel, target, n, f2, s2, rng,
                               iters=110 if n < 300 else 65)
            if out is not None:
                results.append(out[0])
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


def pack_energy(arr, side, first, second, penalty=260.0):
    x = arr[:, 0]
    y = arr[:, 1]
    th = arr[:, 2]
    c = np.cos(th)
    s = np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    half = 0.5 * float(side)
    bx = np.maximum(np.abs(x) + h - half, 0.0)
    by = np.maximum(np.abs(y) + h - half, 0.0)
    e = float(np.sum(bx * bx + by * by))
    if len(first):
        sep = _pair_terms(x, y, c, s, first, second)[-1]
        ov = np.maximum(sep, 0.0)
        e += penalty * float(np.sum(ov * ov))
    return e


def propose_pack_move(arr, side, rng, first, second):
    cand = arr.copy()
    n = len(cand)
    if n == 0:
        return cand
    half = 0.5 * float(side)
    m = int(rng.integers(0, 100))

    if m < 28:
        i = int(rng.integers(n))
        cand[i, 0] += rng.normal(0.0, 0.06 * side)
        cand[i, 1] += rng.normal(0.0, 0.06 * side)
        if rng.random() < 0.6:
            cand[i, 2] += rng.normal(0.0, 0.12)
        else:
            cand[i, 2] += rng.choice([-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0])
    elif m < 46 and len(first):
        x = cand[:, 0]
        y = cand[:, 1]
        th = cand[:, 2]
        c = np.cos(th)
        s = np.sin(th)
        sep = _pair_terms(x, y, c, s, first, second)[-1]
        idx = np.where(sep > 1e-6)[0]
        if len(idx):
            kk = min(24, len(idx))
            top = idx[np.argsort(sep[idx])[-kk:]]
            k = int(rng.choice(top))
            i, j = int(first[k]), int(second[k])
            dx = cand[i, 0] - cand[j, 0]
            dy = cand[i, 1] - cand[j, 1]
            amt = 0.5 * float(sep[k]) * rng.uniform(0.5, 1.8)
            if abs(dx) >= abs(dy):
                sg = 1.0 if dx >= 0.0 else -1.0
                cand[i, 0] += sg * amt
                cand[j, 0] -= sg * amt
            else:
                sg = 1.0 if dy >= 0.0 else -1.0
                cand[i, 1] += sg * amt
                cand[j, 1] -= sg * amt
            cand[i, 2] += rng.normal(0.0, 0.03)
            cand[j, 2] += rng.normal(0.0, 0.03)
        else:
            i = int(rng.integers(n))
            cand[i, :2] += rng.normal(0.0, 0.05 * side, 2)
    elif m < 62:
        if rng.random() < 0.5:
            coord = cand[:, 1]
            c0 = float(rng.uniform(np.min(coord), np.max(coord)))
            width = float(rng.uniform(0.2, 1.2))
            mask = np.abs(coord - c0) < width
            if np.any(mask):
                cand[mask, 0] += rng.normal(0.0, 0.07 * side)
                cand[mask, 2] += rng.normal(0.0, 0.02)
        else:
            coord = cand[:, 0]
            c0 = float(rng.uniform(np.min(coord), np.max(coord)))
            width = float(rng.uniform(0.2, 1.2))
            mask = np.abs(coord - c0) < width
            if np.any(mask):
                cand[mask, 1] += rng.normal(0.0, 0.07 * side)
                cand[mask, 2] += rng.normal(0.0, 0.02)
    elif m < 76:
        if rng.random() < 0.25:
            ang = rng.choice([-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0])
            cand[:, 2] += float(ang)
        else:
            i = int(rng.integers(n))
            cand[i, 2] += float(rng.choice(
                [-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0]
            )) + rng.normal(0.0, 0.02)
    elif m < 88:
        f = 1.0 - rng.uniform(0.002, 0.04)
        cand[:, :2] *= f
    elif m < 96:
        if n > 1:
            i, j = rng.choice(n, 2, replace=False)
            cand[[i, j], :2] = cand[[j, i], :2]
            cand[[i, j], 2] = cand[[j, i], 2]
    else:
        i = int(rng.integers(n))
        th = cand[i, 2]
        h = 0.5 * (abs(math.cos(th)) + abs(math.sin(th)))
        lo = -half + h
        hi = half - h
        if lo <= hi:
            cand[i, 0] = rng.uniform(lo, hi)
            cand[i, 1] = rng.uniform(lo, hi)
        cand[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)

    clamp_to_box(cand, side)
    return cand


def anneal_side(n, start, side, rng, deadline, steps=1200):
    if n <= 1:
        return None
    first, second = np.triu_indices(n, 1)
    arr = center_layout(np.asarray(start, dtype=float)).copy()
    clamp_to_box(arr, side)
    e0 = pack_energy(arr, side, first, second)
    best_arr = arr.copy()
    best_e = e0
    temp = max(1e-6, 0.055 * (e0 + 1e-9) / (n + 1.0) + 1e-6)
    cool = (1e-5 / max(temp, 1e-12)) ** (1.0 / max(1, int(steps)))

    for step in range(int(steps)):
        if time_left() <= 0.18 or time.time() > deadline:
            break
        cand = propose_pack_move(arr, side, rng, first, second)
        ec = pack_energy(cand, side, first, second)
        if ec < e0 or rng.random() < math.exp(-max(0.0, ec - e0) / max(temp, 1e-12)):
            arr = cand
            e0 = ec
            if e0 < best_e - 1e-12:
                best_arr = arr.copy()
                best_e = e0
        temp *= cool

        if step % 220 == 0:
            out = pbd_repair(best_arr, side, n, first, second, rng,
                             iters=80 if best_e < 1e-7 else 30)
            if out is not None:
                return out

    out = pbd_repair(best_arr, side, n, first, second, rng, iters=150)
    if out is not None:
        return out
    return None


def sa_global(n, best_layout, best_side, rng, deadline, max_attempts=30):
    cur_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    cur_side = float(best_side)
    pool = [cur_layout.copy()]
    try:
        pool.extend(structured_starts(n, cur_side * 1.02, rng, 6))
    except Exception:
        pass
    for _ in range(3):
        try:
            pool.append(random_start_layout(n, cur_side, rng))
        except Exception:
            pass

    attempts = 0
    shrink_choices = [0.004, 0.008, 0.012, 0.02, 0.03, 0.045, 0.06, 0.08, 0.11]

    while time_left() > 0.45 and time.time() < deadline and attempts < max_attempts:
        attempts += 1
        if attempts % 4 == 0:
            start = cur_layout
        else:
            start = pool[int(rng.integers(len(pool)))]
        delta = float(shrink_choices[int(rng.integers(len(shrink_choices)))])
        if rng.random() < 0.15 and n > 1:
            lb = math.sqrt(n)
            if lb < cur_side:
                delta = max(delta, (cur_side - lb) / cur_side * rng.uniform(0.3, 0.9))
        target = cur_side * (1.0 - delta)
        if target <= 1e-9:
            continue
        steps = int(np.clip(4200.0 - 13.0 * n, 500, 2300))
        out = anneal_side(n, start, target, rng, deadline, steps=steps)
        if out is not None:
            arr = out[0]
            res = certify_candidate(n, arr)
            if res is not None and res[1] < cur_side - 1e-12:
                cur_layout, cur_side = res[0], res[1]
                pool.append(cur_layout.copy())
                try:
                    pool.append(rotate_layout(cur_layout, float(rng.uniform(-0.05, 0.05))))
                except Exception:
                    pass
        if attempts % 5 == 0 and time_left() > 0.5:
            try:
                pool.append(random_start_layout(n, cur_side * 1.01, rng))
            except Exception:
                pass
    return cur_layout, cur_side


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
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


def intensify_local(n, layout, side, rng, deadline):
    if n <= 1:
        return center_layout(np.asarray(layout, dtype=float)), float(side)
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)

    def attempt(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is None:
            return False
        if res[1] >= best_side - 1e-12:
            return False
        best_layout, best_side = res[0], res[1]
        return True

    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    try:
        rot = best_global_rotation(best_layout, coarse=96, fine=30)
        if attempt(rot):
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    except Exception:
        pass

    tries = 0
    delta = 0.003
    fails = 0
    while time.time() < deadline and time_left() > 0.55 and tries < 280:
        tries += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False
        move = int(rng.integers(0, 100))
        try:
            if move < 26:
                cand = pbd_repair(best_layout, target, n, first, second, rng, iters=150)
                if cand is not None:
                    improved = attempt(cand[0])
                elif time_left() > 0.55:
                    soft = pbd_soft(best_layout, target, n, first, second, rng, iters=80)
                    if soft is not None:
                        f2, s2 = neighbor_pairs(soft, radius=OPT_RADIUS, max_pairs=50000)
                        if len(f2) == 0 and n > 1:
                            f2, s2 = np.triu_indices(n, 1)
                        cand = pbd_repair(soft, target, n, f2, s2, rng, iters=110)
                        if cand is not None:
                            improved = attempt(cand[0])
            elif move < 50:
                out, s_val, ov = direct_relax(best_layout, n, first, second, penalty=120.0, maxiter=105)
                if ov <= 1e-8:
                    improved = attempt(out)
                    if not improved and s_val < best_side - 1e-9 and time_left() > 0.9:
                        cand = pbd_repair(out, min(s_val, target), n, first, second, rng, iters=115)
                        if cand is not None:
                            improved = attempt(cand[0])
            elif move < 72:
                sigma = 0.003 + 0.012 / math.sqrt(n + 1.0)
                start = perturb_layout(
                    best_layout, rng,
                    sigma * (1.0 + rng.random()),
                    0.02 + 0.05 * rng.random(),
                    rotate_prob=0.04,
                )
                rel, _ = relax_energy(start, target, n, first, second, maxiter=105)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=125)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 87:
                rel, _ = relax_energy(best_layout, target, n, first, second, maxiter=115)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=125)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 91:
                cand = vacancy_reinsert(best_layout, target, n, rng, iters=115)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 95:
                cand = cluster_move(best_layout, target, n, rng, iters=130)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 98:
                params = hinge_move_params(best_layout, rng)
                if params is not None:
                    idx, pivot, ang = params
                    start = hinge_rotate_layout(best_layout, idx, pivot, ang)
                    f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.7, max_pairs=50000)
                    if len(f2) == 0 and n > 1:
                        f2, s2 = np.triu_indices(n, 1)
                    cand = repair_chain(start, target, n, f2, s2, rng, iters=135)
                    if cand is not None:
                        improved = attempt(cand[0])
            else:
                start = rotate_layout(best_layout, float(rng.normal(0.0, 0.03)))
                rel, _ = relax_energy(start, target, n, first, second, maxiter=95)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=115)
                if cand is not None:
                    improved = attempt(cand[0])
        except Exception:
            improved = False
        if improved:
            fails = 0
            delta = min(0.05, delta * 1.55)
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.003
            if fails > 48:
                break
    return best_layout, best_side


def large_n_polish(n, layout, side, rng, deadline):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)

    def attempt(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is None:
            return False
        if res[1] >= best_side - 1e-12:
            return False
        best_layout, best_side = res[0], res[1]
        return True

    if n <= 1000 and time_left() > 1.55:
        try:
            cand = vacancy_reinsert(best_layout, best_side * 0.997, n, rng,
                                    iters=45, max_candidates=48)
            if cand is not None:
                attempt(cand[0])
        except Exception:
            pass

    try:
        f, s2 = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
        for _ in range(5):
            if time_left() < 1.1 or time.time() > deadline:
                break
            target = best_side * 0.997
            cand = repair_chain(best_layout, target, n, f, s2, rng, iters=58)
            if cand is None:
                break
            if not attempt(cand[0]):
                break
            f, s2 = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
    except Exception:
        pass
    return best_layout, best_side


def iterative_shrink_search(n, best_layout, best_side, seeds, rng, deadline):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)

    for idx, seed in enumerate(seeds[:34]):
        if time_left() < 0.9 or time.time() > deadline:
            break
        try:
            cand = center_layout(np.asarray(seed, dtype=float))
        except Exception:
            continue
        if idx < 4 and n < 360:
            try:
                rot = best_global_rotation(cand, coarse=48, fine=14)
                if layout_side(rot) < layout_side(cand):
                    cand = rot
            except Exception:
                pass
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]

    heavy = n <= 260
    current_layout = best_layout.copy()
    current_side = best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
    delta = 0.004
    fails = 0
    it = 0

    def pairs_for(arr):
        if n <= 24:
            return np.triu_indices(n, 1)
        return neighbor_pairs(arr, radius=OPT_RADIUS + 0.6, max_pairs=40000)

    while time_left() > 0.55 and time.time() < deadline:
        it += 1
        if best_side < current_side - 1e-9 or fails > 12:
            current_layout = best_layout.copy()
            current_side = best_side
        target = current_side * (1.0 - delta)
        if target < 1e-9:
            break
        move = int(rng.integers(0, 100))
        cand_arr = None
        try:
            if move < 14:
                if rng.random() < 0.72:
                    start = scale_for_target(
                        current_layout, target, int(rng.integers(0, 3)), rng
                    )
                    f2, s2 = pairs_for(start)
                    out = repair_chain(start, target, n, f2, s2, rng,
                                       iters=170 if n < 400 else 85)
                else:
                    out = repair_chain(current_layout, target, n, first, second, rng,
                                       iters=140 if n < 400 else 80)
                if out is not None:
                    cand_arr = out[0]
            elif move < 28:
                if heavy:
                    pen = 180.0 if n <= 140 else 130.0
                    mi = 120 if n <= 140 else 90
                    out, s, ov = direct_relax(current_layout, n, first, second,
                                              penalty=pen, maxiter=mi)
                    if ov <= 1e-8:
                        cand_arr = out
                    else:
                        f2, s2 = pairs_for(out)
                        out2 = repair_chain(out, target, n, f2, s2, rng,
                                            iters=150 if n < 400 else 85)
                        if out2 is not None:
                            cand_arr = out2[0]
                else:
                    start = cluster_perturb(current_layout, rng, 1.0)
                    f2, s2 = pairs_for(start)
                    out = repair_chain(start, target, n, f2, s2, rng, iters=85)
                    if out is not None:
                        cand_arr = out[0]
            elif move < 42:
                start = cluster_perturb(current_layout, rng, 1.0)
                if heavy:
                    f0, s0 = pairs_for(start)
                    rel, _ = relax_energy(start, target, n, f0, s0, maxiter=55)
                    start = rel
                f2, s2 = pairs_for(start)
                out = repair_chain(start, target, n, f2, s2, rng,
                                   iters=140 if n < 400 else 80)
                if out is not None:
                    cand_arr = out[0]
            elif move < 54:
                sigma = 0.003 + 0.012 / math.sqrt(n + 1.0)
                start = perturb_layout(current_layout, rng, sigma * (1.0 + rng.random()),
                                       0.02 + 0.05 * rng.random(), rotate_prob=0.04)
                if heavy:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=80)
                    start = rel
                f2, s2 = (first, second) if not heavy else pairs_for(start)
                out = repair_chain(start, target, n, f2, s2, rng,
                                   iters=120 if n < 400 else 70)
                if out is not None:
                    cand_arr = out[0]
            elif move < 66:
                if n <= 200 and rng.random() < 0.62:
                    out = vacancy_reinsert(current_layout, target, n, rng,
                                           iters=100, max_candidates=96)
                    if out is not None:
                        cand_arr = out[0]
                else:
                    if seeds and rng.random() < 0.55:
                        start = center_layout(np.asarray(
                            seeds[int(rng.integers(0, len(seeds)))], dtype=float
                        )).copy()
                    else:
                        start = random_start_layout(
                            n, min(current_side * 1.02, target * 1.05), rng
                        )
                    if heavy:
                        rel, _ = relax_energy(start, target, n, first, second, maxiter=70)
                        start = rel
                    f2, s2 = pairs_for(start)
                    out = repair_chain(start, target, n, f2, s2, rng,
                                       iters=110 if n < 400 else 65)
                    if out is not None:
                        cand_arr = out[0]
            elif move < 78:
                start = random_start_layout(n, target * 1.05, rng)
                f2, s2 = pairs_for(start)
                out = repair_chain(start, target, n, f2, s2, rng,
                                   iters=130 if n < 400 else 70)
                if out is not None:
                    cand_arr = out[0]
            elif move < 89 and heavy:
                rel, _ = relax_energy(current_layout, target, n, first, second, maxiter=90)
                out = repair_chain(rel, target, n, first, second, rng, iters=110)
                if out is not None:
                    cand_arr = out[0]
            elif move < 92:
                out = cluster_move(current_layout, target, n, rng,
                                   iters=135 if n < 400 else 80)
                if out is not None:
                    cand_arr = out[0]
            elif move < 97:
                params = hinge_move_params(current_layout, rng)
                if params is not None:
                    idx, pivot, ang = params
                    start = hinge_rotate_layout(current_layout, idx, pivot, ang)
                    if heavy:
                        rel, _ = relax_energy(start, target, n, first, second, maxiter=55)
                        start = rel
                    f2, s2 = pairs_for(start)
                    out = repair_chain(start, target, n, f2, s2, rng,
                                       iters=110 if n < 400 else 65)
                    if out is not None:
                        cand_arr = out[0]
            else:
                ang = float(rng.normal(0.0, 0.025))
                start = rotate_layout(current_layout, ang)
                if heavy:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=70)
                    start = rel
                f2, s2 = (first, second) if not heavy else pairs_for(start)
                out = repair_chain(start, target, n, f2, s2, rng,
                                   iters=90 if n < 400 else 55)
                if out is not None:
                    cand_arr = out[0]

            if cand_arr is not None:
                res = certify_candidate(n, cand_arr)
                if res is not None:
                    s = res[1]
                    improved = False
                    if s < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                        first, second = neighbor_pairs(
                            best_layout, radius=OPT_RADIUS, max_pairs=40000
                        )
                        current_layout, current_side = best_layout.copy(), best_side
                        fails = 0
                        delta = min(0.06, delta * 1.6)
                        improved = True
                    if not improved:
                        if s <= current_side * (1.0 + 0.003) and s < best_side * 1.04:
                            current_layout, current_side = res[0], s
                        fails += 1
                        delta *= 0.82
                        if delta < 2e-6:
                            delta = 0.004
                else:
                    fails += 1
                    delta *= 0.8
            else:
                fails += 1
                delta *= 0.8
        except Exception:
            fails += 1
            delta *= 0.8
        if fails > 55:
            if seeds and rng.random() < 0.6:
                current_layout = center_layout(np.asarray(
                    seeds[int(rng.integers(0, len(seeds)))], dtype=float
                )).copy()
                current_side = layout_side(current_layout)
            else:
                current_layout = best_layout.copy()
                current_side = best_side
            delta = 0.003 + 0.012 * rng.random()
            fails = 0
            if time_left() < 0.9:
                break
        if it > 540 and time_left() < 1.0:
            break

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(best_layout, coarse=120, fine=40)
            res = certify_candidate(n, rot)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
    except Exception:
        pass
    return best_layout, best_side


def main():
    puzzles = []
    try:
        loaded_puzzles = json.loads((ROOT / "puzzles.json").read_text())
        if isinstance(loaded_puzzles, dict):
            puzzles = list(loaded_puzzles.keys())
        elif isinstance(loaded_puzzles, list):
            puzzles = loaded_puzzles
    except Exception:
        puzzles = []

    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None

    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}
    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                for kk, val in extra.items():
                    if isinstance(val, list):
                        EXTRA_BLOCKS[kk] = val
        except Exception:
            pass

    layouts = {kk: val for kk, val in cached.items() if isinstance(val, list)}
    rng = np.random.default_rng()

    def write_output(kk, layout):
        key_str = str(kk)
        n_val = int(key_str)
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        valid_new = False
        new_side = layout_side(arr)
        try:
            er = evaluate_layout(n_val, arr.tolist())
            valid_new = bool(getattr(er, "valid", False))
            if valid_new:
                new_side = float(er.side_length)
        except Exception:
            valid_new = False

        merged = dict(cached)
        if valid_new:
            old = merged.get(key_str)
            do_update = old is None
            if old is not None:
                try:
                    old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                    old_side = layout_side(old_arr)
                    do_update = (
                        new_side < old_side - 1e-12
                        or not is_overlap_free(old_arr)
                    )
                except Exception:
                    do_update = True
            if do_update:
                merged[key_str] = arr.tolist()
        else:
            if key_str not in merged:
                fb = center_layout(grid_layout(n_val))
                merged[key_str] = fb.tolist()

        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass

        selected = merged.get(key_str, arr.tolist())
        try:
            sel_res = certify_candidate(n_val, selected)
            if sel_res is None:
                selected = center_layout(grid_layout(n_val)).tolist()
            else:
                selected = center_layout(wrap_angles(sel_res[0])).tolist()
        except Exception:
            selected = center_layout(grid_layout(n_val)).tolist()

        out = {}
        try:
            if RESULT.exists():
                prev = json.loads(RESULT.read_text())
                if isinstance(prev, dict):
                    out = prev
        except Exception:
            out = {}
        out[key_str] = selected
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if requested is None:
        out = {}
        merged = dict(cached)
        keys = puzzles if puzzles else sorted(
            layouts.keys(),
            key=lambda x: int(x) if str(x).isdigit() else 0,
        )
        for nn in keys:
            key_str = str(nn)
            arr = None
            if key_str in layouts:
                res = certify_candidate(int(nn), layouts[key_str])
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(int(nn)))
            out[key_str] = arr.tolist()
            if key_str not in merged:
                merged[key_str] = out[key_str]
        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass
        return

    n = requested
    key = str(n)

    best_layout = None
    best_side = float("inf")
    best_result = None
    if key in layouts:
        res = certify_candidate(n, layouts[key])
        if res is not None:
            best_layout, best_side, best_result = res

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side, best_result = res
        else:
            best_layout, best_side = g, layout_side(g)

    if n <= 1:
        write_output(key, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.66

    def accept(cand):
        nonlocal best_layout, best_side, best_result
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res[0], res[1], res[2]
            return True
        return False

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    try:
        if time_left() > 1.0:
            l1 = best_l1_rotation(best_layout, coarse=48, fine=20)
            if layout_side(l1) < best_side - 1e-12:
                accept(l1)
    except Exception:
        pass

    if n > 700:
        try:
            sl, ss = large_n_polish(
                n, best_layout, best_side, rng,
                min(deadline, time.time() + max(0.8, min(2.5, time_left() - 1.2))),
            )
            if ss < best_side - 1e-12:
                accept(sl)
        except Exception:
            pass
        try:
            if time_left() > 0.8:
                sc = scaled_shrink_candidates(
                    n, best_layout, best_side, rng,
                    min(deadline, time.time() + max(0.35, min(1.35, time_left() - 0.55))),
                    count=6,
                )
                for cand in sc:
                    accept(cand)
        except Exception:
            pass
    else:
        preliminary = []
        if time_left() > 1.05:
            try:
                sc_budget = min(0.85, max(0.28, time_left() * 0.11))
                sc_deadline = min(deadline, time.time() + sc_budget)
                sc = scaled_shrink_candidates(
                    n, best_layout, best_side, rng, sc_deadline,
                    count=14 if n <= 90 else (11 if n <= 300 else 8),
                )
                for cand in sc:
                    accept(cand)
                preliminary = sc
            except Exception:
                preliminary = []

        seeds = list(preliminary)

        if n >= 5 and time_left() > 1.5:
            try:
                comp_budget = min(0.86, max(0.28, time_left() * 0.11))
                comp_deadline = min(deadline, time.time() + comp_budget)
                comp_seeds = []
                try:
                    comp_seeds.extend(build_central_seeds(n, layouts, rng, comp_deadline))
                except Exception:
                    pass
                try:
                    comp_seeds.extend(build_composition_seeds(n, layouts, rng, comp_deadline))
                except Exception:
                    pass
                clean = []
                for s in comp_seeds:
                    try:
                        arr = np.asarray(s, dtype=float)
                    except Exception:
                        continue
                    if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
                        clean.append(center_layout(arr))
                clean.sort(key=layout_side)
                for cand in clean[:18]:
                    accept(cand)
                if clean:
                    seeds = clean[:14] + seeds
            except Exception:
                pass

        if n >= 6 and n <= 700 and time_left() > 1.45:
            try:
                mosaic_deadline = min(deadline, time.time() + min(1.0, max(0.3, time_left() - 1.25)))
                mos = mosaic_candidates(
                    n, layouts, rng, mosaic_deadline,
                    max_candidates=18, beam=6,
                )
                for cand in mos:
                    accept(cand)
                seeds.extend(mos)
            except Exception:
                pass

        if n <= 140 and time_left() > 2.15:
            try:
                sa_budget = min(2.45, max(0.65, time_left() - 2.35))
                sa_deadline = min(deadline, time.time() + sa_budget)
                sl, ss = sa_global(n, best_layout, best_side, rng, sa_deadline,
                                   max_attempts=26 if n <= 100 else 20)
                if ss < best_side - 1e-12:
                    accept(sl)
                try:
                    seeds.extend(structured_starts(
                        n,
                        min(best_side * 1.01, layout_side(best_layout) * 1.02),
                        rng, 6,
                    ))
                except Exception:
                    pass
            except Exception:
                pass

        if time_left() > 0.95:
            try:
                cb = min(0.95, max(0.25, time_left() - 0.95))
                cluster_deadline = min(deadline, time.time() + cb)
                cluster_seeds = contact_cluster_candidates(
                    n, best_layout, best_side, rng, cluster_deadline,
                    count=10 if n <= 300 else 12,
                )
                for cand in cluster_seeds:
                    accept(cand)
                if cluster_seeds:
                    seeds = cluster_seeds + list(seeds)
            except Exception:
                pass

        if n >= 3 and n <= 430 and time_left() > 1.05:
            try:
                hb = min(0.95, max(0.30, time_left() - 1.00))
                hinge_deadline = min(deadline, time.time() + hb)
                hinge_seeds = hinge_contact_candidates(
                    n, best_layout, best_side, rng, hinge_deadline,
                    count=8 if n <= 220 else 6,
                )
                for cand in hinge_seeds:
                    accept(cand)
                if hinge_seeds:
                    seeds = hinge_seeds + list(seeds)
            except Exception:
                pass

        if n >= 3 and n <= 620 and time_left() > 0.85:
            for frac in (0.004, 0.012):
                if time_left() < 0.72 or time.time() > deadline:
                    break
                try:
                    cand = cluster_move(
                        best_layout, best_side * (1.0 - frac),
                        n, rng, iters=135 if n <= 300 else 85,
                    )
                    if cand is not None:
                        accept(cand[0])
                except Exception:
                    pass

        if n <= LOCAL_N_MAX and time_left() > 1.0:
            try:
                local_deadline = min(deadline, time.time() + max(0.45, min(1.75, time_left() - 1.0)))
                sl, ss = intensify_local(n, best_layout, best_side, rng, local_deadline)
                if ss < best_side - 1e-12:
                    accept(sl)
            except Exception:
                pass

        if time_left() > 0.92 and n <= 430:
            try:
                sl, ss = iterative_shrink_search(
                    n, best_layout, best_side, seeds, rng,
                    min(deadline, time.time() + max(0.4, time_left() - 0.68)),
                )
                if ss < best_side - 1e-12:
                    accept(sl)
            except Exception:
                pass
        elif n > LOCAL_N_MAX:
            try:
                sl, ss = large_n_polish(
                    n, best_layout, best_side, rng,
                    min(deadline, time.time() + max(0.35, min(1.7, time_left() - 0.92))),
                )
                if ss < best_side - 1e-12:
                    accept(sl)
            except Exception:
                pass

        if time_left() > 0.55:
            try:
                fin_budget = min(0.45, max(0.16, time_left() - 0.42))
                fin_deadline = min(deadline, time.time() + fin_budget)
                sc_final = scaled_shrink_candidates(
                    n, best_layout, best_side, rng, fin_deadline,
                    count=9 if n <= 140 else 6,
                )
                for cand in sc_final:
                    accept(cand)
            except Exception:
                pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.32:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
                    best_result = res[2]
    except Exception:
        pass

    try:
        if time_left() > 0.20:
            l1 = best_l1_rotation(final, coarse=48, fine=20)
            if layout_side(l1) < best_side - 1e-12:
                res = certify_candidate(n, l1)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
                    best_result = res[2]
    except Exception:
        pass

    ok = False
    try:
        er = evaluate_layout(n, final.tolist())
        ok = bool(getattr(er, "valid", False))
    except Exception:
        ok = False
    if not ok:
        if best_result is not None and getattr(best_result, "valid", False):
            final = center_layout(np.asarray(best_layout, dtype=float))
        else:
            final = center_layout(grid_layout(n))
    write_output(key, final)


if __name__ == "__main__":
    main()
