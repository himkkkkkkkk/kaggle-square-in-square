import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

try:
    from evaluator import evaluate_layout
except Exception:
    evaluate_layout = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INCUMBENTS = HERE / "incumbents.json"
RESULT = HERE / "result.json"
BLOCKS_FILE = HERE / "blocks.json"

TIME_LIMIT = 8.2
START_TIME = time.time()
EXTRA_BLOCKS = {}

CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8
LOCAL_N_MAX = 420


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------
def bounds(arr):
    xy = arr[:, :2]
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)),
    )


def layout_side(layout):
    arr = np.asarray(layout, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
        return 0.0
    a, b, c, d = bounds(arr)
    return float(max(b - a, d - c))


def center_layout(layout):
    arr = np.asarray(layout, dtype=float).copy()
    if arr.ndim != 2 or len(arr) == 0:
        return arr
    a, b, c, d = bounds(arr)
    arr[:, 0] -= 0.5 * (a + b)
    arr[:, 1] -= 0.5 * (c + d)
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
    n = len(arr)
    if n <= 1:
        return True
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(arr, f, s) <= tol)


# ---------------------------------------------------------------------------
# Physical repair
# ---------------------------------------------------------------------------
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


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003):
    if n <= 1 or target_side <= 1e-9:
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
    for _ in range(iters):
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
            arr[:, 0], arr[:, 1], c, s, first, second)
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
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target_side)
    if half <= 0.0:
        return None
    tol = 1e-9
    prev_max = float("inf")
    stuck = 0
    for _ in range(int(iters)):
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
            arr[:, 0], arr[:, 1], c, s, first, second)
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


# ---------------------------------------------------------------------------
# Scaled continuation, anisotropic and cluster perturbations
# ---------------------------------------------------------------------------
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


def anisotropic(layout, rng, strength=1.0):
    out = np.asarray(layout, dtype=float).copy()
    n = len(out)
    if n == 0:
        return out
    if rng.random() < 0.55:
        psi = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
        psi += float(rng.normal(0.0, 0.06))
    else:
        psi = float(rng.uniform(0.0, math.pi))
    a = np.array([math.cos(psi), math.sin(psi)])
    f = 1.0 - float(rng.uniform(0.02, 0.18)) * float(strength)
    proj = out[:, :2] @ a
    out[:, :2] -= np.outer(proj * (1.0 - f), a)
    if rng.random() < 0.4:
        b = np.array([-a[1], a[0]])
        shear = float(rng.normal(0.0, 0.07))
        out[:, :2] += np.outer(out[:, :2] @ a, b) * shear
    return wrap_angles(center_layout(out))


def cluster_perturb(layout, rng, strength=1.0):
    out = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(out)
    if n <= 1:
        return out
    k = int(rng.integers(max(1, n // 6), max(2, n // 2) + 1))
    k = min(n, k)
    idx = rng.choice(n, size=k, replace=False)
    cx = float(np.mean(out[idx, 0]))
    cy = float(np.mean(out[idx, 1]))
    op = rng.random()
    if op < 0.5:
        ang = float(rng.choice([-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0]))
        ang += float(rng.normal(0.0, 0.05))
        c = math.cos(ang)
        s = math.sin(ang)
        dx = out[idx, 0] - cx
        dy = out[idx, 1] - cy
        out[idx, 0] = cx + c * dx - s * dy
        out[idx, 1] = cy + s * dx + c * dy
        out[idx, 2] += ang
    else:
        out[idx, :2] += rng.normal(0.0, 0.12 * strength, (k, 2))
        out[idx, 2] += rng.normal(0.0, 0.08, k)
    return wrap_angles(center_layout(out))


def random_start_layout(n, target, rng):
    if n <= 1:
        return grid_layout(n)
    if rng.random() < 0.6:
        arr = grid_layout(n).copy()
        w = math.isqrt(n - 1) + 1
        scale = max(1e-6, float(target) / float(w))
        arr[:, :2] *= scale
        arr[:, :2] += rng.normal(0.0, 0.02 * target / math.sqrt(n + 1.0), (n, 2))
    else:
        arr = np.zeros((n, 3), dtype=float)
        rad = max(0.5, 0.46 * target)
        arr[:, 0] = rng.uniform(-rad, rad, n)
        arr[:, 1] = rng.uniform(-rad, rad, n)
    u = rng.random(n)
    arr[:, 2] = np.where(u < 0.5, 0.0, np.where(u < 0.8, math.pi / 4.0, -math.pi / 4.0))
    arr[:, 2] += rng.normal(0.0, 0.05, n)
    return wrap_angles(center_layout(arr))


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
    if n > 300:
        attempts = min(attempts, 6)
    elif n > 150:
        attempts = min(attempts, 9)
    iters = 230 if n <= 80 else (170 if n <= 180 else (120 if n <= 300 else 85))
    results = []
    for a in range(attempts):
        if time_left() <= 0.30 or time.time() > deadline:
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
        if len(f) == 0 and n > 1 and n <= 120:
            f, s = np.triu_indices(n, 1)
        out = pbd_repair(start, target, n, f, s, rng, iters=iters, damp=0.74, shake=0.004)
        if out is not None:
            results.append(out[0])
    uniq = []
    for cand in sorted(results, key=layout_side):
        if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
            continue
        sd = layout_side(cand)
        if all(abs(sd - layout_side(u)) > 1e-9 for u in uniq):
            uniq.append(cand)
    return uniq


# ---------------------------------------------------------------------------
# Structured move helpers
# ---------------------------------------------------------------------------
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
        idx = np.where(((arr[:, 0] >= cx) == sx) & ((arr[:, 1] >= cy) == sy))[0]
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
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    idx = np.asarray(idx, dtype=int)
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


def cluster_move(layout, target_side, n, rng, iters=140):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or n < 3 or target_side <= 1e-9:
        return None
    idx = pick_cluster(arr, rng)
    tries = 0
    while (len(idx) < 2 or len(idx) > n - 1) and tries < 3:
        idx = pick_cluster(arr, rng, mode=int(rng.integers(0, 5)))
        tries += 1
    if len(idx) < 2 or len(idx) > n - 1:
        return None
    pool = [
        -math.pi / 4.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 2.0,
        -math.pi / 2.0, math.pi / 2.0, 0.0, 0.0,
    ]
    ang = float(rng.choice(pool))
    if abs(ang) < 1e-12:
        ang = float(rng.normal(0.0, 0.06))
    moved = rigid_transform(
        arr, idx, ang,
        (float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.03))),
    )
    f, s = neighbor_pairs(moved, radius=OPT_RADIUS)
    if len(f) == 0:
        return None
    cand = pbd_repair(moved, target_side, n, f, s, rng, iters=iters)
    if cand is not None:
        return cand
    if time_left() < 1.2:
        return None
    soft = pbd_soft(moved, target_side, n, f, s, rng, iters=max(40, iters // 2))
    if soft is None:
        return None
    rel, _ = relax_energy(soft, target_side, n, f, s, maxiter=90)
    return pbd_repair(rel, target_side, n, f, s, rng, iters=iters)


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
        xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, g), np.linspace(lo_y, hi_y, g))
        parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, a)]))
    rcount = max(20, int(count) // 2)
    a_rand = rng.normal(theta0, 0.18, rcount)
    mix = max(4, rcount // 3)
    a_rand[:mix] = rng.choice(angles, size=mix)
    parts.append(np.column_stack([
        rng.uniform(-half, half, rcount),
        rng.uniform(-half, half, rcount),
        a_rand,
    ]))
    cand = np.vstack(parts)
    th = cand[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    ok = (
        (np.abs(cand[:, 0]) + h <= half + 1e-9)
        & (np.abs(cand[:, 1]) + h <= half + 1e-9)
        & np.all(np.isfinite(cand), axis=1)
    )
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
    sep = _pair_terms(allsq[:, 0], allsq[:, 1], np.cos(th), np.sin(th), first, second)[-1]
    return np.max(np.min(sep, axis=1).reshape(C, M), axis=1)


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
    k = n if max_k < 2 else int(rng.integers(2, max_k + 1))
    minx, maxx, miny, maxy = bounds(arr)
    edge = np.minimum.reduce([
        arr[:, 0] - minx, maxx - arr[:, 0],
        arr[:, 1] - miny, maxy - arr[:, 1],
    ])
    if rng.random() < 0.70:
        pool = np.where(edge <= np.percentile(edge, 45.0))[0]
        seed = int(rng.choice(pool)) if len(pool) else int(rng.integers(n))
    else:
        seed = int(rng.integers(n))
    d = (arr[:, 0] - arr[seed, 0]) ** 2 + (arr[:, 1] - arr[seed, 1]) ** 2
    d[seed] = -1.0
    removed = [seed] + [int(i) for i in np.argsort(d)[:max(0, k - 1)]]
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
        out[idx] = cands[int(np.argmin(_candidate_overlap(cands, existing, out)))]
        existing.append(int(idx))
    out = center_layout(wrap_angles(out))
    f, s = neighbor_pairs(out, radius=OPT_RADIUS)
    if len(f) == 0 or max_overlap(out, f, s) <= 1e-7:
        side = layout_side(out)
        if side <= target_side + 1e-6:
            return out, side
    cand = pbd_repair(out, target_side, n, f, s, rng, iters=iters)
    return cand if cand is not None else None


# ---------------------------------------------------------------------------
# Energy polishing
# ---------------------------------------------------------------------------
def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(
        x, y, cos, sin, first, second)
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
        h_a = 0.5 * (
            np.sign(duj_i) * (apx * c_j + apy * s_j)
            + np.sign(dvj_i) * (apx * (-s_j) + apy * c_j)
        )
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, first[ii], cf * (h_a - ss * ap_d))
        np.add.at(gth, second[ii], cf * 0.5 * (
            np.sign(duj_i) * dvj_i - np.sign(dvj_i) * duj_i))
    owner_j = ~owner_i
    if np.any(owner_j):
        jj, kk, cf = idx[owner_j], k[owner_j], coeff[owner_j]
        ss, dd = sg[owner_j], d[owner_j]
        du_i, dv_i = du[owner_j], dv[owner_j]
        c_j, s_j = cos[second[jj]], sin[second[jj]]
        c_i, s_i = cos[first[jj]], sin[first[jj]]
        apx = np.where(kk == 2, -s_j, -c_j)
        apy = np.where(kk == 2, c_j, -s_j)
        h_i = 0.5 * (
            np.sign(du_i) * (apx * c_i + apy * s_i)
            + np.sign(dv_i) * (apx * (-s_i) + apy * c_i)
        )
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(gth, first[jj], cf * 0.5 * (
            np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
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
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            energy_grad, x0, args=(n, first, second, half), method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={
                "maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10,
                "maxls": 35, "maxcor": 20,
            },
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
    limit = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={
                "maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                "maxls": 40, "maxcor": 20,
            },
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def compression_move(layout, target_side, n, rng, iters=130):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) != n or n < 2 or target_side <= 1e-9:
        return None
    cur = layout_side(arr)
    if cur <= 1e-9:
        return None
    base = max(0.88, min(0.998, float(target_side) / cur))
    scales = (base, max(0.86, base - 0.015), min(0.999, base + 0.008))
    for si, scale in enumerate(scales):
        if time_left() < 0.75:
            break
        try:
            b = arr.copy()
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
            c2 = pbd_repair(out, target_side, n, f, s, rng, iters=max(60, iters // 2))
            if c2 is not None and layout_side(c2[0]) < cur - 1e-12:
                return c2[0]
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Block composition
# ---------------------------------------------------------------------------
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
    arr[:, 0] -= 0.5 * (uc + vc)
    arr[:, 1] -= 0.5 * (uc - vc)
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
            parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]))
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_central_seeds(n, layouts, rng, deadline):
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
    blk[:, 0] += (b - maxx) if x0 == 0 else ((k - b) - minx)
    blk[:, 1] += (b - maxy) if y0 == 0 else ((k - b) - miny)
    rest = []
    for row in range(k):
        for col in range(k):
            if x0 <= col < x0 + b and y0 <= row < y0 + b:
                continue
            rest.append([col + 0.5, row + 0.5, 0.0])
    arr = np.vstack([blk, np.asarray(rest, dtype=float)]) if rest else blk
    return wrap_angles(center_layout(arr))


def build_composition_seeds(n, layouts, rng, deadline, budget=56):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = list(range(k - 1, max(1, k - 7), -1))
    b_candidates += [b for b in (2, 3, 4, 5, 6, 7, 8) if b < k]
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
                    if time_left() < 1.2 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner,
                                          mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(cand)
                        budget -= 1
    base = get_cached(n - 1, layouts) if n > 1 else None
    if base is not None and len(base) == n - 1 and budget > 0:
        arr = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr)
        for kk in range(6):
            if time_left() < 1.2:
                break
            if kk < 3:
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
            seeds.append(wrap_angles(center_layout(np.vstack([arr, [x, y, theta]]))))
    return seeds


def build_block_seeds(n, layouts, rng, deadline, budget=3):
    seeds = []
    if n < 6:
        return seeds
    base = get_cached(n, layouts)
    if base is None:
        base = center_layout(grid_layout(n))
    bside = layout_side(base)
    if bside <= 1e-9:
        return seeds
    for _ in range(int(budget)):
        if time_left() < 1.8 or time.time() > deadline:
            break
        try:
            idx = pick_cluster(base, rng)
            if len(idx) < 2 or len(idx) >= n:
                continue
            ang = float(rng.choice([
                -math.pi / 4.0, math.pi / 4.0,
                -math.pi / 2.0, math.pi / 2.0, 0.0,
            ]))
            if abs(ang) < 1e-12:
                ang = float(rng.normal(0.0, 0.05))
            moved = rigid_transform(base, idx, ang, (0.0, 0.0))
            f, s = neighbor_pairs(moved, radius=OPT_RADIUS)
            if len(f) == 0:
                continue
            goal = bside * 0.9995
            got = pbd_repair(moved, goal, n, f, s, rng, iters=130)
            if got is None:
                soft = pbd_soft(moved, goal, n, f, s, rng, iters=60)
                if soft is None:
                    continue
                rel, _ = relax_energy(soft, goal, n, f, s, maxiter=80)
                got = pbd_repair(rel, goal, n, f, s, rng, iters=110)
            if got is not None and len(got[0]) == n and np.all(np.isfinite(got[0])):
                seeds.append(np.asarray(got[0], dtype=float))
        except Exception:
            continue
    return seeds


def build_center_block_seeds(n, layouts, rng, deadline, target_side, budget=6):
    seeds = []
    if n < 10 or target_side <= 1e-9:
        return seeds
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or r > 9 or k < 3:
        return seeds
    opts = []
    seen_m = set()
    max_b = min(8, k - 1)
    for b in range(2, max_b + 1):
        m = b * b + r
        if m <= 0 or m >= n or m in seen_m:
            continue
        blk = get_cached(m, layouts)
        if blk is None or len(blk) != m:
            continue
        seen_m.add(m)
        try:
            blk = best_global_rotation(center_layout(wrap_angles(blk)), coarse=36, fine=10)
        except Exception:
            blk = center_layout(wrap_angles(blk))
        side_b = layout_side(blk)
        opts.append((side_b - b, b, m, blk))
    opts.sort(key=lambda z: z[0])
    if not opts:
        return seeds
    for _, b, m, blk in opts[:4]:
        if budget <= 0 or time_left() < 1.8 or time.time() > deadline:
            break
        minx, maxx, miny, maxy = bounds(blk)
        cx0, cy0 = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        xs = sorted(set([(k - b) // 2, (k - b + 1) // 2]))
        ys = sorted(set([(k - b) // 2, (k - b + 1) // 2]))
        for x0 in xs:
            if x0 < 0 or x0 > k - b:
                continue
            for y0 in ys:
                if budget <= 0 or time_left() < 1.6 or time.time() > deadline:
                    return seeds
                rest = []
                for row in range(k):
                    if y0 <= row < y0 + b:
                        for col in range(x0):
                            rest.append([col + 0.5, row + 0.5, 0.0])
                        for col in range(x0 + b, k):
                            rest.append([col + 0.5, row + 0.5, 0.0])
                    else:
                        for col in range(k):
                            rest.append([col + 0.5, row + 0.5, 0.0])
                if not rest:
                    continue
                blk2 = blk.copy()
                tx = x0 + 0.5 * b
                ty = y0 + 0.5 * b
                blk2[:, 0] += tx - cx0
                blk2[:, 1] += ty - cy0
                arr = center_layout(wrap_angles(np.vstack(
                    [np.asarray(rest, dtype=float), blk2])))
                if len(arr) != n or not np.all(np.isfinite(arr)):
                    continue
                got = None
                try:
                    f, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=60000)
                    if len(f):
                        out, sd, ov = direct_relax(arr, n, f, s2, penalty=170.0, maxiter=150)
                        if ov <= 1e-8:
                            got = out
                        else:
                            rel, _ = relax_energy(out, target_side, n, f, s2, maxiter=110)
                            cand = pbd_repair(rel, target_side, n, f, s2, rng, iters=140)
                            if cand is not None:
                                got = cand[0]
                            else:
                                cand = pbd_repair(arr, target_side, n, f, s2, rng, iters=140)
                                if cand is not None:
                                    got = cand[0]
                    else:
                        got = arr
                except Exception:
                    got = None
                if got is not None and len(got) == n and np.all(np.isfinite(got)):
                    seeds.append(center_layout(wrap_angles(got)))
                budget -= 1
    return seeds


# ---------------------------------------------------------------------------
# Certification
# ---------------------------------------------------------------------------
def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr):
        return None
    side = layout_side(arr)
    if evaluate_layout is not None:
        try:
            er = evaluate_layout(n, arr.tolist())
        except Exception:
            return None
        if not getattr(er, "valid", False):
            return None
        try:
            side = float(er.side_length)
        except Exception:
            side = layout_side(arr)
    return arr, side


# ---------------------------------------------------------------------------
# Hybrid search core
# ---------------------------------------------------------------------------
def hybrid_search(n, layout, side, rng, deadline, seed_layouts=None):
    best = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    best_side = float(side)
    pool = []

    def remember(cand):
        try:
            a = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return
        s = layout_side(a)
        if s > best_side * 1.35:
            return
        if len(pool) < 10:
            pool.append((s, a))
            return
        widx = int(np.argmax([p[0] for p in pool]))
        if s < pool[widx][0] - 1e-9:
            pool[widx] = (s, a)

    def attempt(cand, force=False):
        nonlocal best, best_side
        try:
            a = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return False
        s = layout_side(a)
        if s >= best_side - 1e-12:
            return False
        if not force and time_left() < 0.14:
            return False
        res = certify_candidate(n, a)
        if res is not None and res[1] < best_side - 1e-12:
            best, best_side = res[0], res[1]
            remember(best)
            return True
        return False

    remember(best)
    if seed_layouts:
        for s in seed_layouts:
            remember(s)

    if time_left() > 0.9:
        try:
            rot = best_global_rotation(best, coarse=72, fine=20)
            attempt(rot)
        except Exception:
            pass

    if n <= 240 and time_left() > 2.0:
        try:
            for frac in (0.006, 0.015):
                if time_left() < 1.5:
                    break
                cand = vacancy_reinsert(best, best_side * (1.0 - frac), n, rng, iters=100)
                if cand is not None and attempt(cand[0]):
                    break
        except Exception:
            pass

    if n >= 4 and (n <= 1500 or time_left() > 3.0) and time_left() > 1.9:
        try:
            for frac in (0.004, 0.012):
                if time_left() < 1.5:
                    break
                cand = cluster_move(best, best_side * (1.0 - frac), n, rng, iters=130)
                if cand is not None and attempt(cand[0]):
                    break
        except Exception:
            pass

    kk = math.isqrt(n)
    if kk * kk == n - 1 and n >= 5 and time_left() > 1.8:
        try:
            base = grid_layout(n - 1)
            specs = [
                (0.0, 0.0, math.pi / 4.0),
                (0.35, 0.35, -math.pi / 4.0),
                (-0.35, 0.35, math.pi / 4.0),
            ]
            for dx, dy, th in specs:
                if time_left() < 1.4:
                    break
                arr = center_layout(wrap_angles(np.vstack([base, [dx, dy, th]])))
                f2, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=60000)
                if len(f2) == 0:
                    continue
                out, sd, ov = direct_relax(arr, n, f2, s2, penalty=170.0, maxiter=130)
                if ov <= 1e-8 and attempt(out):
                    break
                goal = best_side * (1.0 - 0.006)
                rel, _ = relax_energy(out, goal, n, f2, s2, maxiter=100)
                cand = pbd_repair(rel, goal, n, f2, s2, rng, iters=120)
                if cand is not None and attempt(cand[0]):
                    break
        except Exception:
            pass

    base_sigma = 0.003 + 0.012 / math.sqrt(max(1, n))
    delta = 0.004
    fails = 0
    it = 0
    boost = 1.0
    max_iters = 260 if n <= 80 else (210 if n <= 200 else (160 if n <= 420 else 90))
    lb = math.sqrt(max(1.0, float(n))) * 1.0002

    while time.time() < deadline and time_left() > 0.55 and it < max_iters:
        it += 1
        if pool and (fails > 6 or rng.random() < 0.22):
            if rng.random() < 0.65:
                base = min(pool, key=lambda z: z[0])[1].copy()
            else:
                base = pool[int(rng.integers(len(pool)))][1].copy()
        else:
            base = best.copy()
        base_side = layout_side(base)
        if base_side <= 1e-9:
            base = grid_layout(n)
            base_side = layout_side(base)
        ref_side = min(base_side, best_side * 1.01)
        target = max(ref_side * (1.0 - delta), lb)
        if target >= base_side:
            target = base_side * (1.0 - 0.004)
        if target <= lb:
            target = lb * 1.0002

        f0, s0 = neighbor_pairs(base, radius=OPT_RADIUS + 0.8, max_pairs=60000)
        if len(f0) == 0 and n > 1 and n <= 120:
            f0, s0 = np.triu_indices(n, 1)

        sig = base_sigma * boost
        asig = min(0.06, 0.006 + 0.012 * math.sqrt(max(0.0, boost - 1.0)))
        st = None
        direct = None
        improved = False
        small = n <= LOCAL_N_MAX

        try:
            if small:
                move = int(rng.integers(0, 100))
                if move < 14:
                    st = perturb_layout(base, rng, sig, asig, rotate_prob=0.03)
                elif move < 27:
                    st = scale_for_target(base, target, int(rng.integers(0, 3)), rng)
                elif move < 38:
                    st = anisotropic(base, rng, 1.0)
                    st = scale_for_target(st, target, 0, rng)
                elif move < 48:
                    st = cluster_perturb(base, rng, 1.0)
                    st = scale_for_target(st, target, int(rng.integers(0, 3)), rng)
                elif move < 58:
                    st = perturb_layout(base, rng, sig, asig, rotate_prob=0.05)
                    fst, sst = neighbor_pairs(st, radius=OPT_RADIUS + 0.8, max_pairs=60000)
                    if len(fst) == 0 and n <= 120:
                        fst, sst = np.triu_indices(n, 1)
                    rel, _ = relax_energy(st, target, n, fst, sst, maxiter=90)
                    st = rel
                elif move < 68:
                    pen = float(rng.choice([15.0, 50.0, 110.0, 170.0, 400.0]))
                    out, sd, ov = direct_relax(
                        base, n, f0, s0, penalty=pen,
                        maxiter=105 if n <= 180 else 70,
                    )
                    st = out
                elif move < 76:
                    cand = compression_move(best, target, n, rng, iters=125)
                    if cand is not None:
                        direct = cand
                elif move < 84:
                    cand = vacancy_reinsert(
                        best, target, n, rng, iters=110,
                        max_candidates=110 if n <= 220 else 72,
                    )
                    if cand is not None:
                        direct = cand[0]
                elif move < 92:
                    cand = cluster_move(best, target, n, rng, iters=130)
                    if cand is not None:
                        direct = cand[0]
                else:
                    st = rotate_layout(base, float(rng.normal(0.0, 0.035 * boost)))
                    fst, sst = neighbor_pairs(st, radius=OPT_RADIUS + 0.8, max_pairs=60000)
                    if len(fst) == 0 and n <= 120:
                        fst, sst = np.triu_indices(n, 1)
                    rel, _ = relax_energy(st, target, n, fst, sst, maxiter=80)
                    st = rel
            else:
                move = int(rng.integers(0, 70))
                if move < 18:
                    st = perturb_layout(base, rng, sig, asig, rotate_prob=0.02)
                elif move < 34:
                    st = scale_for_target(base, target, int(rng.integers(0, 3)), rng)
                elif move < 46:
                    st = anisotropic(base, rng, 0.75)
                    st = scale_for_target(st, target, 0, rng)
                elif move < 56:
                    st = rotate_layout(base, float(rng.normal(0.0, 0.03)))
                elif move < 62:
                    if n <= 900:
                        cand = vacancy_reinsert(
                            best, target, n, rng, iters=55,
                            max_candidates=48,
                        )
                        if cand is not None:
                            direct = cand[0]
                    else:
                        st = cluster_perturb(base, rng, 0.6)
                        st = scale_for_target(st, target, 0, rng)
                else:
                    if n <= 1500:
                        cand = cluster_move(best, target, n, rng, iters=75)
                        if cand is not None:
                            direct = cand[0]
                    else:
                        st = rotate_layout(base, float(rng.normal(0.0, 0.025)))
        except Exception:
            st = None
            direct = None

        if direct is not None:
            if attempt(direct):
                improved = True
            else:
                remember(direct)
        elif st is not None:
            try:
                st = center_layout(wrap_angles(np.asarray(st, dtype=float)))
            except Exception:
                st = None
            if (st is not None and st.ndim == 2 and st.shape[1] == 3
                    and len(st) == n and np.all(np.isfinite(st))):
                f1, s1 = neighbor_pairs(st, radius=OPT_RADIUS + 0.8, max_pairs=60000)
                if len(f1) == 0 and n <= 120:
                    f1, s1 = np.triu_indices(n, 1)
                iters = 180 if n <= 120 else (125 if n <= 260 else (90 if n <= 420 else 60))
                res = pbd_repair(
                    st, target, n, f1, s1, rng,
                    iters=iters, damp=0.74, shake=0.004,
                )
                if res is not None:
                    cand = res[0]
                    if attempt(cand):
                        improved = True
                    else:
                        remember(cand)
                else:
                    if n <= 260 and time_left() > 1.1:
                        soft = pbd_soft(st, target, n, f1, s1, rng, iters=45)
                        if soft is not None:
                            rel, _ = relax_energy(soft, target, n, f1, s1, maxiter=55)
                            res2 = pbd_repair(
                                rel, target, n, f1, s1, rng,
                                iters=max(45, iters // 2),
                            )
                            if res2 is not None:
                                if attempt(res2[0]):
                                    improved = True
                                else:
                                    remember(res2[0])

        if improved:
            fails = 0
            delta = min(0.05, delta * 1.5)
            boost = 1.0
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.003
            boost = min(5.0, boost * 1.1)
            if fails > 90:
                break

        if it % 18 == 0 and time_left() > 0.9:
            try:
                rot = best_global_rotation(best, coarse=36, fine=10)
                attempt(rot)
            except Exception:
                pass

        if fails > 34:
            fails = 0
            if pool and rng.random() < 0.55:
                base = min(pool, key=lambda z: z[0])[1].copy()
                remember(base)
            else:
                reset_target = max(math.sqrt(n), best_side * 0.97)
                reset = random_start_layout(n, reset_target, rng)
                remember(reset)

    if time_left() > 0.25:
        try:
            rot = best_global_rotation(best, coarse=110, fine=30)
            attempt(rot, force=True)
        except Exception:
            pass

    return best, best_side


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    puzzles = []
    try:
        loaded_puzzles = json.loads((ROOT / "puzzles.json").read_text())
        if isinstance(loaded_puzzles, list):
            puzzles = loaded_puzzles
        elif isinstance(loaded_puzzles, dict):
            puzzles = [int(k) for k in loaded_puzzles.keys() if str(k).isdigit()]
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

    def write_output(key, layout):
        n_val = int(key)
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        except Exception:
            arr = center_layout(grid_layout(n_val))
        if len(arr) != n_val or not np.all(np.isfinite(arr)) or not is_overlap_free(arr):
            arr = center_layout(grid_layout(n_val))

        merged = dict(cached)
        new_side = layout_side(arr)
        old = merged.get(key)
        do_update = old is None
        if old is not None:
            try:
                old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                if (len(old_arr) != n_val or not np.all(np.isfinite(old_arr))
                        or not is_overlap_free(old_arr)):
                    do_update = True
                else:
                    do_update = new_side < layout_side(old_arr) - 1e-9
            except Exception:
                do_update = True
        if do_update:
            merged[key] = arr.tolist()

        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass

        selected = merged.get(key, arr.tolist())
        try:
            sel = center_layout(wrap_angles(np.asarray(selected, dtype=float)))
            if len(sel) != n_val or not is_overlap_free(sel):
                sel = center_layout(grid_layout(n_val))
            selected = sel.tolist()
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
        out[key] = selected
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
            nv = int(nn)
            arr = None
            if key_str in layouts:
                res = certify_candidate(nv, layouts[key_str])
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(nv))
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
        write_output(key, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.55
    state = {
        "arr": center_layout(np.asarray(best_layout, dtype=float)),
        "side": float(best_side),
    }

    def try_top(cand, force=False):
        try:
            a = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return False
        s = layout_side(a)
        if s < state["side"] - 1e-12:
            if not force and time_left() < 0.16:
                return False
            res = certify_candidate(n, a)
            if res is not None and res[1] < state["side"] - 1e-12:
                state["arr"] = res[0]
                state["side"] = res[1]
                return True
        return False

    if time_left() > 1.2:
        try:
            rot = best_global_rotation(state["arr"], coarse=72, fine=22)
            try_top(rot)
        except Exception:
            pass

    seeds = []

    def add_seed(c):
        try:
            a = center_layout(wrap_angles(np.asarray(c, dtype=float)))
        except Exception:
            return
        if a.ndim == 2 and a.shape[1] == 3 and len(a) == n and np.all(np.isfinite(a)):
            if layout_side(a) < state["side"] * 1.25:
                seeds.append(a)

    if time_left() > 1.0:
        try:
            sc = scaled_shrink_candidates(
                n, state["arr"], state["side"], rng,
                min(deadline, time.time() + min(1.0, max(0.25, time_left() * 0.14))),
                count=11 if n <= 300 else 7,
            )
            for c in sc:
                add_seed(c)
                try_top(c)
        except Exception:
            pass

    if n >= 5 and time_left() > 1.2:
        try:
            dl = min(deadline, time.time() + min(0.9, max(0.28, time_left() * 0.12)))
            comp = []
            try:
                comp.extend(build_central_seeds(n, layouts, rng, dl))
            except Exception:
                pass
            try:
                comp.extend(build_composition_seeds(n, layouts, rng, dl))
            except Exception:
                pass
            try:
                comp.extend(build_block_seeds(
                    n, layouts, rng, dl,
                    budget=3 if n <= 220 else 2,
                ))
            except Exception:
                pass
            try:
                comp.extend(build_center_block_seeds(
                    n, layouts, rng, dl, state["side"] * 0.998,
                    budget=6 if n <= 220 else 3,
                ))
            except Exception:
                pass
            for c in comp:
                add_seed(c)
            comp.sort(key=layout_side)
            for idx, c in enumerate(comp[:36]):
                if time_left() < 1.0:
                    break
                if idx < 4 and layout_side(c) < state["side"] * 1.08:
                    try:
                        r = best_global_rotation(c, coarse=52, fine=15)
                        add_seed(r)
                        c = r
                    except Exception:
                        pass
                try_top(c)
        except Exception:
            pass

    clean = []
    for s in seeds:
        try:
            a = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            continue
        if a.ndim == 2 and a.shape[1] == 3 and len(a) == n and np.all(np.isfinite(a)):
            clean.append(a)
    clean.sort(key=layout_side)
    clean = clean[:36]

    for idx, seed in enumerate(clean[:24]):
        if time_left() < 1.0:
            break
        if idx < 3:
            try:
                rot = best_global_rotation(seed, coarse=54, fine=15)
                if layout_side(rot) < layout_side(seed):
                    seed = rot
            except Exception:
                pass
        try_top(seed)

    if time_left() > 1.0:
        try:
            out, out_side = hybrid_search(
                n, state["arr"], state["side"], rng, deadline,
                seed_layouts=clean,
            )
            if out_side < state["side"] - 1e-12:
                res = certify_candidate(n, out)
                if res is not None and res[1] < state["side"] - 1e-12:
                    state["arr"], state["side"] = res
        except Exception:
            pass

    try:
        if time_left() > 0.25:
            rot = best_global_rotation(state["arr"], coarse=120, fine=38)
            try_top(rot, force=True)
    except Exception:
        pass

    try:
        ok = bool(getattr(evaluate_layout(n, state["arr"].tolist()), "valid", False))
    except Exception:
        ok = False
    if not ok:
        state["arr"] = center_layout(grid_layout(n))

    write_output(key, state["arr"])


if __name__ == "__main__":
    main()
