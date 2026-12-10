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

TIME_LIMIT = 8.1
START_TIME = time.time()

CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8
LOCAL_N_MAX = 360

MACRO_M = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 16, 17, 20, 25)

SMALL_CACHE = {}
BEST_BY_M = {}
LOADED_INC = {}
EXTRA_BLOCKS_ARR = {}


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
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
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


def projection_compact(layout, max_iters=4, tol=1e-10):
    """Exact empty-corridor compaction along the two container axes.

    Squares are grouped by the connected components of their projections on an
    axis.  Components separated by a positive gap are translated together until
    the gap disappears.  This preserves non-overlap exactly and can expose a
    smaller bounding square or create a cleaner pocket for reinsertion.
    """
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    n = len(arr)
    if n <= 1:
        return arr

    for _ in range(max_iters):
        moved = False
        for axis in (0, 1):
            th = arr[:, 2]
            h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
            lo = arr[:, axis] - h
            hi = arr[:, axis] + h
            order = np.argsort(lo, kind="mergesort")
            shifts = np.zeros(n, dtype=float)
            cur_max = float(hi[order[0]])
            comp_start = 0
            comp_shift = 0.0
            for pos in range(1, n):
                idx = int(order[pos])
                if lo[idx] > cur_max + tol:
                    shifts[order[comp_start:pos]] = comp_shift
                    gap = float(lo[idx] - cur_max)
                    comp_shift += gap
                    comp_start = pos
                    cur_max = float(hi[idx])
                else:
                    if hi[idx] > cur_max:
                        cur_max = float(hi[idx])
            shifts[order[comp_start:n]] = comp_shift
            if comp_shift > tol:
                arr[:, axis] -= shifts
                moved = True
        arr = center_layout(arr)
        if not moved:
            break
    return wrap_angles(center_layout(arr))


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
                options={"xatol": 1e-13, "maxiter": 42},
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


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=50000):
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


def pairs_for(layout, radius=OPT_RADIUS):
    m = len(layout)
    if m <= 110:
        return np.triu_indices(m, 1)
    return neighbor_pairs(layout, radius=radius, max_pairs=50000)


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


def _sat_overlap(cx, cy, ct, st, xj, yj, cj, sj, tol=1e-8):
    dx = cx - xj
    dy = cy - yj
    for ax, ay in ((ct, st), (-st, ct), (cj, sj), (-sj, cj)):
        ri = 0.5 * (abs(ax * ct + ay * st) + abs(-ax * st + ay * ct))
        rj = 0.5 * (abs(ax * cj + ay * sj) + abs(-ax * sj + ay * cj))
        if abs(ax * dx + ay * dy) >= ri + rj - tol:
            return False
    return True


def _sample_free_xy(L, theta, n_existing, rng, hints=None, max_candidates=4200):
    h = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    lim = 0.5 * float(L) - h - 1e-8
    if lim < -1e-7:
        return np.zeros((0, 2), dtype=float)
    if lim < 1e-9:
        return np.array([[0.0, 0.0]], dtype=float)

    has_hints = hints is not None
    target_global = max(12, int(max_candidates * (0.55 if has_hints else 0.95)))
    if n_existing <= 120:
        base_step = 0.060
    elif n_existing <= 420:
        base_step = 0.095
    else:
        base_step = max(0.14, 0.75 * float(L) / 70.0)

    max_axis = max(3, int(math.sqrt(float(target_global))) + 1)
    count = int(max(3, min(max_axis, math.floor(2.0 * lim / max(base_step, 1e-9)) + 1)))
    xs = np.linspace(-lim, lim, count)
    xy = np.stack(np.meshgrid(xs, xs), axis=-1).reshape(-1, 2)

    if has_hints:
        try:
            harr = np.asarray(hints, dtype=float).reshape(-1, 2)
        except Exception:
            harr = np.zeros((0, 2), dtype=float)
        for hx, hy in harr[:4]:
            hx = float(min(max(hx, -lim), lim))
            hy = float(min(max(hy, -lim), lim))
            rad = min(1.25, max(0.55, 0.28 * float(L)))
            lstep = 0.085 if n_existing <= 600 else 0.11
            nloc = int(max(4, min(12, math.floor(2.0 * rad / lstep) + 1)))
            lx = np.linspace(max(-lim, hx - rad), min(lim, hx + rad), nloc)
            ly = np.linspace(max(-lim, hy - rad), min(lim, hy + rad), nloc)
            local = np.stack(np.meshgrid(lx, ly), axis=-1).reshape(-1, 2)
            xy = np.vstack([xy, local, np.array([[hx, hy]], dtype=float)])

    if len(xy) > max_candidates:
        sel = rng.choice(len(xy), size=int(max_candidates), replace=False)
        xy = xy[sel]
    return xy


def free_placement(existing, L, rng, hints=None, max_candidates=4200):
    """Find one non-overlapping unit square in a centered container.

    A candidate is first screened with a conservative circumradius argument;
    only near-boundary cases use exact SAT tests.  Hints can focus the dense
    local sampling on a removed layer or pocket.
    """
    arr = np.asarray(existing, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        arr = np.zeros((0, 3), dtype=float)
    n = len(arr)
    if L <= 1e-9:
        return None
    if n == 0:
        return np.array([[0.0, 0.0, 0.0]], dtype=float)

    c_ex = np.cos(arr[:, 2])
    s_ex = np.sin(arr[:, 2])
    h_ex = 0.5 * (np.abs(c_ex) + np.abs(s_ex))
    tree = cKDTree(np.ascontiguousarray(arr[:, :2]))

    angles = [0.0, math.pi / 4.0, float(rng.normal(0.0, 0.16))]
    if n <= 40 and rng.random() < 0.45:
        angles.append(float(rng.uniform(-0.28, 0.28)))

    best = None
    best_score = -1e100

    for theta in angles:
        theta = float((theta + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0)
        ct = math.cos(theta)
        st = math.sin(theta)
        h = 0.5 * (abs(ct) + abs(st))
        if 2.0 * h > L + 1e-7:
            continue

        xy = _sample_free_xy(L, theta, n, rng, hints=hints, max_candidates=max_candidates)
        if len(xy) == 0:
            continue

        dist, nearest = tree.query(xy, k=1)
        safe = dist > (h + 0.7071067811865476 + 1e-8)
        free = safe.copy()
        near = np.where(~safe)[0]

        for ii in near:
            cx = float(xy[ii, 0])
            cy = float(xy[ii, 1])
            j0 = int(nearest[ii]) if np.ndim(nearest) else int(nearest)
            if (abs(cx - arr[j0, 0]) < h + h_ex[j0] - 1e-12 and
                    abs(cy - arr[j0, 1]) < h + h_ex[j0] - 1e-12):
                if _sat_overlap(cx, cy, ct, st, arr[j0, 0], arr[j0, 1], c_ex[j0], s_ex[j0]):
                    free[ii] = False
                    continue

            nb = tree.query_ball_point((cx, cy), r=float(h + 0.711))
            ok = True
            for j in nb:
                j = int(j)
                if abs(cx - arr[j, 0]) >= h + h_ex[j] - 1e-12 or abs(cy - arr[j, 1]) >= h + h_ex[j] - 1e-12:
                    continue
                if _sat_overlap(cx, cy, ct, st, arr[j, 0], arr[j, 1], c_ex[j], s_ex[j]):
                    ok = False
                    break
            free[ii] = ok

        fi = np.where(free)[0]
        if len(fi):
            scores = dist[fi] - h + rng.normal(0.0, 1e-5, size=len(fi))
            pbest = int(np.argmax(scores))
            p = int(fi[pbest])
            sc = float(scores[pbest])
            if sc > best_score:
                best_score = sc
                best = np.array([xy[p, 0], xy[p, 1], theta], dtype=float)

    return best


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


def random_box_layout(n, target, rng, angle_prob=0.65):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    half = 0.5 * float(target)
    th = rng.normal(0.0, 0.28, n)
    if angle_prob > 0.0:
        mask = rng.random(n) < angle_prob
        if np.any(mask):
            th[mask] += rng.choice(
                [-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0],
                size=int(np.sum(mask)),
            )
    th = (th + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lim = np.maximum(half - h - 1e-4, 1e-4)
    xy = rng.uniform(-1.0, 1.0, (n, 2)) * lim[:, None]
    arr = np.column_stack((xy, th))
    return wrap_angles(center_layout(arr))


def make_target_seed(layout, n, target, rng, mode):
    base = center_layout(np.asarray(layout, dtype=float)) if layout is not None else grid_layout(n)
    mode = int(mode) % 5
    if mode == 0:
        sig = 0.018 + 0.060 * rng.random()
        return perturb_layout(base, rng, sig, 0.08 + 0.28 * rng.random(), rotate_prob=0.22)
    if mode == 1:
        w = math.isqrt(n - 1) + 1 if n > 1 else 1
        arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
        arr = center_layout(arr)
        minx, maxx, miny, maxy = bounds(arr)
        span = max(maxx - minx, maxy - miny, 1e-9)
        scale = min(1.0, 0.97 * float(target) / span)
        arr[:, 0] *= scale
        arr[:, 1] *= scale
        th = rng.normal(0.0, 0.12, n)
        mask = rng.random(n) < 0.22
        if np.any(mask):
            th[mask] += rng.choice(
                [-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0],
                size=int(np.sum(mask)),
            )
        arr[:, 2] = th
        arr[:, :2] += rng.normal(0.0, 0.015, (n, 2))
        return wrap_angles(center_layout(arr))
    if mode == 2:
        k = math.isqrt(max(0, n - 1))
        if k >= 1 and k * k + 1 == n:
            coords = []
            for j in range(k):
                for i in range(k):
                    coords.append([i - (k - 1) * 0.5, j - (k - 1) * 0.5, 0.0])
            if rng.random() < 0.65:
                ex, ey = 0.0, 0.0
            else:
                ex = float(rng.uniform(-0.5 * max(1, k - 1), 0.5 * max(1, k - 1)))
                ey = float(rng.uniform(-0.5 * max(1, k - 1), 0.5 * max(1, k - 1)))
            extra_angle = math.pi / 4.0 if rng.random() < 0.65 else float(rng.normal(0.0, 0.25))
            coords.append([ex, ey, extra_angle])
            arr = np.asarray(coords, dtype=float)
            th = arr[:, 2].copy()
            mask = rng.random(n) < 0.18
            if np.any(mask):
                th[mask] += rng.normal(0.0, 0.22, int(np.sum(mask)))
            arr[:, 2] = th
            arr[:, :2] += rng.normal(0.0, 0.02, (n, 2))
            return wrap_angles(center_layout(arr))
        return random_box_layout(n, target, rng, 0.7)
    if mode == 3:
        return random_box_layout(n, target, rng, 0.75)
    arr = base.copy()
    ang = float(rng.normal(0.0, 0.15))
    c, s = math.cos(ang), math.sin(ang)
    x = arr[:, 0].copy()
    y = arr[:, 1].copy()
    arr[:, 0] = c * x - s * y
    arr[:, 1] = s * x + c * y
    arr[:, 2] += ang
    minx, maxx, miny, maxy = bounds(arr)
    span = max(maxx - minx, maxy - miny, 1e-9)
    scale = min(1.0, 0.98 * float(target) / span)
    arr[:, 0] *= scale
    arr[:, 1] *= scale
    arr[:, 2] += rng.normal(0.0, 0.10, n)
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


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(x, y, cos, sin, first, second)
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
        h_i = 0.5 * (
            np.sign(du_i) * (apx * c_i + apy * s_i)
            + np.sign(dv_i) * (apx * (-s_i) + apy * c_i)
        )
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
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            energy_grad,
            x0,
            args=(n, first, second, half),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 32, "maxcor": 20},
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


def direct_relax(layout, n, first, second, penalty=90.0, maxiter=110):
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
            direct_energy_grad,
            x0,
            args=(n, first, second, float(penalty)),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 36, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def find_cached(m):
    if m <= 0:
        return None
    for pool in (BEST_BY_M, SMALL_CACHE, LOADED_INC, EXTRA_BLOCKS_ARR):
        if m in pool:
            try:
                arr = np.asarray(pool[m], dtype=float)
            except Exception:
                continue
            if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                return center_layout(wrap_angles(arr))
    return None


def get_best_layout(m):
    arr = find_cached(m)
    if arr is not None:
        return arr
    return center_layout(grid_layout(m))


def remember(m, layout):
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr):
        return None
    s = layout_side(arr)
    old = BEST_BY_M.get(m)
    if old is None or s < layout_side(old) - 1e-12:
        BEST_BY_M[m] = arr
        SMALL_CACHE[m] = arr
        return s
    return None


def certify(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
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
    if not er.valid:
        return None
    return arr, float(er.side_length), er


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
        blk = best_global_rotation(wrap_angles(center_layout(blk)), coarse=24, fine=6)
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


def _seed_block(m, rng):
    blk = get_best_layout(m)
    if len(blk) != m or not np.all(np.isfinite(blk)):
        blk = grid_layout(m)
    return center_layout(wrap_angles(np.asarray(blk, dtype=float)))


def structured_seed(n, target, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if n == 1:
        return center_layout(np.array([[0.0, 0.0, 0.0]], dtype=float))

    kind = int(rng.integers(0, 6))
    rows = max(1, int(math.ceil(math.sqrt(n))))
    rows = min(rows, n)
    base = n // rows
    rem = n % rows
    counts = [base] * rows
    order = sorted(range(rows), key=lambda r: abs(r - (rows - 1) / 2.0))
    for r in order[:rem]:
        counts[r] += 1

    maxc = max(counts) if counts else 1
    sx = float(max(target, 0.1)) / max(1, maxc)
    sy = float(max(target, 0.1)) / max(1, rows)
    pts = []
    for r, c in enumerate(counts):
        y = -0.5 * target + (r + 0.5) * sy
        row_off = rng.normal(0.0, 0.012 * max(1.0, target) / max(1.0, rows))
        for j in range(c):
            x = (j - (c - 1) / 2.0) * sx + row_off
            x += rng.normal(0.0, 0.008 * max(1.0, target))
            yy = y + rng.normal(0.0, 0.008 * max(1.0, target))
            pts.append([x, yy, 0.0])
    arr = np.asarray(pts, dtype=float)
    if len(arr) != n:
        return center_layout(grid_layout(n))

    if kind == 0:
        th = np.zeros(n)
    elif kind == 1:
        th = np.where((np.arange(n) % 2) == 0, np.pi / 4.0, 0.0)
    elif kind == 2:
        th = rng.choice([0.0, 0.0, 0.0, np.pi / 4.0, -np.pi / 4.0], size=n)
        th += rng.normal(0.0, 0.025, n)
    elif kind == 3:
        r2 = arr[:, 0] ** 2 + arr[:, 1] ** 2
        med = float(np.median(r2)) if n else 1.0
        th = np.where(r2 < med * 0.72, np.pi / 4.0, 0.0)
    elif kind == 4:
        th = np.where((np.arange(n) % 3) == 0, np.pi / 4.0, 0.0)
    else:
        th = rng.normal(0.0, 0.12, n)

    arr[:, 2] = th
    if rng.random() < 0.35:
        aa = float(rng.normal(0.0, 0.045))
        c = math.cos(aa)
        s = math.sin(aa)
        x = arr[:, 0].copy()
        y = arr[:, 1].copy()
        arr[:, 0] = c * x - s * y
        arr[:, 1] = s * x + c * y
        arr[:, 2] += aa
    return wrap_angles(center_layout(arr))


def macro_grid_seed(n, target, rng):
    if n <= 2:
        return structured_seed(n, target, rng)

    choices = [m for m in MACRO_M if 1 <= m < n]
    if choices:
        m = int(choices[int(rng.integers(len(choices)))])
    else:
        m = max(1, n // 3)
    if n > 28 and rng.random() < 0.26:
        lo = max(1, n // 8)
        hi = max(2, n // 2)
        if hi > lo:
            m = int(rng.integers(lo, hi + 1))
    m = max(1, min(m, n - 1))
    blk0 = _seed_block(m, rng)
    if len(blk0) != m:
        return structured_seed(n, target, rng)

    place = int(rng.integers(0, 5))
    need = n - m
    if need <= 0:
        return blk0

    L = max(float(target), math.sqrt(max(1.0, n)) * 1.02, layout_side(blk0) + 0.80)
    for _attempt in range(6):
        blk = blk0.copy()
        minx, maxx, miny, maxy = bounds(blk)
        if place == 1:
            shift_x = -L / 2.0 - minx
            shift_y = -L / 2.0 - miny
        elif place == 2:
            shift_x = L / 2.0 - maxx
            shift_y = -L / 2.0 - miny
        elif place == 3:
            shift_x = -L / 2.0 - minx
            shift_y = L / 2.0 - maxy
        elif place == 4:
            shift_x = L / 2.0 - maxx
            shift_y = L / 2.0 - maxy
        else:
            shift_x = -0.5 * (minx + maxx)
            shift_y = -0.5 * (miny + maxy)
        blk[:, 0] += shift_x
        blk[:, 1] += shift_y

        bminx, bmaxx, bminy, bmaxy = bounds(blk)
        offx = float(rng.uniform(-0.35, 0.35))
        offy = float(rng.uniform(-0.35, 0.35))
        xs = np.arange(-L / 2.0 + 0.5 + offx, L / 2.0 - 0.5 + 1e-9, 1.0)
        ys = np.arange(-L / 2.0 + 0.5 + offy, L / 2.0 - 0.5 + 1e-9, 1.0)
        avail = []
        for yy in ys:
            for xx in xs:
                if (bminx - 0.5 <= xx <= bmaxx + 0.5 and
                        bminy - 0.5 <= yy <= bmaxy + 0.5):
                    continue
                avail.append((float(xx), float(yy)))

        if len(avail) >= need:
            bcx = 0.5 * (bminx + bmaxx)
            bcy = 0.5 * (bminy + bmaxy)
            d = [((x - bcx) ** 2 + (y - bcy) ** 2, i) for i, (x, y) in enumerate(avail)]
            d.sort()
            take = [avail[i] for _, i in d[:need]]
            fill = np.asarray([[x, y, 0.0] for x, y in take], dtype=float)
            arr = np.vstack([blk, fill])
            return wrap_angles(center_layout(arr))

        place = (place + 1) % 5
        L *= 1.075

    return structured_seed(n, target, rng)


def repack_seed(best, rng):
    arr = center_layout(np.asarray(best, dtype=float)).copy()
    n = len(arr)
    if n <= 4:
        return perturb_layout(arr, rng, 0.012, 0.06, rotate_prob=0.05)

    sx = -1.0 if rng.random() < 0.5 else 1.0
    sy = -1.0 if rng.random() < 0.5 else 1.0
    score = sx * arr[:, 0] + sy * arr[:, 1]
    frac = 0.05 + 0.30 * float(rng.random())
    kr = max(1, min(n - 1, int(round(n * frac))))
    idx = np.argsort(score)[-kr:]
    old = arr[idx].copy()
    keep = np.delete(arr, idx, axis=0)

    rb = bounds(old)
    w = max(1.0, rb[1] - rb[0] + 0.6)
    h = max(1.0, rb[3] - rb[2] + 0.6)
    cx = 0.5 * (rb[0] + rb[1])
    cy = 0.5 * (rb[2] + rb[3])

    new = np.zeros((kr, 3), dtype=float)
    new[:, 0] = rng.uniform(cx - 0.65 * w, cx + 0.65 * w, kr)
    new[:, 1] = rng.uniform(cy - 0.65 * h, cy + 0.65 * h, kr)
    if rng.random() < 0.55:
        new[:, 2] = rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0], size=kr)
        new[:, 2] += rng.normal(0.0, 0.06, kr)
    else:
        new[:, 2] = old[:, 2] + rng.normal(0.0, 0.18, kr)
    out = np.vstack([keep, new])
    return wrap_angles(center_layout(out))


def patch_swap_seed(layout, rng, target=None):
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    n = len(arr)
    if n < 8:
        return perturb_layout(arr, rng, 0.008, 0.055, rotate_prob=0.08)

    minx, maxx, miny, maxy = bounds(arr)
    span = max(maxx - minx, maxy - miny, 1e-9)
    pside = max(0.85, float(span * rng.uniform(0.24, 0.54)))
    mode = int(rng.integers(0, 4))
    if mode == 0:
        cx = minx + 0.5 * pside if rng.random() < 0.5 else maxx - 0.5 * pside
        cy = miny + 0.5 * pside if rng.random() < 0.5 else maxy - 0.5 * pside
    elif mode == 1:
        cx = 0.5 * (minx + maxx)
        cy = 0.5 * (miny + maxy)
        pside = max(0.85, min(pside, span * 0.46))
    elif mode == 2:
        if rng.random() < 0.5:
            cx = minx + 0.5 * pside if rng.random() < 0.5 else maxx - 0.5 * pside
            cy = float(rng.uniform(miny + 0.5 * pside, maxy - 0.5 * pside))
        else:
            cy = miny + 0.5 * pside if rng.random() < 0.5 else maxy - 0.5 * pside
            cx = float(rng.uniform(minx + 0.5 * pside, maxx - 0.5 * pside))
    else:
        cx = float(rng.uniform(minx + 0.5 * pside, maxx - 0.5 * pside))
        cy = float(rng.uniform(miny + 0.5 * pside, maxy - 0.5 * pside))

    if maxx - minx <= pside:
        cx = 0.5 * (minx + maxx)
    if maxy - miny <= pside:
        cy = 0.5 * (miny + maxy)

    x0, x1 = cx - 0.5 * pside, cx + 0.5 * pside
    y0, y1 = cy - 0.5 * pside, cy + 0.5 * pside
    d2 = (arr[:, 0] - cx) ** 2 + (arr[:, 1] - cy) ** 2
    inside = np.where((arr[:, 0] >= x0) & (arr[:, 0] <= x1) &
                      (arr[:, 1] >= y0) & (arr[:, 1] <= y1))[0]
    cap = max(4, int(0.46 * n))
    m_target = int(np.clip(round(n * float(rng.uniform(0.10, 0.30))), 3, max(3, cap)))
    if len(inside) < 3 or len(inside) > cap:
        idx = np.argsort(d2)[:m_target]
    else:
        idx = inside
        if len(idx) > m_target + 2:
            idx = idx[np.argsort(d2[idx])[:m_target]]
    m = len(idx)
    if m < 3:
        return perturb_layout(arr, rng, 0.008, 0.055, rotate_prob=0.08)

    ccx = float(np.mean(arr[idx, 0]))
    ccy = float(np.mean(arr[idx, 1]))
    rad = float(np.max(np.sqrt((arr[idx, 0] - ccx) ** 2 + (arr[idx, 1] - ccy) ** 2)))
    fit = max(1.0, min(span * 0.85, max(pside, 2.05 * rad)))
    fit *= float(rng.uniform(0.78, 0.98))
    if target is not None and np.isfinite(target) and target > 1e-9:
        fit = min(fit, max(1.0, float(target) * 0.72))

    blk = get_best_layout(m)
    if len(blk) != m or not np.all(np.isfinite(blk)):
        blk = structured_seed(m, max(fit, 1.0), rng)
    if len(blk) != m or not np.all(np.isfinite(blk)):
        return perturb_layout(arr, rng, 0.008, 0.055, rotate_prob=0.08)
    blk = center_layout(wrap_angles(np.asarray(blk, dtype=float)))
    angles = [0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0,
              float(rng.normal(0.0, 0.07))]
    ang = float(angles[int(rng.integers(len(angles)))])
    blk = rotate_layout(blk, ang)
    bs = layout_side(blk)
    if bs > 1e-9:
        sc = fit / bs
        blk[:, 0] *= sc
        blk[:, 1] *= sc
    blk[:, 0] += ccx
    blk[:, 1] += ccy
    if m and rng.random() < 0.38:
        blk[:, 2] += rng.normal(0.0, 0.032, m)

    keep = np.delete(arr, idx, axis=0)
    out = np.vstack([keep, blk]) if len(keep) else blk
    return wrap_angles(center_layout(out))


def diamond_core_seed(n, target, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if n <= 3:
        return structured_seed(n, target, rng)
    if n <= 9:
        frac = float(rng.uniform(0.28, 0.58))
    else:
        frac = float(rng.uniform(0.16, 0.42))
    m = int(round(n * frac))
    m = max(3, min(m, n - 2))
    if rng.random() < 0.62:
        cands = [int(x) for x in MACRO_M if 3 <= int(x) < n - 1]
        if cands:
            m2 = cands[int(rng.integers(len(cands)))]
            if m2 >= 3 and m2 <= max(3, int(0.68 * n)):
                m = m2
    core = get_best_layout(m)
    if len(core) != m or not np.all(np.isfinite(core)):
        core = structured_seed(m, max(float(target), math.sqrt(max(1, m)) * 1.04), rng)
    if len(core) != m or not np.all(np.isfinite(core)):
        return structured_seed(n, target, rng)
    core = center_layout(wrap_angles(np.asarray(core, dtype=float)))
    ang = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
    ang += float(rng.normal(0.0, 0.032))
    core = rotate_layout(core, ang)

    L = max(float(target), math.sqrt(max(1.0, n)) * 1.035, layout_side(core) + 0.55)
    desired = max(1.0, L * float(rng.uniform(0.40, 0.70)))
    cs = layout_side(core)
    if cs > 1e-9:
        sc = desired / cs
        core[:, 0] *= sc
        core[:, 1] *= sc
    if rng.random() < 0.5:
        core[:, 0] += float(rng.normal(0.0, 0.012 * L))
        core[:, 1] += float(rng.normal(0.0, 0.012 * L))

    need = n - m
    if need <= 0:
        return wrap_angles(center_layout(core))
    best_fill = None
    for attempt in range(7):
        offx = float(rng.uniform(-0.22, 0.22))
        offy = float(rng.uniform(-0.22, 0.22))
        xs = np.arange(-0.5 * L + 0.5 + offx, 0.5 * L - 0.5 + 1e-9, 1.0)
        ys = np.arange(-0.5 * L + 0.5 + offy, 0.5 * L - 0.5 + 1e-9, 1.0)
        bminx, bmaxx, bminy, bmaxy = bounds(core)
        pad = 0.54
        avail = []
        for yy in ys:
            for xx in xs:
                if (bminx - pad <= xx <= bmaxx + pad and
                        bminy - pad <= yy <= bmaxy + pad):
                    continue
                avail.append((float(xx), float(yy)))
        if len(avail) >= need:
            dpos = [((x * x + y * y), i) for i, (x, y) in enumerate(avail)]
            dpos.sort()
            take = [avail[i] for _, i in dpos[:need]]
            fill = np.asarray([[x, y, 0.0] for x, y in take], dtype=float)
            arr = np.vstack([core, fill])
            arr = wrap_angles(center_layout(arr))
            if is_overlap_free(arr):
                return arr
            best_fill = arr
            if attempt >= 2:
                break
        L *= 1.065
    if best_fill is not None:
        return best_fill
    return structured_seed(n, target, rng)


def pocket_insertion_seeds(n, rng, deadline, max_seeds=4):
    """Construct n from cached n-1/n-2 layouts by filling real pockets.

    This is the constructive half of the new placement primitive: it uses exact
    free-space sampling rather than appending the extra squares outside.
    """
    if n <= 2:
        return []
    seeds = []
    seen = set()
    for m in (n - 1, n - 2):
        if len(seeds) >= max_seeds or time_left() < 0.65 or time.time() >= deadline:
            break
        base = find_cached(m)
        if base is None:
            continue
        base = center_layout(wrap_angles(np.asarray(base, dtype=float)))
        if len(base) != m or not np.all(np.isfinite(base)):
            continue
        base = projection_compact(base)
        S = layout_side(base)
        if S <= 1e-9:
            continue
        need = n - m
        if need <= 0 or need > 2:
            continue

        for mult in (1.0, 1.008, 1.018):
            L = S * float(mult)
            if L < layout_side(base) - 1e-8:
                continue
            for corner in range(5):
                if len(seeds) >= max_seeds or time_left() < 0.55 or time.time() >= deadline:
                    return seeds
                placed = base.copy()
                if corner > 0:
                    b = bounds(placed)
                    if corner == 1:
                        alx, aly = -1, -1
                    elif corner == 2:
                        alx, aly = -1, 1
                    elif corner == 3:
                        alx, aly = 1, -1
                    else:
                        alx, aly = 1, 1
                    if alx == -1:
                        dx = -0.5 * L - b[0]
                    else:
                        dx = 0.5 * L - b[1]
                    if aly == -1:
                        dy = -0.5 * L - b[2]
                    else:
                        dy = 0.5 * L - b[3]
                    placed[:, 0] += dx
                    placed[:, 1] += dy
                if (bounds(placed)[1] - bounds(placed)[0] > L + 1e-7 or
                        bounds(placed)[3] - bounds(placed)[2] > L + 1e-7):
                    continue

                ok = True
                for _t in range(need):
                    if time_left() < 0.50 or time.time() >= deadline:
                        ok = False
                        break
                    cand = free_placement(
                        placed, L, rng, hints=None,
                        max_candidates=(2400 if n <= 260 else 1600),
                    )
                    if cand is None:
                        ok = False
                        break
                    placed = np.vstack([placed, cand])
                if not ok:
                    continue
                placed = projection_compact(wrap_angles(center_layout(placed)))
                if layout_side(placed) > S * 1.04 + 1e-7:
                    continue
                key = round(float(layout_side(placed)), 10)
                if key not in seen:
                    seen.add(key)
                    seeds.append(placed)
                if len(seeds) >= max_seeds:
                    return seeds
    return seeds


def layer_reinsert_seeds(n, layout, side, rng, deadline, max_seeds=8):
    """Destructive/constructive layer reinsertion using exact pocket filling.

    A boundary cluster is removed, the remaining layout is compacted exactly by
    empty-corridor compression, aligned to a corner of a smaller container, and
    the removed squares are reinserted with SAT-certified free placements.
    """
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    S = float(side)
    if n < 5 or S <= 1e-9 or len(arr) != n:
        return []

    lower = math.sqrt(float(n))
    seeds = []
    seen = set()
    axes = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]

    if n <= 14:
        k_list = [1, 2, 3]
    elif n <= 60:
        k_list = [
            max(1, int(round(0.12 * n))),
            max(2, int(round(0.22 * n))),
            max(2, int(round(math.sqrt(n)))),
        ]
    elif n <= 400:
        k_list = [
            max(2, int(round(math.sqrt(n)))),
            max(2, int(round(0.10 * n))),
            max(2, int(round(0.17 * n))),
        ]
    else:
        k_list = [
            max(2, min(12, int(round(0.04 * n)))),
            max(2, min(14, int(round(0.06 * n)))),
        ]
    k_list = sorted(set(min(max(1, int(k)), n - 2) for k in k_list if int(k) > 0))
    if not k_list:
        return []

    for ax, ay in axes:
        proj = ax * arr[:, 0] + ay * arr[:, 1]
        order = np.argsort(proj)[::-1]
        for k in k_list:
            if len(seeds) >= max_seeds or time_left() < 0.72 or time.time() >= deadline:
                return seeds
            idx = order[:min(k, n - 2)]
            if len(idx) == 0:
                continue
            rem = np.delete(arr, idx, axis=0)
            if len(rem) < 1:
                continue
            rem = projection_compact(rem)
            L0 = layout_side(rem)
            if L0 >= S - 2e-7:
                continue

            vals = []
            for frac in (0.0, 0.40, 0.70, 0.88):
                L = L0 + frac * (S - L0)
                L = max(L, lower * 1.0005, L0)
                if L < S - 2e-7:
                    vals.append(float(L))
            for mult in (0.9985, 0.9970):
                L = max(L0, lower * 1.0005, S * mult)
                if L < S - 2e-7:
                    vals.append(float(L))
            vals = sorted(set(round(v, 12) for v in vals))
            if not vals:
                continue

            for L in vals[:3]:
                if time_left() < 0.65 or time.time() >= deadline or len(seeds) >= max_seeds:
                    return seeds
                b = bounds(rem)
                if b[1] - b[0] > L + 1e-7 or b[3] - b[2] > L + 1e-7:
                    continue

                if ax != 0.0:
                    ax_align = -1 if ax > 0 else 1
                    aligns = [(ax_align, yy) for yy in (-1, 0, 1)]
                else:
                    ay_align = -1 if ay > 0 else 1
                    aligns = [(xx, ay_align) for xx in (-1, 0, 1)]

                for alx, aly in aligns[:3]:
                    if time_left() < 0.60 or time.time() >= deadline or len(seeds) >= max_seeds:
                        return seeds
                    placed = rem.copy()
                    b = bounds(placed)
                    if alx == -1:
                        dx = -0.5 * L - b[0]
                    elif alx == 1:
                        dx = 0.5 * L - b[1]
                    else:
                        dx = -0.5 * (b[0] + b[1])
                    if aly == -1:
                        dy = -0.5 * L - b[2]
                    elif aly == 1:
                        dy = 0.5 * L - b[3]
                    else:
                        dy = -0.5 * (b[2] + b[3])
                    placed[:, 0] += dx
                    placed[:, 1] += dy
                    bb = bounds(placed)
                    if bb[1] - bb[0] > L + 1e-7 or bb[3] - bb[2] > L + 1e-7:
                        continue

                    hints = arr[idx, :2] + np.array([dx, dy], dtype=float)
                    ok = True
                    mcand = 2400 if n <= 250 else 1600
                    for _t in range(len(idx)):
                        if time_left() < 0.55 or time.time() >= deadline:
                            ok = False
                            break
                        cand = free_placement(
                            placed, L, rng, hints=hints,
                            max_candidates=mcand,
                        )
                        if cand is None:
                            ok = False
                            break
                        placed = np.vstack([placed, cand])
                    if not ok:
                        continue

                    placed = wrap_angles(center_layout(placed))
                    if layout_side(placed) >= S - 2e-8:
                        continue
                    try:
                        placed = projection_compact(placed)
                    except Exception:
                        pass
                    if layout_side(placed) >= S - 2e-8:
                        continue
                    key = round(float(layout_side(placed)), 10)
                    if key in seen:
                        continue
                    seen.add(key)
                    seeds.append(placed)
                    if len(seeds) >= max_seeds:
                        return seeds
    return seeds


def build_composition_seeds(n, rng, deadline, budget=32):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1600:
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
        blk = find_cached(m)
        if blk is None or len(blk) != m:
            continue
        for mx in (False, True):
            for my in (False, True):
                for corner in range(4):
                    if budget <= 0:
                        return seeds
                    if time_left() < 0.75 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner, mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(cand)
                        budget -= 1
    base = find_cached(n - 1) if n > 1 else None
    if base is not None and len(base) == n - 1 and budget > 0:
        arr = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr)
        for kk in range(8):
            if time_left() < 0.75:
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
            budget -= 1
            if budget <= 0:
                break
    return seeds


def aggressive_shrink(n, layout, side, rng, deadline):
    best = center_layout(np.asarray(layout, dtype=float))
    best_side = float(side)
    if n <= 4 or best_side <= 1e-9:
        return best, best_side
    lower = math.sqrt(float(n))
    if n <= 220:
        f_all, s_all = np.triu_indices(n, 1)
    else:
        f_all, s_all = neighbor_pairs(best, radius=4.0, max_pairs=80000)
    targets = []
    seen = set()

    def add_target(L):
        L = float(L)
        if L > lower * 1.0003 + 1e-10 and L < best_side - 2e-6:
            kk = round(L, 10)
            if kk not in seen:
                seen.add(kk)
                targets.append(L)

    for mult in (1.003, 1.006, 1.010, 1.015, 1.022, 1.030, 1.040,
                 1.052, 1.068, 1.088, 1.112, 1.145, 1.185, 1.235):
        add_target(lower * mult)
    for frac in (0.997, 0.993, 0.988, 0.982, 0.975, 0.965, 0.952,
                 0.935, 0.915, 0.890, 0.860):
        add_target(best_side * frac)
    if not targets:
        return best, best_side
    attempts = 7 if n <= 24 else (5 if n <= 60 else (3 if n <= 140 else 2))
    for L in targets:
        if time.time() >= deadline or time_left() < 0.75:
            break
        if L >= best_side - 1e-7:
            continue
        for att in range(attempts):
            if time.time() >= deadline or time_left() < 0.70:
                break
            mode = att % 5
            seed = make_target_seed(best, n, L, rng, mode)
            cand = None
            if n <= 80 and att % 4 == 0:
                try:
                    rel, _ = relax_energy(seed, L, n, f_all, s_all, maxiter=72)
                    cand = pbd_repair(rel, L, n, f_all, s_all, rng, iters=135)
                except Exception:
                    cand = None
            if cand is None:
                iters = 200 if n <= 40 else (150 if n <= 120 else 110)
                cand = pbd_repair(seed, L, n, f_all, s_all, rng, iters=iters)
            if cand is None:
                continue
            arr = center_layout(np.asarray(cand[0], dtype=float))
            if layout_side(arr) >= best_side - 1e-9:
                continue
            arr2 = arr
            if time_left() > 0.85 and n <= 180 and att % 2 == 0:
                try:
                    out, _s_out, ov = direct_relax(arr, n, f_all, s_all, penalty=95.0, maxiter=72)
                    if ov <= 1e-7 and layout_side(out) <= layout_side(arr) + 1e-7:
                        arr2 = out
                except Exception:
                    pass
            res = certify(n, arr2)
            if res is not None and res[1] < best_side - 1e-12:
                best, best_side = res[0], res[1]
                remember(n, best)
                if n > 220:
                    f_all, s_all = neighbor_pairs(best, radius=4.0, max_pairs=80000)
                break
    return best, best_side


def improve_local(n, layout, side, rng, deadline):
    if n <= 1:
        return center_layout(np.asarray(layout, dtype=float)), float(side)
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)

    def attempt(cand):
        nonlocal best_layout, best_side
        try:
            comp = projection_compact(cand)
            if layout_side(comp) < layout_side(cand) - 1e-13 and is_overlap_free(comp):
                cand = comp
        except Exception:
            pass
        res = certify(n, cand)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            remember(n, best_layout)
            return True
        return False

    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)

    try:
        rot = best_global_rotation(best_layout, coarse=96, fine=28)
        if layout_side(rot) < best_side - 1e-12 and attempt(rot):
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    except Exception:
        pass

    delta = 0.003
    fails = 0
    it = 0
    while time.time() < deadline and time_left() > 0.55 and it < 300:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False
        move = int(rng.integers(0, 100))
        try:
            if move < 30:
                cand = pbd_repair(best_layout, target, n, first, second, rng, iters=145)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 55:
                out, _s, ov = direct_relax(best_layout, n, first, second, penalty=110.0, maxiter=105)
                if ov <= 1e-8:
                    improved = attempt(out)
                    if not improved and _s < best_side - 1e-9 and time_left() > 0.85:
                        cand = pbd_repair(out, min(_s, target), n, first, second, rng, iters=115)
                        if cand is not None:
                            improved = attempt(cand[0])
            elif move < 78:
                sigma = 0.003 + 0.012 / math.sqrt(n)
                start = perturb_layout(
                    best_layout, rng,
                    sigma * (1.0 + rng.random()),
                    0.02 + 0.05 * rng.random(),
                    rotate_prob=0.04,
                )
                rel, _ = relax_energy(start, target, n, first, second, maxiter=100)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=125)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 92:
                rel, _ = relax_energy(best_layout, target, n, first, second, maxiter=110)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=125)
                if cand is not None:
                    improved = attempt(cand[0])
            else:
                ang = float(rng.normal(0.0, 0.03))
                start = rotate_layout(best_layout, ang)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=95)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=115)
                if cand is not None:
                    improved = attempt(cand[0])
        except Exception:
            improved = False
        if improved:
            fails = 0
            delta = min(0.05, delta * 1.5)
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.003
            if fails > 45:
                break
    return best_layout, best_side


def global_basin_search(n, best_layout, best_side, rng, deadline):
    lower = math.sqrt(max(1.0, n))
    best = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    best_side = float(best_side)
    if len(best) != n or not np.all(np.isfinite(best)):
        best = center_layout(grid_layout(n))
        best_side = layout_side(best)

    pool = [best.copy()]
    it = 0
    fails = 0

    if n <= 180:
        miter, piter = 92, 118
    elif n <= 600:
        miter, piter = 58, 72
    else:
        miter, piter = 34, 42

    while time.time() < deadline and time_left() > 0.48:
        it += 1
        rem = max(0.0, deadline - time.time())

        if rng.random() < 0.28:
            gap_now = max(0.0005, best_side / lower - 1.0)
            extra = min(0.085, gap_now + 0.035)
            target = lower * (1.0 + float(rng.uniform(0.0005, max(0.0006, extra))))
        else:
            shrink = 10.0 ** float(rng.uniform(-4.0, -1.25))
            target = best_side * (1.0 - shrink)
        target = max(lower * 1.00001, min(target, best_side * 0.99985))

        mode = float(rng.random())
        if pool and mode < 0.26:
            src = pool[int(rng.integers(len(pool)))]
            scale = max(0.35, target / max(1.0, math.sqrt(n)))
            seed = perturb_layout(
                src, rng,
                0.002 + 0.028 * float(rng.random()) * scale,
                0.020 + 0.110 * float(rng.random()),
                rotate_prob=(0.075 if rng.random() < 0.35 else 0.0),
            )
        elif mode < 0.51:
            seed = macro_grid_seed(n, target * 1.005, rng)
        elif mode < 0.64:
            seed = structured_seed(n, target * 1.010, rng)
        elif mode < 0.75:
            seed = diamond_core_seed(n, target * 1.005, rng)
        elif mode < 0.82:
            seed = patch_swap_seed(best, rng, target=target)
        elif mode < 0.92:
            try:
                lseeds = layer_reinsert_seeds(
                    n, best, best_side, rng,
                    min(deadline, time.time() + 0.18),
                    max_seeds=1,
                )
                seed = lseeds[0] if lseeds else patch_swap_seed(best, rng, target=target)
            except Exception:
                seed = patch_swap_seed(best, rng, target=target)
        else:
            seed = repack_seed(best, rng)

        if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
            continue

        f, s = pairs_for(seed)
        rel, _ = relax_energy(seed, target, n, f, s, maxiter=miter)

        cand_list = []

        try:
            rep = pbd_repair(rel, target, n, f, s, rng, iters=piter)
            if rep is not None:
                cand_list.append(rep[0])
        except Exception:
            pass

        try:
            pen = 125.0 if rng.random() < 0.55 else 160.0
            out, sout, ov = direct_relax(rel, n, f, s, penalty=pen, maxiter=miter)
            if ov <= 1e-8 and out is not None:
                cand_list.append(out)
            if out is not None and n <= 620 and time.time() < deadline:
                f2, s2 = pairs_for(out)
                rep2 = pbd_repair(
                    out, target, n, f2, s2, rng,
                    iters=max(28, piter - 24),
                )
                if rep2 is not None:
                    cand_list.append(rep2[0])
        except Exception:
            pass

        improved_this = False
        for cand in cand_list:
            if cand is None:
                continue
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
            if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
                continue
            try:
                comp = projection_compact(arr)
                if layout_side(comp) < layout_side(arr) - 1e-13 and is_overlap_free(comp):
                    arr = comp
            except Exception:
                pass
            if not is_overlap_free(arr):
                continue
            cs = layout_side(arr)
            if cs < best_side - 1e-12:
                res = certify(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best, best_side = res[0], res[1]
                    remember(n, best)
                    pool.append(best.copy())
                    improved_this = True
            if cs < best_side * 1.10:
                pool.append(center_layout(arr))

        if len(pool) > 12:
            pool.sort(key=lambda a: layout_side(a))
            pool = pool[:12]

        if improved_this:
            fails = 0
            if n <= 380 and time.time() < deadline - 0.04:
                try:
                    rot = best_global_rotation(best, coarse=44, fine=11)
                    if layout_side(rot) < best_side - 1e-12:
                        res = certify(n, rot)
                        if res is not None and res[1] < best_side - 1e-12:
                            best, best_side = res[0], res[1]
                            remember(n, best)
                            pool.append(best.copy())
                except Exception:
                    pass
        else:
            fails += 1

        if fails > 75 and rem < 0.55:
            break

    return best, best_side


def light_refine(n, layout, side, rng, deadline, max_trials=6):
    best = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    best_side = float(side)
    if n <= 1 or len(best) != n:
        return best, best_side
    try:
        comp = projection_compact(best)
        if layout_side(comp) < best_side - 1e-12 and is_overlap_free(comp):
            best = comp
            best_side = layout_side(comp)
    except Exception:
        pass
    trials = 0
    while trials < max_trials and time.time() < deadline and time_left() > 0.55:
        trials += 1
        try:
            f, s = neighbor_pairs(best, radius=OPT_RADIUS, max_pairs=45000)
        except Exception:
            break
        before = best_side
        for shrink in (0.0015, 0.0035, 0.007, 0.013):
            if time.time() >= deadline or time_left() < 0.50:
                break
            target = best_side * (1.0 - shrink)
            try:
                rep = pbd_repair(
                    best, target, n, f, s, rng,
                    iters=64 if n <= 1100 else 44,
                    damp=0.70,
                    shake=0.002,
                )
            except Exception:
                rep = None
            if rep is None:
                continue
            try:
                cand = projection_compact(rep[0])
                if layout_side(cand) < layout_side(rep[0]) - 1e-13 and is_overlap_free(cand):
                    rep = (cand, layout_side(cand))
            except Exception:
                pass
            res = certify(n, rep[0])
            if res is not None and res[1] < best_side - 1e-12:
                best, best_side = res[0], res[1]
                remember(n, best)
                try:
                    f, s = neighbor_pairs(best, radius=OPT_RADIUS, max_pairs=45000)
                except Exception:
                    pass
        if best_side >= before - 1e-12:
            if time_left() > 0.65:
                try:
                    ang = float(rng.normal(0.0, 0.012))
                    seed = rotate_layout(best, ang)
                    f, s = neighbor_pairs(seed, radius=OPT_RADIUS, max_pairs=45000)
                    target = best_side * 0.998
                    rep = pbd_repair(seed, target, n, f, s, rng, iters=52, damp=0.70)
                    if rep is not None:
                        res = certify(n, rep[0])
                        if res is not None and res[1] < best_side - 1e-12:
                            best, best_side = res[0], res[1]
                            remember(n, best)
                except Exception:
                    pass
    return best, best_side


def final_polish(n, layout, side, rng, deadline):
    best = center_layout(np.asarray(layout, dtype=float))
    best_side = float(side)
    if n <= 1:
        return best, best_side
    try:
        comp = projection_compact(best)
        if layout_side(comp) < best_side - 1e-12 and is_overlap_free(comp):
            best = comp
            best_side = layout_side(comp)
    except Exception:
        pass
    f, s = pairs_for(best)
    delta = 0.0015
    fails = 0
    it = 0
    while time.time() < deadline and time_left() > 0.38 and it < 170:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False

        try:
            rep = pbd_repair(
                best, target, n, f, s, rng,
                iters=125 if n <= 220 else 72 if n <= 700 else 42,
            )
            if rep is not None:
                cand = center_layout(rep[0])
                try:
                    comp = projection_compact(cand)
                    if layout_side(comp) < layout_side(cand) - 1e-13 and is_overlap_free(comp):
                        cand = comp
                except Exception:
                    pass
                if is_overlap_free(cand):
                    cs = layout_side(cand)
                    if cs < best_side - 1e-13:
                        res = certify(n, cand)
                        if res is not None and res[1] < best_side - 1e-13:
                            best, best_side = res[0], res[1]
                            remember(n, best)
                            f, s = pairs_for(best)
                            improved = True
        except Exception:
            pass

        if not improved:
            try:
                out, sout, ov = direct_relax(
                    best, n, f, s, penalty=125.0,
                    maxiter=100 if n <= 220 else 60 if n <= 700 else 36,
                )
                if ov <= 1e-8 and is_overlap_free(out):
                    try:
                        comp = projection_compact(out)
                        if layout_side(comp) < layout_side(out) - 1e-13 and is_overlap_free(comp):
                            out = comp
                    except Exception:
                        pass
                    cs = layout_side(out)
                    if cs < best_side - 1e-13:
                        res = certify(n, center_layout(out))
                        if res is not None and res[1] < best_side - 1e-13:
                            best, best_side = res[0], res[1]
                            remember(n, best)
                            f, s = pairs_for(best)
                            improved = True
            except Exception:
                pass

        if not improved and it <= 120:
            try:
                mode = it % 8
                if mode == 0:
                    seed = perturb_layout(best, rng, 0.004 + 0.012 / math.sqrt(n), 0.035)
                elif mode == 1:
                    seed = rotate_layout(best, float(rng.normal(0.0, 0.04)))
                elif mode == 2:
                    seed = perturb_layout(best, rng, 0.012, 0.075, rotate_prob=0.08)
                elif mode == 3:
                    seed = macro_grid_seed(n, max(target, 0.5), rng)
                elif mode == 4:
                    seed = patch_swap_seed(best, rng, target=max(target, 0.5))
                elif mode == 5:
                    seed = diamond_core_seed(n, max(target, 0.5), rng)
                elif mode == 6:
                    seed = repack_seed(best, rng)
                else:
                    if n <= 260 and time_left() > 0.55:
                        try:
                            lseeds = layer_reinsert_seeds(
                                n, best, best_side, rng,
                                min(deadline, time.time() + 0.16),
                                max_seeds=1,
                            )
                            seed = lseeds[0] if lseeds else random_box_layout(n, max(target, 0.5), rng, 0.7)
                        except Exception:
                            seed = random_box_layout(n, max(target, 0.5), rng, 0.7)
                    else:
                        seed = random_box_layout(n, max(target, 0.5), rng, 0.7)

                fs, ss = pairs_for(seed)
                rel, _ = relax_energy(seed, max(target, 0.25), n, fs, ss, maxiter=95)
                rep = pbd_repair(
                    rel, target, n, fs, ss, rng,
                    iters=112 if n <= 220 else 62 if n <= 700 else 38,
                )
                if rep is not None:
                    cand = center_layout(rep[0])
                    try:
                        comp = projection_compact(cand)
                        if layout_side(comp) < layout_side(cand) - 1e-13 and is_overlap_free(comp):
                            cand = comp
                    except Exception:
                        pass
                    if is_overlap_free(cand):
                        cs = layout_side(cand)
                        if cs < best_side - 1e-13:
                            res = certify(n, cand)
                            if res is not None and res[1] < best_side - 1e-13:
                                best, best_side = res[0], res[1]
                                remember(n, best)
                                f, s = pairs_for(best)
                                improved = True
            except Exception:
                pass

        if improved:
            fails = 0
            delta = min(0.045, delta * 1.45)
        else:
            fails += 1
            delta *= 0.82
            if delta < 2e-6:
                delta = 0.0015
            if fails > 32:
                break
    return best, best_side


def main():
    global LOADED_INC, EXTRA_BLOCKS_ARR

    puzzles = json.loads((ROOT / "puzzles.json").read_text())
    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None

    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}

    LOADED_INC = {}
    for kk, val in cached.items():
        try:
            m = int(kk)
            arr = center_layout(wrap_angles(np.asarray(val, dtype=float)))
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
            LOADED_INC[m] = arr

    EXTRA_BLOCKS_ARR = {}
    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                for kk, val in extra.items():
                    try:
                        m = int(kk)
                        arr = center_layout(wrap_angles(np.asarray(val, dtype=float)))
                    except Exception:
                        continue
                    if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                        EXTRA_BLOCKS_ARR[m] = arr
        except Exception:
            pass

    rng = np.random.default_rng()

    def write_output(key, layout):
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        merged = dict(cached)
        merged[key] = arr.tolist()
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
        out[key] = merged[key]
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if requested is None:
        out = {}
        for n in puzzles:
            key = str(n)
            layout = cached.get(key)
            ok = False
            if layout is not None:
                try:
                    er = evaluate_layout(int(n), layout)
                    ok = bool(er.valid)
                except Exception:
                    ok = False
            if not ok:
                layout = grid_layout(int(n)).tolist()
            out[key] = center_layout(np.asarray(layout, dtype=float)).tolist()
        merged = dict(cached)
        merged.update(out)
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

    base_layout = None
    base_side = float("inf")
    base_result = None

    layout = cached.get(key)
    if layout is not None:
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
            if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
                er = evaluate_layout(n, arr.tolist())
                if er.valid:
                    base_layout, base_side, base_result = arr, float(er.side_length), er
        except Exception:
            base_layout = None

    if base_layout is None:
        g = center_layout(grid_layout(n))
        try:
            er = evaluate_layout(n, g.tolist())
            if er.valid:
                base_layout, base_side, base_result = g, float(er.side_length), er
            else:
                base_layout, base_side = g, layout_side(g)
        except Exception:
            base_layout, base_side = g, layout_side(g)

    if n <= 1:
        write_output(key, base_layout if len(base_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify(n, g)
        if res is not None and res[1] <= base_side + 1e-9:
            write_output(key, res[0])
        else:
            write_output(key, base_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.55
    best_layout = center_layout(np.asarray(base_layout, dtype=float))
    best_side = float(base_side)
    best_result = base_result
    remember(n, best_layout)

    def adopt(cand, margin=1e-12):
        nonlocal best_layout, best_side, best_result
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
            return False
        try:
            comp = projection_compact(arr)
            if layout_side(comp) < layout_side(arr) - 1e-13 and is_overlap_free(comp):
                arr = comp
        except Exception:
            pass
        if layout_side(arr) >= best_side - margin:
            return False
        res = certify(n, arr)
        if res is None or res[1] >= best_side - margin:
            return False
        best_layout, best_side, best_result = res[0], res[1], res[2]
        remember(n, best_layout)
        return True

    try:
        comp = projection_compact(best_layout)
        if layout_side(comp) < best_side - 1e-12:
            adopt(comp)
    except Exception:
        pass

    try:
        if time_left() > 0.95:
            rot = best_global_rotation(best_layout, coarse=96, fine=28)
            adopt(rot)
    except Exception:
        pass

    if n >= 6 and n <= 1400 and time_left() > 1.05:
        try:
            if n <= 400:
                seed_budget = 24
            elif n <= 800:
                seed_budget = 14
            else:
                seed_budget = 7
            seeds = build_composition_seeds(
                n, rng,
                min(deadline, START_TIME + 1.65),
                budget=seed_budget,
            )
            clean = []
            for s in seeds:
                try:
                    arr = np.asarray(s, dtype=float)
                except Exception:
                    continue
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
                    clean.append(center_layout(arr))
            clean.sort(key=layout_side)
            for idx, seed in enumerate(clean[:28]):
                if time_left() < 0.70:
                    break
                if layout_side(seed) >= best_side - 1e-9:
                    continue
                if idx < 3 and time_left() > 1.0:
                    try:
                        rot = best_global_rotation(seed, coarse=48, fine=12)
                        if layout_side(rot) < layout_side(seed) - 1e-12:
                            seed = rot
                    except Exception:
                        pass
                adopt(seed)
        except Exception:
            pass

    try:
        pdead = min(deadline - 0.55, time.time() + 0.70)
        if time_left() > 0.95 and time.time() < pdead:
            pseeds = pocket_insertion_seeds(n, rng, pdead, max_seeds=3)
            for s in sorted(pseeds, key=layout_side):
                if layout_side(s) >= best_side - 1e-12:
                    continue
                adopt(s)
                if time_left() < 0.80:
                    break
    except Exception:
        pass

    try:
        ldead = min(deadline - 0.55, time.time() + (1.15 if n <= 180 else 0.80))
        if time_left() > 1.00 and time.time() < ldead:
            lseeds = layer_reinsert_seeds(
                n, best_layout, best_side, rng, ldead,
                max_seeds=(6 if n <= 180 else 4),
            )
            for s in sorted(lseeds, key=layout_side):
                if layout_side(s) >= best_side - 1e-12:
                    continue
                adopt(s)
                if time_left() < 0.85:
                    break
    except Exception:
        pass

    lower = math.sqrt(float(n))
    kk = math.isqrt(max(0, n - 1))
    near_square_plus_one = (kk * kk + 1 == n)
    if (n > 4 and best_side > lower * 1.002 and time_left() > 2.20 and
            (n <= 40 or (near_square_plus_one and n <= 260))):
        try:
            aggr_budget = 1.30 if n <= 60 else 0.95
            aggr_deadline = min(deadline - 0.85, time.time() + aggr_budget)
            cand, cs = aggressive_shrink(n, best_layout, best_side, rng, aggr_deadline)
            if cs < best_side - 1e-12:
                adopt(cand)
        except Exception:
            pass

    main_end = deadline - 0.45

    if n <= LOCAL_N_MAX and time_left() > 1.05:
        try:
            local_end = min(main_end, START_TIME + 4.75)
            if time.time() < local_end:
                cand, cs = improve_local(n, best_layout, best_side, rng, local_end)
                if cs < best_side - 1e-12:
                    adopt(cand)
        except Exception:
            pass

    basin_end = min(main_end, START_TIME + 6.90)
    if time_left() > 0.85 and n <= 700:
        try:
            if time.time() < basin_end:
                cand, cs = global_basin_search(n, best_layout, best_side, rng, basin_end)
                if cs < best_side - 1e-12:
                    adopt(cand)
        except Exception:
            pass

    if n > 700 and time_left() > 0.85:
        try:
            light_end = min(main_end, START_TIME + 6.85)
            if time.time() < light_end:
                max_trials = 8 if n <= 1200 else 4
                cand, cs = light_refine(n, best_layout, best_side, rng, light_end, max_trials=max_trials)
                if cs < best_side - 1e-12:
                    adopt(cand)
        except Exception:
            pass

    polish_end = min(deadline, START_TIME + TIME_LIMIT - 0.48)
    if n <= 700 and time_left() > 0.40:
        try:
            cand, cs = final_polish(n, best_layout, best_side, rng, polish_end)
            if cs < best_side - 1e-12:
                adopt(cand)
