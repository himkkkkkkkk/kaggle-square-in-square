import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parents[1]
INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.4
START_TIME = time.time()

LOCAL_N_MAX = 360
OPT_RADIUS = 2.8

LAYOUTS = {}
SIDE_CACHE = {}
LAYOUT_CACHE = {}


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


def is_overlap_free(layout, radius=1.75, tol=1e-7):
    arr = np.asarray(layout, dtype=float)
    if len(arr) <= 1:
        return True
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(arr, f, s) <= tol)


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
    if time_left() <= 0.1:
        return None
    soft = pbd_soft(layout, target_side, n, first, second, rng,
                    iters=max(32, iters // 2))
    if soft is None:
        return None
    f2, s2 = neighbor_pairs(soft, radius=OPT_RADIUS + 0.4, max_pairs=50000)
    if len(f2) == 0 and n > 1:
        f2, s2 = np.triu_indices(n, 1)
    return pbd_repair(soft, target_side, n, f2, s2, rng,
                      iters=max(55, iters // 2))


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


def cluster_perturb(layout, rng, strength=1.0):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n <= 1:
        return arr
    k = int(rng.integers(2, max(3, n // 3) + 1))
    idx = rng.choice(n, size=min(n, k), replace=False)
    ang = float(rng.choice([-math.pi / 2.0, -math.pi / 4.0,
                            math.pi / 4.0, math.pi / 2.0]))
    ang += float(rng.normal(0.0, 0.05))
    piv = arr[idx, :2].mean(axis=0)
    c, s = math.cos(ang), math.sin(ang)
    x = arr[idx, 0] - piv[0]
    y = arr[idx, 1] - piv[1]
    arr[idx, 0] = c * x - s * y + piv[0]
    arr[idx, 1] = s * x + c * y + piv[1]
    arr[idx, 2] += ang
    arr[idx, :2] += rng.normal(0.0, 0.012 * strength, (len(idx), 2))
    arr[idx, 2] += rng.normal(0.0, 0.025 * strength, len(idx))
    return wrap_angles(center_layout(arr))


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


# ---------------------------------------------------------------------------
# New constructive primitive: corner-defect L-frame composition.
# ---------------------------------------------------------------------------

def frame_feasible(a, b, c, d, s):
    if s < 0.0:
        return None
    lower = max(a + b, a + c, a + d, b + c, b + d, c + d, a, b, c, d, s)
    start = int(math.floor(lower))
    for S_int in range(start, start + 140):
        S = float(S_int)
        if S < s - 1e-9:
            continue
        xs = [0.0, a, b, c, d, S - a - s, S - b - s, S - c - s, S - d - s, S - s]
        ys = [0.0, a, b, c, d, S - a - s, S - b - s, S - c - s, S - d - s, S - s]
        xs = [x for x in xs if x >= -1e-9 and x <= S - s + 1e-9]
        ys = [y for y in ys if y >= -1e-9 and y <= S - s + 1e-9]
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


def get_side(m):
    if m == 0:
        return 0.0
    if m in SIDE_CACHE:
        return SIDE_CACHE[m]
    if str(m) in LAYOUTS:
        arr = np.asarray(LAYOUTS[str(m)], dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
            s = layout_side(center_layout(wrap_angles(arr)))
        else:
            s = float(math.ceil(math.sqrt(m)))
    else:
        s = float(math.ceil(math.sqrt(m)))
    SIDE_CACHE[m] = s
    return s


def get_layout(m):
    if m == 0:
        return np.zeros((0, 3), dtype=float)
    if m in LAYOUT_CACHE:
        return LAYOUT_CACHE[m].copy()
    if str(m) in LAYOUTS:
        arr = np.asarray(LAYOUTS[str(m)], dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
            arr = center_layout(wrap_angles(arr))
        else:
            arr = grid_layout(m)
    else:
        arr = grid_layout(m)
    LAYOUT_CACHE[m] = arr.copy()
    return arr


def rect_grid(cols, rows, x0, y0):
    if cols <= 0 or rows <= 0:
        return np.zeros((0, 3), dtype=float)
    gx, gy = np.meshgrid(
        np.arange(cols, dtype=float),
        np.arange(rows, dtype=float),
        indexing="ij",
    )
    arr = np.empty((cols * rows, 3), dtype=float)
    arr[:, 0] = x0 + gx.ravel() + 0.5
    arr[:, 1] = y0 + gy.ravel() + 0.5
    arr[:, 2] = 0.0
    return arr


def corner_patch_candidates(n, rng, deadline, max_candidates=30):
    root = math.isqrt(n)
    if root <= 1:
        return []
    desc = []
    low_k = max(2, root - 4)
    for k in range(root, low_k - 1, -1):
        if k * k > n:
            continue
        r = n - k * k
        if r < 0:
            continue
        tmax = min(k - 1, 16)
        for t in range(1, tmax + 1):
            if time_left() < 0.16 or time.time() > deadline:
                break
            m = t * t + r
            if m <= 0 or m > n:
                continue
            s = get_side(m)
            if s < t - 1e-9:
                continue
            S = max(float(k), float(s + k - t))
            desc.append((S, k, t, m))
    desc.sort(key=lambda z: z[0])
    out = []
    seen = set()
    for S, k, t, m in desc:
        key = (k, t)
        if key in seen:
            continue
        seen.add(key)
        out.append((S, k, t, m))
        if len(out) >= max_candidates:
            break
    return out


def build_corner_patch(n, k, t):
    if k <= 1 or t <= 0 or t >= k:
        return None
    r = n - k * k
    if r < 0:
        return None
    m = t * t + r
    if m <= 0 or m > n:
        return None
    patch = get_layout(m).copy()
    if len(patch) != m:
        return None
    pminx, pmaxx, pminy, pmaxy = bounds(patch)
    patch[:, 0] -= pminx
    patch[:, 1] -= pminy
    s = max(pmaxx - pminx, pmaxy - pminy)
    if s < t - 1e-9:
        return None
    right = rect_grid(k - t, k, s, 0.0)
    top = rect_grid(t, k - t, 0.0, s)
    parts = [patch, right, top]
    arr = np.vstack([p for p in parts if len(p) > 0])
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return wrap_angles(center_layout(arr))


def five_block_candidates(n, rng, deadline, max_candidates=80):
    candidates = []

    def eval_part(m1, m2, m3, m4, m5):
        if m1 + m2 + m3 + m4 + m5 != n:
            return
        if any(m < 0 for m in (m1, m2, m3, m4, m5)):
            return
        s1 = get_side(m1)
        s2 = get_side(m2)
        s3 = get_side(m3)
        s4 = get_side(m4)
        s5 = get_side(m5)
        res = frame_feasible(s1, s2, s3, s4, s5)
        if res is not None:
            S, x, y = res
            candidates.append((S, m1, m2, m3, m4, m5, x, y))

    for k in range(1, n // 4 + 1):
        if time_left() < 0.3 or time.time() > deadline:
            break
        m5 = n - 4 * k
        if m5 < 0:
            continue
        eval_part(k, k, k, k, m5)

    for m1 in range(1, n):
        if time_left() < 0.3 or time.time() > deadline:
            break
        eval_part(m1, 0, 0, 0, n - m1)

    for _ in range(1200):
        if time_left() < 0.3 or time.time() > deadline:
            break
        m1 = int(rng.integers(0, n + 1))
        m2 = int(rng.integers(0, n + 1 - m1))
        m5 = n - m1 - m2
        if m5 < 0:
            continue
        eval_part(m1, m2, 0, 0, m5)
        eval_part(0, m1, m2, 0, m5)
        eval_part(m1, 0, m2, 0, m5)

    for _ in range(1200):
        if time_left() < 0.3 or time.time() > deadline:
            break
        m1 = int(rng.integers(0, n + 1))
        m2 = int(rng.integers(0, n + 1 - m1))
        m3 = int(rng.integers(0, n + 1 - m1 - m2))
        m5 = n - m1 - m2 - m3
        if m5 < 0:
            continue
        eval_part(m1, m2, m3, 0, m5)
        eval_part(m1, m2, 0, m3, m5)

    for _ in range(2400):
        if time_left() < 0.3 or time.time() > deadline:
            break
        cuts = sorted(int(x) for x in rng.integers(0, n + 1, 4))
        m1 = cuts[0]
        m2 = cuts[1] - cuts[0]
        m3 = cuts[2] - cuts[1]
        m4 = cuts[3] - cuts[2]
        m5 = n - cuts[3]
        if m5 < 0:
            continue
        eval_part(m1, m2, m3, m4, m5)

    candidates.sort(key=lambda t: t[0])
    uniq = []
    seen = set()
    for S, m1, m2, m3, m4, m5, x, y in candidates:
        key = (round(S, 8), m1, m2, m3, m4, m5)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((S, m1, m2, m3, m4, m5, x, y))
        if len(uniq) >= max_candidates:
            break
    return uniq


def build_five_block(n, m1, m2, m3, m4, m5, x, y, S):
    parts = []
    for i, m in enumerate((m1, m2, m3, m4)):
        if m == 0:
            continue
        arr = get_layout(m).copy()
        s = layout_side(arr)
        if i == 0:
            x0, y0 = 0.0, 0.0
        elif i == 1:
            x0, y0 = S - s, 0.0
        elif i == 2:
            x0, y0 = 0.0, S - s
        else:
            x0, y0 = S - s, S - s
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x0 - minx
        arr[:, 1] += y0 - miny
        parts.append(arr)
    if m5 > 0:
        arr = get_layout(m5).copy()
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x - minx
        arr[:, 1] += y - miny
        parts.append(arr)
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n:
        return None
    return wrap_angles(center_layout(arr))


def shrink_search(n, layout, side, rng, deadline, attempts=400):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    delta = 0.004
    fails = 0
    for _ in range(attempts):
        if time_left() < 0.35 or time.time() > deadline:
            break
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 100))
        cand = None
        try:
            if move < 40:
                start = scale_for_target(best_layout, target, int(rng.integers(0, 3)), rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=50000)
                if len(f2) == 0 and n > 1:
                    f2, s2 = np.triu_indices(n, 1)
                out = repair_chain(start, target, n, f2, s2, rng,
                                   iters=140 if n < 300 else 80)
                if out is not None:
                    cand = out[0]
            elif move < 70:
                start = cluster_perturb(best_layout, rng, 1.0)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.6, max_pairs=50000)
                if len(f2) == 0 and n > 1:
                    f2, s2 = np.triu_indices(n, 1)
                out = repair_chain(start, target, n, f2, s2, rng,
                                   iters=120 if n < 300 else 70)
                if out is not None:
                    cand = out[0]
            else:
                out = repair_chain(best_layout, target, n, first, second, rng,
                                   iters=130 if n < 300 else 75)
                if out is not None:
                    cand = out[0]
            if cand is not None:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=50000)
                    fails = 0
                    delta = min(0.05, delta * 1.5)
                    continue
        except Exception:
            pass
        fails += 1
        delta *= 0.85
        if delta < 2e-5:
            delta = 0.004
        if fails > 45:
            break
    try:
        rot = best_global_rotation(best_layout, coarse=96, fine=30)
        res = certify_candidate(n, rot)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
    except Exception:
        pass
    return best_layout, best_side


def main():
    global LAYOUTS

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

    LAYOUTS = {str(k): v for k, v in cached.items() if isinstance(v, list)}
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
            LAYOUTS.keys(),
            key=lambda x: int(x) if str(x).isdigit() else 0,
        )
        for nn in keys:
            key_str = str(nn)
            arr = None
            if key_str in LAYOUTS:
                res = certify_candidate(int(nn), LAYOUTS[key_str])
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
    if key in LAYOUTS:
        res = certify_candidate(n, LAYOUTS[key])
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

    deadline = START_TIME + TIME_LIMIT - 0.6

    def accept(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    # --- New structural search: corner-defect L-frame compositions ---
    try:
        patch_candidates = corner_patch_candidates(n, rng, deadline, max_candidates=30)
        for _, k, t, _ in patch_candidates[:24]:
            if time_left() < 0.45 or time.time() > deadline:
                break
            arr = build_corner_patch(n, k, t)
            if arr is not None:
                accept(arr)
    except Exception:
        pass

    # --- Five-block corner compositions ---
    try:
        fc = five_block_candidates(n, rng, deadline, max_candidates=80)
        for S, m1, m2, m3, m4, m5, x, y in fc[:40]:
            if time_left() < 0.5 or time.time() > deadline:
                break
            arr = build_five_block(n, m1, m2, m3, m4, m5, x, y, S)
            if arr is not None:
                if time_left() > 0.8:
                    try:
                        rot = best_global_rotation(arr, coarse=32, fine=10)
                        if layout_side(rot) < layout_side(arr):
                            arr = rot
                    except Exception:
                        pass
                accept(arr)
    except Exception:
        pass

    # --- Diverse random starts ---
    try:
        for _ in range(12):
            if time_left() < 0.5 or time.time() > deadline:
                break
            arr = grid_layout(n).copy()
            w = math.isqrt(n - 1) + 1
            target = best_side * rng.uniform(0.9, 1.05)
            scale = target / w if w > 0 else 1.0
            arr[:, :2] *= scale
            mask = rng.random(n) < 0.5
            if np.any(mask):
                arr[mask, 2] = rng.choice(
                    [0.0, math.pi / 4.0, -math.pi / 4.0,
                     math.pi / 2.0, -math.pi / 2.0],
                    size=int(np.sum(mask)),
                )
            arr[:, 2] += rng.normal(0.0, 0.05, n)
            arr = wrap_angles(center_layout(arr))
            accept(arr)
    except Exception:
        pass

    # --- Shrink / repair ---
    if time_left() > 0.8:
        try:
            sl, ss = shrink_search(n, best_layout, best_side, rng,
                                   deadline, attempts=400)
            if ss < best_side - 1e-12:
                accept(sl)
        except Exception:
            pass

    # --- Final global rotation ---
    try:
        if time_left() > 0.3:
            rot = best_global_rotation(best_layout, coarse=80, fine=24)
            res = certify_candidate(n, rot)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
    except Exception:
        pass

    write_output(key, best_layout)


if __name__ == "__main__":
    main()
