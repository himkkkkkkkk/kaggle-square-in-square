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

LOCAL_N_MAX = 420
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


def _node_violation(i, angle, arr, neigh):
    if len(neigh) == 0:
        return 0.0
    ci = math.cos(angle)
    si = math.sin(angle)
    th = arr[neigh, 2]
    cj = np.cos(th)
    sj = np.sin(th)
    ui = np.array([ci, si], dtype=float)
    vi = np.array([-si, ci], dtype=float)
    uj = np.stack((cj, sj), axis=1)
    vj = np.stack((-sj, cj), axis=1)
    m = len(neigh)
    axes = np.empty((m, 4, 2), dtype=float)
    axes[:, 0, :] = ui
    axes[:, 1, :] = vi
    axes[:, 2, :] = uj
    axes[:, 3, :] = vj
    dot_ui = np.sum(axes * ui, axis=2)
    dot_vi = np.sum(axes * vi, axis=2)
    hi = 0.5 * (np.abs(dot_ui) + np.abs(dot_vi))
    dot_uj = np.sum(axes * uj[:, None, :], axis=2)
    dot_vj = np.sum(axes * vj[:, None, :], axis=2)
    hj = 0.5 * (np.abs(dot_uj) + np.abs(dot_vj))
    delta = arr[i, :2] - arr[neigh, :2]
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    sep = hi + hj - np.abs(dot_d)
    ov = np.min(sep, axis=1)
    viol = np.maximum(ov, 0.0)
    return float(np.sum(viol * viol))


def angle_polish(layout, first, second, rng, sweeps=1, max_nodes=200):
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(arr)
    if n <= 1 or n > max_nodes or len(first) == 0:
        return arr
    adj = [[] for _ in range(n)]
    for a, b in zip(first, second):
        ia = int(a)
        ib = int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)
    adj = [np.asarray(x, dtype=int) for x in adj]
    for _ in range(int(sweeps)):
        order = rng.permutation(n)
        for ii in order:
            i = int(ii)
            neigh = adj[i]
            if len(neigh) == 0:
                continue
            cur = float(arr[i, 2])
            cur_score = _node_violation(i, cur, arr, neigh)
            if cur_score < 1e-16:
                continue
            offs = np.array([-0.20, -0.12, -0.06, -0.03, 0.03, 0.06, 0.12, 0.20])
            cand = np.concatenate((
                [cur],
                cur + offs,
                [0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0],
            ))
            best_ang = cur
            best_score = cur_score
            for aa in cand:
                sc = _node_violation(i, float(aa), arr, neigh)
                if sc < best_score - 1e-13:
                    best_score = sc
                    best_ang = float(aa)
            if best_ang != cur:
                arr[i, 2] = best_ang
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


def frame_point(S, a, b, c, d, s):
    if S < -1e-9:
        return None
    if S + 1e-9 < max(a, b, c, d, s):
        return None
    if a + b > S + 1e-9 or a + c > S + 1e-9 or a + d > S + 1e-9:
        return None
    if b + c > S + 1e-9 or b + d > S + 1e-9 or c + d > S + 1e-9:
        return None
    maxm = S - s
    if maxm < -1e-9:
        return None
    maxm = max(0.0, maxm)
    raw_x = [0.0, maxm]
    raw_y = [0.0, maxm]
    for v in (a, S - b - s, c, S - d - s):
        if -1e-9 <= v <= maxm + 1e-9:
            raw_x.append(min(max(v, 0.0), maxm))
            raw_y.append(min(max(v, 0.0), maxm))
    xs = sorted(set(round(v, 12) for v in raw_x))
    ys = sorted(set(round(v, 12) for v in raw_y))
    xs = xs + [0.5 * (xs[i] + xs[i + 1]) for i in range(len(xs) - 1)]
    ys = ys + [0.5 * (ys[i] + ys[i + 1]) for i in range(len(ys) - 1)]
    for x in xs:
        for y in ys:
            if x < a - 1e-10 and y < a - 1e-10:
                continue
            if x > S - b - s + 1e-10 and y < b - 1e-10:
                continue
            if x < c - 1e-10 and y > S - c - s + 1e-10:
                continue
            if x > S - d - s + 1e-10 and y > S - d - s + 1e-10:
                continue
            return S, float(x), float(y)
    return None


def minimal_frame(a, b, c, d, s):
    lower = max(a + b, a + c, a + d, b + c, b + d, c + d,
                a, b, c, d, s, 0.0)
    hi = lower + max(1.0, a + b + c + d + s)
    ok = frame_point(hi, a, b, c, d, s)
    for _ in range(40):
        if ok is not None:
            break
        hi = hi * 1.5 + 1.0
        ok = frame_point(hi, a, b, c, d, s)
    if ok is None:
        return None
    lo = lower
    best = None
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        p = frame_point(mid, a, b, c, d, s)
        if p is not None:
            hi = mid
            best = p
        else:
            lo = mid
    p = frame_point(hi, a, b, c, d, s)
    if p is not None:
        return hi, p[1], p[2]
    return best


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


def composition_candidates(n, best_side, rng, max_out=10):
    parts = []

    def add(m1, m2, m3, m4, m5):
        if m1 + m2 + m3 + m4 + m5 != n:
            return
        if m1 < 0 or m2 < 0 or m3 < 0 or m4 < 0 or m5 < 0:
            return
        s1 = get_side(m1)
        s2 = get_side(m2)
        s3 = get_side(m3)
        s4 = get_side(m4)
        s5 = get_side(m5)
        lower = max(s1 + s2, s1 + s3, s1 + s4, s2 + s3, s2 + s4,
                    s3 + s4, s1, s2, s3, s4, s5)
        if lower > best_side * 1.16 and lower > 1.0:
            return
        res = minimal_frame(s1, s2, s3, s4, s5)
        if res is None:
            return
        S, x, y = res
        if S <= best_side * 1.18:
            parts.append((S, m1, m2, m3, m4, m5, x, y))

    maxk = n // 4
    limit = min(maxk, 90)
    for k in range(1, limit + 1):
        if time_left() < 0.9:
            break
        add(k, k, k, k, n - 4 * k)
        add(k, k, k, 0, n - 3 * k)
        add(k, k, 0, 0, n - 2 * k)
        add(k, 0, 0, 0, n - k)
    for _ in range(180):
        if time_left() < 0.9:
            break
        cuts = sorted(int(x) for x in rng.integers(0, n + 1, 4))
        m1 = cuts[0]
        m2 = cuts[1] - cuts[0]
        m3 = cuts[2] - cuts[1]
        m4 = cuts[3] - cuts[2]
        m5 = n - cuts[3]
        if m5 < 0:
            continue
        add(m1, m2, m3, m4, m5)
        add(m1, m2, 0, m3, m5)
        add(0, m1, m2, m3, m5)
    parts.sort(key=lambda t: t[0])
    uniq = []
    seen = set()
    for S, m1, m2, m3, m4, m5, x, y in parts:
        key = (round(S, 8), m1, m2, m3, m4, m5)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((S, m1, m2, m3, m4, m5, x, y))
        if len(uniq) >= max_out:
            break
    out = []
    for S, m1, m2, m3, m4, m5, x, y in uniq:
        if time_left() < 0.6:
            break
        arr = build_five_block(n, m1, m2, m3, m4, m5, x, y, S)
        if arr is not None:
            out.append((layout_side(arr), arr))
    return out


def collect_subset_candidates(n, cached, best_side, rng):
    items = []
    for key, val in cached.items():
        try:
            m = int(key)
        except Exception:
            continue
        if m <= n:
            continue
        r = m - n
        if r < 1 or r > 12:
            continue
        try:
            arr = np.asarray(val, dtype=float)
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
            continue
        s = layout_side(arr)
        if s > best_side * 1.11:
            continue
        items.append((s, m, arr))
    items.sort(key=lambda t: (t[1] - n, t[0]))
    out = []
    for s0, m, arr in items[:20]:
        if time_left() < 0.7:
            break
        r = m - n
        trials = 3 if r <= 3 else 2
        for trial in range(trials):
            active = np.ones(m, dtype=bool)
            for step in range(r):
                curr = arr[active]
                if len(curr) == 0:
                    break
                minx, maxx, miny, maxy = bounds(curr)
                h = 0.5 * (np.abs(np.cos(curr[:, 2])) + np.abs(np.sin(curr[:, 2])))
                all_idx = np.where(active)[0]
                if len(all_idx) == 0:
                    break
                if len(all_idx) > 90:
                    score = np.maximum.reduce([
                        (curr[:, 0] + h) - maxx,
                        minx - (curr[:, 0] - h),
                        (curr[:, 1] + h) - maxy,
                        miny - (curr[:, 1] - h),
                    ])
                    order = np.argsort(score)[::-1][:35]
                    cand_idx = all_idx[order]
                else:
                    cand_idx = all_idx
                    if trial > 0 and len(cand_idx) > 12:
                        cand_idx = rng.choice(cand_idx, size=12, replace=False)
                best_remove = None
                best_ss = float("inf")
                for idx in cand_idx:
                    mask = active.copy()
                    mask[int(idx)] = False
                    ss = layout_side(arr[mask])
                    if ss < best_ss:
                        best_ss = ss
                        best_remove = int(idx)
                if best_remove is None:
                    break
                active[best_remove] = False
            sub = center_layout(wrap_angles(arr[active].copy()))
            if len(sub) == n and is_overlap_free(sub):
                out.append((layout_side(sub), sub))
        if len(out) >= 14:
            break
    out.sort(key=lambda t: t[0])
    res = []
    seen = set()
    for s, arr in out:
        key = round(s, 9)
        if key in seen:
            continue
        seen.add(key)
        res.append((s, arr))
        if len(res) >= 8:
            break
    return res


def augment_source(n, base, rng):
    b = center_layout(np.asarray(base, dtype=float)).copy()
    m = len(b)
    d = n - m
    if d <= 0:
        return b
    side = layout_side(b)
    target = max(side, side * math.sqrt(float(n) / max(1.0, float(m))))
    half = 0.5 * target
    new = []
    for _ in range(d):
        ang = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0,
                                0.0, rng.uniform(-math.pi / 4.0, math.pi / 4.0)]))
        h = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
        lim = max(0.0, half - h)
        x = float(rng.uniform(-lim, lim))
        y = float(rng.uniform(-lim, lim))
        new.append([x, y, ang])
    arr = np.vstack([b, np.asarray(new, dtype=float)])
    return wrap_angles(center_layout(arr))


def random_grid_start(n, side, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    base = max(1, int(math.isqrt(n)))
    w = int(rng.integers(max(1, base - 2), base + 4))
    w = max(1, w)
    h = int(math.ceil(float(n) / float(w)))
    arr = []
    for i in range(n):
        row = i // w
        col = i % w
        ang = 0.0
        if rng.random() < 0.45:
            ang = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
        arr.append([col + 0.5, row + 0.5, ang])
    arr = np.asarray(arr, dtype=float)
    span = float(max(w, h))
    scale = (side * 0.98) / max(1e-9, span)
    arr[:, 0] *= scale
    arr[:, 1] *= scale
    arr[:, :2] += rng.normal(0.0, 0.01 * scale, (n, 2))
    arr[:, 2] += rng.normal(0.0, 0.035, n)
    return wrap_angles(center_layout(arr))


def shrink_from(n, layout, side, rng, phase_deadline, attempts, global_best_side):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=50000)
    delta = 0.005
    fails = 0
    for it in range(int(attempts)):
        if time_left() < 0.35 or time.time() > phase_deadline:
            break
        base_target = min(best_side, global_best_side) if global_best_side is not None else best_side
        target = base_target * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 100))
        try:
            if move < 45:
                start = scale_for_target(best_layout, target, int(rng.integers(0, 4)), rng)
            elif move < 75:
                start = cluster_perturb(best_layout, rng, float(rng.uniform(0.7, 1.3)))
            else:
                start = best_layout.copy()
                start[:, :2] += rng.normal(0.0, 0.004, (n, 2))
                start[:, 2] += rng.normal(0.0, 0.02, n)
                start = wrap_angles(center_layout(start))
            f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=50000)
            if len(f2) == 0 and n > 1:
                f2, s2 = np.triu_indices(n, 1)
            out = repair_chain(start, target, n, f2, s2, rng,
                               iters=140 if n < 300 else 80)
            if out is not None:
                cand, cside = out
                if n <= 170 and (it % 3 == 0 or rng.random() < 0.2):
                    f3, s3 = neighbor_pairs(cand, radius=OPT_RADIUS + 0.8, max_pairs=60000)
                    if len(f3) == 0 and n > 1:
                        f3, s3 = np.triu_indices(n, 1)
                    pol = angle_polish(cand, f3, s3, rng, sweeps=1, max_nodes=170)
                    out2 = pbd_repair(pol, target, n, f3, s3, rng, iters=70)
                    if out2 is not None and out2[1] <= cside + 1e-8:
                        cand, cside = out2
                if cside < best_side - 1e-12:
                    best_layout, best_side = cand, float(cside)
                    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=50000)
                    fails = 0
                    delta = min(0.06, delta * 1.55)
                    if n <= 120 and time_left() > 0.5:
                        f3, s3 = neighbor_pairs(best_layout, radius=OPT_RADIUS + 0.8, max_pairs=60000)
                        if len(f3):
                            pol = angle_polish(best_layout, f3, s3, rng, sweeps=2, max_nodes=120)
                            out3 = pbd_repair(pol, best_side * (1.0 - 1e-6), n, f3, s3, rng, iters=80)
                            if out3 is not None and out3[1] < best_side - 1e-12:
                                best_layout, best_side = out3[0], float(out3[1])
                                first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=50000)
                    continue
        except Exception:
            pass
        fails += 1
        delta *= 0.88
        if delta < 1e-5:
            delta = 0.004
        if fails > max(22, int(attempts) // 5):
            break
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
    SIDE_CACHE.clear()
    LAYOUT_CACHE.clear()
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

    deadline = START_TIME + TIME_LIMIT - 0.55

    def accept(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    seeds = [(best_side, best_layout.copy())]

    try:
        subset_cands = collect_subset_candidates(n, cached, best_side, rng)
        for s, arr in subset_cands:
            if time_left() < 0.6 or time.time() > deadline:
                break
            if s < best_side - 1e-12:
                accept(arr)
            if s < best_side * 1.06 and is_overlap_free(arr):
                seeds.append((s, arr))
    except Exception:
        pass

    try:
        if time_left() > 1.2:
            comps = composition_candidates(n, best_side, rng, max_out=10)
            for s, arr in comps:
                if time_left() < 0.6 or time.time() > deadline:
                    break
                if time_left() > 0.9:
                    try:
                        rot = best_global_rotation(arr, coarse=32, fine=10)
                        if layout_side(rot) < layout_side(arr):
                            arr = rot
                            s = layout_side(arr)
                    except Exception:
                        pass
                if s < best_side - 1e-12:
                    accept(arr)
                if s < best_side * 1.07 and is_overlap_free(arr):
                    seeds.append((s, arr))
    except Exception:
        pass

    try:
        near = []
        for kk, val in cached.items():
            try:
                m = int(kk)
            except Exception:
                continue
            if m < n and n - m <= 5:
                try:
                    arr = np.asarray(val, dtype=float)
                except Exception:
                    continue
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                    near.append((layout_side(arr), m, arr))
        near.sort(key=lambda t: (n - t[1], t[0]))
        for s0, m, base in near[:4]:
            if time_left() < 0.9 or time.time() > deadline:
                break
            if s0 >= best_side * 1.02:
                continue
            target = best_side * 0.998
            start = augment_source(n, base, rng)
            f0, s0p = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=50000)
            if len(f0) == 0 and n > 1:
                f0, s0p = np.triu_indices(n, 1)
            out = repair_chain(start, target, n, f0, s0p, rng,
                               iters=130 if n < 350 else 80)
            if out is not None:
                s1, arr1 = out[1], out[0]
                if s1 < best_side - 1e-12:
                    accept(arr1)
                if s1 < best_side * 1.05 and is_overlap_free(arr1):
                    seeds.append((s1, arr1))
    except Exception:
        pass

    try:
        if n <= 320 and time_left() > 1.4:
            for _ in range(3):
                if time_left() < 0.9 or time.time() > deadline:
                    break
                target = best_side * (0.985 + 0.01 * rng.random())
                start = random_grid_start(n, best_side, rng)
                f0, s0p = neighbor_pairs(start, radius=OPT_RADIUS + 1.0, max_pairs=50000)
                if len(f0) == 0 and n > 1:
                    f0, s0p = np.triu_indices(n, 1)
                out = repair_chain(start, target, n, f0, s0p, rng,
                                   iters=150 if n < 180 else 100)
                if out is not None:
                    s1, arr1 = out[1], out[0]
                    if s1 < best_side - 1e-12:
                        accept(arr1)
                    if s1 < best_side * 1.06 and is_overlap_free(arr1):
                        seeds.append((s1, arr1))
    except Exception:
        pass

    seeds.sort(key=lambda t: t[0])
    uniq = []
    seen = set()
    for s, arr in seeds:
        kk = (round(float(s), 9), len(arr))
        if kk in seen:
            continue
        seen.add(kk)
        uniq.append((s, arr))
    seeds = uniq
    if not seeds:
        seeds = [(best_side, best_layout.copy())]

    if seeds[0][1] is not best_layout:
        pass

    primary = min(seeds, key=lambda t: (t[0], 0), default=(best_side, best_layout))
    try:
        if time_left() > 1.0:
            if n <= 120:
                attempts = 520
            elif n <= 360:
                attempts = 280
            elif n <= 900:
                attempts = 150
            else:
                attempts = 90
            phase_deadline = min(deadline - 0.55, time.time() + max(1.6, time_left() * 0.68))
            sl, ss = shrink_from(n, primary[1], primary[0], rng,
                                 phase_deadline, attempts, best_side)
            if ss < best_side - 1e-12:
                accept(sl)
    except Exception:
        pass

    try:
        idx = 0
        while time_left() > 0.9 and time.time() < deadline - 0.35 and idx < len(seeds):
            s0, arr0 = seeds[idx]
            idx += 1
            if arr0 is best_layout:
                continue
            phase_deadline = min(deadline - 0.25, time.time() + max(0.65, time_left() * 0.45))
            attempts = 90 if n <= 220 else 45
            sl, ss = shrink_from(n, arr0, s0, rng,
                                 phase_deadline, attempts, best_side)
            if ss < best_side - 1e-12:
                accept(sl)
    except Exception:
        pass

    try:
        if time_left() > 0.4:
            rot = best_global_rotation(best_layout, coarse=88, fine=26)
            res = certify_candidate(n, rot)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
    except Exception:
        pass

    write_output(key, best_layout)


if __name__ == "__main__":
    main()
