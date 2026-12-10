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
TIME_LIMIT = 7.85
START_TIME = time.time()
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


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


def _dedup_by_side(cands, limit):
    try:
        ordered = sorted(cands, key=layout_side)
    except Exception:
        ordered = cands
    out, seen = [], []
    for arr in ordered:
        try:
            side = layout_side(arr)
        except Exception:
            continue
        if all(abs(side - s0) > 1e-9 for s0 in seen):
            seen.append(side)
            out.append(arr)
    return out[:limit]


def _extend_sorted(seeds, extra):
    if not extra:
        return seeds
    seeds.extend(extra)
    try:
        return sorted(seeds, key=layout_side)
    except Exception:
        return seeds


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
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))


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
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12 and sides[i] <= sides[(i + 1) % cnum] + 1e-12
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
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(r=float(radius), output_type="ndarray")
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
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(r=float(radius), output_type="ndarray")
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
        idx = np.asarray(candidates[int(rng.choice(len(candidates), p=weights))], dtype=int)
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
    angles = np.array([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0, math.pi / 6.0, -math.pi / 6.0])
    arr[idx, 2] = rng.choice(angles, size=k)
    arr[:, :2] += rng.normal(0.0, 0.02 / math.sqrt(n + 1.0), (n, 2))
    return wrap_angles(center_layout(arr))


def inject_twist_defect(layout, rng, center=None, radius=None, angle=None, expand=None):
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(arr)
    if n < 4:
        return arr, np.array([], dtype=int)

    if center is None:
        mode = int(rng.integers(0, 4))
        if mode == 0:
            center = np.mean(arr[:, :2], axis=0)
        elif mode == 1:
            side = max(1.0, layout_side(arr))
            lim = max(0.4, 0.34 * side)
            center = np.array([rng.uniform(-lim, lim), rng.uniform(-lim, lim)], dtype=float)
        elif mode == 2:
            center = arr[int(rng.integers(0, n)), :2].copy()
        else:
            side = max(1.0, layout_side(arr))
            center = rng.choice([-1.0, 1.0], size=2) * side * 0.34
    else:
        center = np.asarray(center, dtype=float)

    d = arr[:, :2] - center
    dist = np.linalg.norm(d, axis=1)
    if radius is None:
        base = max(1.0, math.sqrt(float(n)))
        side = max(1.0, layout_side(arr))
        radius = float(rng.uniform(0.28, 0.72) * base)
        radius = max(1.0, min(radius, 0.88 * side + 0.6))

    idx = np.where(dist <= float(radius))[0]
    if len(idx) < 3:
        k = max(3, min(n, int(rng.integers(3, min(n, 10) + 1))))
        idx = np.argsort(dist)[:k]
    max_sel = max(5, int(0.62 * n))
    if len(idx) > max_sel:
        idx = idx[np.argsort(dist[idx])[:max_sel]]
    idx = np.asarray(idx, dtype=int)
    if idx.size < 2:
        return arr, idx

    if angle is None:
        mode = int(rng.integers(0, 6))
        if mode == 0:
            angle = math.pi / 4.0
        elif mode == 1:
            angle = -math.pi / 4.0
        elif mode == 2:
            angle = math.pi / 2.0
        elif mode == 3:
            angle = -math.pi / 2.0
        elif mode == 4:
            angle = float(rng.normal(0.0, 0.12))
        else:
            angle = float(rng.choice([math.pi / 6.0, -math.pi / 6.0, math.pi / 5.0, -math.pi / 5.0]))
    angle = float(angle)

    rel = arr[idx, :2] - center
    c, s = math.cos(angle), math.sin(angle)
    x, y = rel[:, 0].copy(), rel[:, 1].copy()
    rel[:, 0] = c * x - s * y
    rel[:, 1] = s * x + c * y
    if expand is None:
        expand = float(rng.uniform(0.0, 0.16))
    rel *= (1.0 + float(expand))
    shift = rng.normal(0.0, 0.015, 2)
    arr[idx, :2] = center + rel + shift
    arr[idx, 2] += angle

    if idx.size >= 4 and rng.random() < 0.35:
        sub = idx[rng.random(idx.size) < 0.5]
        if sub.size:
            arr[sub, 2] += float(rng.choice([math.pi / 4.0, -math.pi / 4.0]))
    return wrap_angles(center_layout(arr)), idx


def _shelf_counts(n, rows, rng):
    rows = max(1, min(int(rows), int(n)))
    base = n // rows
    rem = n - base * rows
    counts = [base + (1 if i < rem else 0) for i in range(rows)]
    if rows > 1 and rng.random() < 0.52:
        order = rng.permutation(rows)
        counts = [counts[int(i)] for i in order]
    return counts


def _shelf_row_shifts(counts, rng):
    r = len(counts)
    if r <= 1:
        return np.zeros(r, dtype=float)
    ca = np.asarray(counts, dtype=float)
    mode = int(rng.integers(0, 7))
    if mode == 0:
        return rng.uniform(-0.45, 0.45) * np.arange(r, dtype=float)
    if mode == 1:
        return 0.5 * (np.arange(r) % 2)
    if mode == 2:
        return 0.5 * (float(np.max(ca)) - ca)
    if mode == 3:
        return rng.uniform(0.0, 0.55, size=r)
    if mode == 4:
        return np.linspace(-0.5, 0.5, r) * rng.uniform(0.35, 1.0)
    if mode == 5:
        ph = rng.uniform(0.0, 2.0 * math.pi)
        return 0.42 * np.sin(np.arange(r) * rng.uniform(0.25, 1.1) + ph)
    return np.zeros(r, dtype=float)


def shear_shelf_candidate(n, rng, ref_layout=None, rows=None, mixed=None, coarse=28, fine=9):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if n == 1:
        return np.array([[0.0, 0.0, 0.0]], dtype=float)
    if rows is None:
        r0 = int(round(math.sqrt(float(n))))
        if ref_layout is not None:
            try:
                ref = np.asarray(ref_layout, dtype=float)
                if len(ref) == n:
                    r0 = int(round(n / max(1.0, layout_side(ref))))
            except Exception:
                pass
        r0 = max(1, min(n, r0))
        lo = max(1, int(math.floor(r0 * 0.70)))
        hi = min(n, int(math.ceil(r0 * 1.35)) + 1)
        r = int(rng.integers(lo, hi + 1)) if hi > lo else r0
    else:
        r = max(1, min(n, int(rows)))
    counts = _shelf_counts(n, r, rng)
    r = len(counts)
    shifts = _shelf_row_shifts(counts, rng)
    hstep = 1.0 + float(rng.uniform(0.0, 0.05))
    vstep = 1.0 + float(rng.uniform(0.0, 0.04))
    arr = np.zeros((n, 3), dtype=float)
    idx = 0
    for i, k in enumerate(counts):
        for j in range(k):
            arr[idx, 0] = shifts[i] + j * hstep
            arr[idx, 1] = i * vstep
            arr[idx, 2] = 0.0
            idx += 1
    arr = center_layout(arr)
    if n >= 3 and coarse > 0 and fine > 0:
        cnum = max(8, int(coarse))
        angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
        sides = np.array([rotated_side(arr, float(a)) for a in angles])
        order = np.argsort(sides)
        span = math.pi / (2.0 * cnum)
        best_a = float(angles[int(order[0])])
        best_s = float(sides[int(order[0])])
        for q in order[:min(4, len(order))]:
            a0 = float(angles[int(q)])
            for a in np.linspace(a0 - span, a0 + span, max(3, int(fine))):
                s = rotated_side(arr, float(a))
                if s < best_s - 1e-13:
                    best_s = float(s)
                    best_a = float(a)
        arr = rotate_layout(arr, best_a)
    if mixed is None:
        mixed = rng.random() < 0.45
    if mixed and n >= 3:
        mode = int(rng.integers(0, 4))
        deltas = np.zeros(r, dtype=float)
        if mode == 0:
            deltas = rng.normal(0.0, rng.uniform(0.03, 0.16), size=r)
        elif mode == 1:
            deltas = rng.uniform(-0.35, 0.35, size=r)
        elif mode == 2:
            deltas = np.where(np.arange(r) % 2 == 0, rng.uniform(0.05, 0.22), -rng.uniform(0.05, 0.22))
        else:
            k = max(1, min(r, int(rng.integers(1, r + 1))))
            sel = rng.choice(r, size=k, replace=False)
            deltas[sel] = rng.choice([-math.pi / 4.0, math.pi / 4.0], size=k)
        idx = 0
        for i, k in enumerate(counts):
            arr[idx:idx + k, 2] += deltas[i]
            idx += k
        arr = wrap_angles(center_layout(arr))
    return arr


def oblique_shelf_seeds(n, best_layout, best_side, rng, max_trials=6, deadline=None):
    out = []
    if n <= 2:
        return out
    trials = max(1, int(max_trials))
    for _ in range(trials):
        if deadline is not None and time.time() > deadline:
            break
        if time_left() < 0.62:
            break
        try:
            cand = shear_shelf_candidate(
                n, rng, ref_layout=best_layout,
                mixed=(rng.random() < 0.55), coarse=24, fine=7,
            )
        except Exception:
            continue
        try:
            side0 = layout_side(cand)
            if is_overlap_free(cand) and side0 < float(best_side) * 1.02:
                out.append(cand)
        except Exception:
            pass
        if time_left() < 0.56:
            break
        try:
            f, s = neighbor_pairs(cand, radius=OPT_RADIUS + 0.95, max_pairs=40000)
            if np.isfinite(best_side):
                shrink = 0.0008 + 0.0055 * float(rng.random())
                tgt = float(best_side) * (1.0 - shrink)
            else:
                tgt = max(1.0, side0 * 0.99)
            rep = pbd_repair(
                cand, tgt, n, f, s, rng,
                iters=85 if n < 500 else 55,
                damp=0.72,
                shake=0.003,
            )
            if rep is not None and is_overlap_free(rep[0]):
                out.append(rep[0])
        except Exception:
            pass
    return _dedup_by_side(out, 10)


def _interstitial_base(n, rng, layouts=None, k=None, r=None):
    if k is None:
        k = math.isqrt(n)
    if r is None:
        r = n - k * k
    if k < 3 or r <= 0 or r > max(10, k // 2 + 2):
        return None

    choices = [2]
    if k >= 5:
        choices.append(3)
    if k >= 7:
        choices.append(4)
    b = int(choices[int(rng.integers(0, len(choices)))])

    b = min(b, k - 1)
    if b < 2:
        return None

    start = (k - b) // 2
    if start < 0:
        return None
    remove = set()
    for yy in range(start, start + b):
        for xx in range(start, start + b):
            remove.add(yy * k + xx)

    base = np.array(
        [[i % k + 0.5, i // k + 0.5, 0.0] for i in range(k * k) if i not in remove],
        dtype=float,
    )
    if len(base) == 0:
        return None
    m = n - len(base)
    if m <= 0 or m >= n:
        return None

    pay = None
    if layouts:
        val = layouts.get(str(m))
        if isinstance(val, list):
            try:
                arr = np.asarray(val, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                    pay = center_layout(wrap_angles(arr))
            except Exception:
                pay = None
    if pay is None:
        try:
            if m >= 5:
                pay = shear_shelf_candidate(m, rng, mixed=True, coarse=16, fine=4)
            else:
                pay = grid_layout(m)
        except Exception:
            pay = grid_layout(m)
    pay = center_layout(wrap_angles(np.asarray(pay, dtype=float)))
    if len(pay) != m:
        return None

    if 3 <= m <= 64:
        try:
            rot = best_global_rotation(pay, coarse=32, fine=8)
            if layout_side(rot) < layout_side(pay) - 1e-12:
                pay = rot
        except Exception:
            pass

    if m >= 5 and rng.random() < 0.65:
        try:
            pay, _ = inject_twist_defect(
                pay, rng,
                center=np.mean(pay[:, :2], axis=0),
                radius=max(1.0, math.sqrt(m) * 0.55),
                expand=0.02,
            )
        except Exception:
            pass

    cx = start + 0.5 * b
    cy = start + 0.5 * b
    pay = center_layout(pay)
    pay[:, 0] += cx
    pay[:, 1] += cy

    if len(base):
        d = base[:, :2] - np.array([cx, cy])
        dist = np.linalg.norm(d, axis=1)
        sigma = max(0.8, 0.85 * b + 0.35)
        amp = float(rng.uniform(0.08, 0.28)) * (1.0 + 0.12 * min(r, 12))
        push = amp * np.exp(-(dist * dist) / (2.0 * sigma * sigma))
        base[:, 0] += d[:, 0] / (dist + 1e-9) * push
        base[:, 1] += d[:, 1] / (dist + 1e-9) * push

    arr = np.vstack([base, pay])
    return center_layout(wrap_angles(arr))


def defect_seed_candidates(n, layouts, best_layout, best_side, rng, max_trials=4, deadline=None):
    out = []
    if n < 5:
        return out
    k = math.isqrt(n)
    r = n - k * k
    for trial in range(max(1, int(max_trials))):
        if time_left() < 0.72:
            break
        if deadline is not None and time.time() > deadline:
            break
        try:
            base = None
            if r > 0 and r <= max(10, k // 2 + 2) and k >= 3:
                base = _interstitial_base(n, rng, layouts=layouts, k=k, r=r)
            if base is None:
                if trial % 2 == 0:
                    base = grid_layout(n)
                else:
                    base = shear_shelf_candidate(
                        n, rng, ref_layout=best_layout,
                        mixed=True, coarse=18, fine=4,
                    )
            cand = center_layout(np.asarray(base, dtype=float))
            twists = 1 if rng.random() < 0.65 else 2
            for _ in range(twists):
                cand, _ = inject_twist_defect(cand, rng)

            if n <= 400 and rng.random() < 0.45:
                try:
                    rot = best_global_rotation(cand, coarse=32, fine=8)
                    if layout_side(rot) < layout_side(cand):
                        cand = rot
                except Exception:
                    pass

            if np.isfinite(best_side):
                shrink = 0.0005 + 0.0045 * float(rng.random())
                target = float(best_side) * (1.0 - shrink)
            else:
                target = layout_side(cand) * 0.995

            f, s = neighbor_pairs(cand, radius=OPT_RADIUS + 0.95, max_pairs=40000)
            if n < 500:
                iters = 110
            elif n < 1500:
                iters = 70
            else:
                iters = 45
            rep = pbd_repair(
                cand, target, n, f, s, rng,
                iters=iters, damp=0.70, shake=0.004,
            )
            if rep is not None and is_overlap_free(rep[0]):
                out.append(rep[0])
        except Exception:
            pass
    return _dedup_by_side(out, 6)


def pbd_repair(layout, target_side, n, first, second, rng=None, iters=120, damp=0.72, shake=0.003):
    if n <= 1 or target_side <= 1e-9:
        return None
    arr = center_layout(layout)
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
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(arr[:, 0], arr[:, 1], c, s, first, second)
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
        h_a = 0.5 * (np.sign(duj_i) * (apx * c_j + apy * s_j) + np.sign(dvj_i) * (apx * (-s_j) + apy * c_j))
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
        h_i = 0.5 * (np.sign(du_i) * (apx * c_i + apy * s_i) + np.sign(dv_i) * (apx * (-s_i) + apy * c_i))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(gth, first[jj], cf * 0.5 * (np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
    return energy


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
    arr = center_layout(layout)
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
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def target_energy_grad(flat, n, first, second, half, ov_penalty, bd_penalty):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    hp = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    gx, gy, gth = np.zeros(n), np.zeros(n), np.zeros(n)
    energy = 0.0
    if n > 1 and len(first):
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, float(ov_penalty), energy)
    xmin, xmax, ymin, ymax = x - h, x + h, y - h, y + h
    vl = np.maximum(-half - xmin, 0.0)
    vr = np.maximum(xmax - half, 0.0)
    vb = np.maximum(-half - ymin, 0.0)
    vt = np.maximum(ymax - half, 0.0)
    energy += bd_penalty * float(np.sum(vl * vl + vr * vr + vb * vb + vt * vt))
    gx += bd_penalty * (-2.0 * vl + 2.0 * vr)
    gy += bd_penalty * (-2.0 * vb + 2.0 * vt)
    gth += bd_penalty * (2.0 * (vl + vr + vb + vt) * hp)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_to_target(layout, n, first, second, target, rng=None, iters=120, ov_penalty=500.0, bd_penalty=1200.0):
    arr = center_layout(np.asarray(layout, dtype=float))
    if arr.ndim != 2 or arr.shape != (n, 3) or n <= 0 or target <= 1e-9:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target)
    side0 = layout_side(arr)
    limit = max(1.0, side0 * 1.25, float(target) * 1.25)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            target_energy_grad,
            x0,
            args=(n, first, second, half, float(ov_penalty), float(bd_penalty)),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(iters), "ftol": 1e-15, "gtol": 1e-9, "maxls": 32, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        if not np.all(np.isfinite(out)):
            return None
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return None


def target_polish(n, best_layout, best_side, rng, deadline, max_rounds=3):
    best = center_layout(np.asarray(best_layout, dtype=float)).copy()
    side = float(best_side)
    if n <= 1 or not np.isfinite(side):
        return best, side
    shrinks = (0.0022, 0.0009, 0.0034, 0.0006, 0.0044)
    for rnd in range(max(1, int(max_rounds))):
        if time_left() < 0.66 or time.time() > deadline:
            break
        target = side * (1.0 - float(shrinks[rnd % len(shrinks)]))
        if target <= 1e-9:
            break
        f, s = neighbor_pairs(best, radius=OPT_RADIUS + 1.0, max_pairs=60000)
        iters = 105 if n < 400 else 75 if n < 900 else 52
        cand = None
        res = relax_to_target(
            best, n, f, s, target, rng,
            iters=iters, ov_penalty=420.0, bd_penalty=1050.0,
        )
        if res is not None:
            out_arr, out_side, ov = res
            if out_side <= target + 1e-5 and (n <= 1 or ov <= 1e-7) and is_overlap_free(out_arr):
                cand = out_arr
            else:
                f2, s2 = neighbor_pairs(out_arr, radius=OPT_RADIUS + 1.3, max_pairs=60000)
                rep = pbd_repair(
                    out_arr, target, n, f2, s2, rng,
                    iters=125 if n < 450 else 82,
                    damp=0.74,
                    shake=0.005,
                )
                if rep is not None:
                    cand = rep[0]
        if cand is None:
            rep = pbd_repair(
                best, target, n, f, s, rng,
                iters=125 if n < 450 else 82,
                damp=0.74,
                shake=0.004,
            )
            if rep is not None:
                cand = rep[0]
        if cand is not None:
            cer = certify_candidate(n, cand)
            if cer is not None and cer[1] < side - 1e-12:
                best, side = cer[0], cer[1]
    return best, side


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


def _normalise_block(arr):
    arr = wrap_angles(np.asarray(arr, dtype=float).copy())
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0 or not np.all(np.isfinite(arr)):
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
    specs.append({"m": int(m), "arr": arr, "w": float(w), "h": float(h), "id": str(tag), "tf": {}})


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
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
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
            _add_spec(specs, seen, m, _grid_block(m, cols), "g%d_%d" % (m, cols), n)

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
            _add_spec(specs, seen, m, _grid_block(m, cols), "H%d_%d" % (m, cols), n)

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
            if min(ax1, bx1) - max(ax0, bx0) > 1e-9 and min(ay1, by1) - max(ay0, by0) > 1e-9:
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
    return [(x0, y0, x1, y1) for x0, y0, x1, y1 in rects if x1 - x0 > 1e-9 and y1 - y0 > 1e-9]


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


def _corner_remove_cells(k, t):
    info = []
    for i in range(k):
        for j in range(k):
            du = k - 1 - i
            dj = k - 1 - j
            info.append((max(du, dj), du + dj, i, j))
    info.sort(key=lambda z: (z[0], z[1], z[2], z[3]))
    cnt = max(0, min(int(t), k * k))
    return set((i, j) for _, _, i, j in info[:cnt])


def _corner_extra_cluster(m, layouts, rng):
    pay = None
    if layouts:
        try:
            val = layouts.get(str(m))
            if isinstance(val, list):
                arr = np.asarray(val, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                    pay = center_layout(wrap_angles(arr))
        except Exception:
            pay = None
    if pay is None or len(pay) != m:
        try:
            if m <= 2:
                pay = grid_layout(m)
            else:
                pay = shear_shelf_candidate(m, rng, mixed=True, coarse=20, fine=5)
        except Exception:
            pay = grid_layout(m)
    pay = center_layout(wrap_angles(np.asarray(pay, dtype=float)))
    if len(pay) != m or not np.all(np.isfinite(pay)):
        pay = center_layout(grid_layout(m))
    return pay


def corner_cut_candidates(n, layouts, best_layout, best_side, rng, deadline, max_trials=5):
    out = []
    if n < 5:
        return out
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or r > max(16, k // 2 + 6):
        return out
    lb = math.sqrt(float(n))
    if not np.isfinite(best_side):
        best_side = float("inf")

    t_choices = (1, 2, 3, 4)
    trials = max(1, int(max_trials))
    base_target = max(lb * 1.002, float(k) + 0.16 + r / (2.0 * float(k)))

    for trial in range(trials):
        if time_left() < 0.64 or time.time() > deadline:
            break
        t = t_choices[trial % len(t_choices)]
        if t >= k * k:
            continue
        m = r + t
        if m < 1 or m > max(14, r + 5):
            continue
        rem = _corner_remove_cells(k, t)
        base = np.array(
            [[i + 0.5, j + 0.5, 0.0] for i in range(k) for j in range(k) if (i, j) not in rem],
            dtype=float,
        )
        if len(base) != k * k - len(rem):
            continue
        try:
            pay = _corner_extra_cluster(m, layouts, rng)
        except Exception:
            continue
        if len(pay) != m:
            continue
        ang = float(rng.choice([
            math.pi / 4.0, -math.pi / 4.0, math.pi / 4.0, -math.pi / 4.0,
            math.pi / 6.0, -math.pi / 6.0, 0.0, math.pi / 2.0,
        ]))
        try:
            pay = rotate_layout(pay, ang)
        except Exception:
            continue
        a0 = float(rng.uniform(0.0, 1.15))
        try:
            pay[:, 0] += (float(k) - a0) - float(np.min(pay[:, 0]))
            pay[:, 1] += (float(k) - a0) - float(np.min(pay[:, 1]))
        except Exception:
            continue
        arr = center_layout(wrap_angles(np.vstack([base, pay])))
        if len(arr) != n or not np.all(np.isfinite(arr)):
            continue

        targets = []
        for mult in (1.0, 1.014, 0.995):
            tg = base_target * mult
            if np.isfinite(best_side):
                tg = min(tg, best_side * (1.0 - 0.0004))
            if tg > 1.0 and (not np.isfinite(best_side) or tg < best_side - 1e-9):
                targets.append(float(tg))
        if np.isfinite(best_side):
            targets.append(float(best_side * (1.0 - 0.0015)))

        seen_targets = []
        for ti, target in enumerate(targets):
            if target <= 0.0:
                continue
            if any(abs(target - t0) < 1e-9 for t0 in seen_targets):
                continue
            seen_targets.append(target)
            if time_left() < 0.62 or time.time() > deadline:
                break
            f, s = neighbor_pairs(arr, radius=OPT_RADIUS + 1.8, max_pairs=60000)
            cand = None
            if n <= 700 and ti == 0 and time_left() > 0.82:
                res = relax_to_target(
                    arr, n, f, s, target, rng,
                    iters=72 if n < 260 else 50,
                    ov_penalty=540.0,
                    bd_penalty=1250.0,
                )
                if res is not None:
                    out_arr, out_side, ov = res
                    if out_side <= target + 1e-5 and (n <= 1 or ov <= 1e-7) and is_overlap_free(out_arr):
                        cand = out_arr
                    else:
                        f2, s2 = neighbor_pairs(out_arr, radius=OPT_RADIUS + 1.3, max_pairs=60000)
                        rep = pbd_repair(
                            out_arr, target, n, f2, s2, rng,
                            iters=115 if n < 260 else 82,
                            damp=0.74,
                            shake=0.006,
                        )
                        if rep is not None:
                            cand = rep[0]
            if cand is None:
                rep = pbd_repair(
                    arr, target, n, f, s, rng,
                    iters=145 if n < 260 else 95,
                    damp=0.74,
                    shake=0.008,
                )
                if rep is not None:
                    cand = rep[0]
            if cand is not None:
                cer = certify_candidate(n, cand)
                if cer is not None:
                    out.append(cer[0])
    return _dedup_by_side(out, 10)


def search_refine(n, best_layout, best_side, seeds, rng, deadline):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)

    for seed in seeds[:18]:
        if time_left() < 0.7 or time.time() > deadline:
            break
        try:
            cand = center_layout(seed)
        except Exception:
            continue
        try:
            rot = best_global_rotation(cand, coarse=64, fine=18)
            if layout_side(rot) < layout_side(cand):
                cand = rot
        except Exception:
            pass
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]

    current_layout = best_layout.copy()
    current_side = best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
    delta = 0.005
    fails = 0
    heavy = n <= 320

    while time_left() > 0.55 and time.time() < deadline:
        target = current_side * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 100))
        cand_arr = None
        try:
            if move < 28:
                out = pbd_repair(current_layout, target, n, first, second, rng, iters=130 if n < 400 else 75)
                if out is not None:
                    cand_arr = out[0]
            elif move < 45:
                sigma = (0.002 + 0.010 / math.sqrt(n + 1.0)) * (0.6 + rng.random())
                start = perturb_layout(current_layout, rng, sigma, 0.02 + 0.04 * rng.random(), rotate_prob=0.03)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.5, max_pairs=40000)
                out = pbd_repair(start, target, n, f2, s2, rng, iters=110 if n < 400 else 65)
                if out is not None:
                    cand_arr = out[0]
            elif move < 62 and heavy:
                out, _, ov = direct_relax(current_layout, n, first, second, penalty=120.0, maxiter=95)
                if ov <= 1e-8:
                    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS + 0.5, max_pairs=40000)
                    out2 = pbd_repair(out, target, n, f2, s2, rng, iters=90 if n < 400 else 60)
                    cand_arr = out2[0] if out2 is not None else out
            elif move < 76:
                if seeds and rng.random() < 0.55:
                    start = center_layout(seeds[int(rng.integers(0, len(seeds)))])
                else:
                    start = perturb_layout(current_layout, rng, 0.02 / math.sqrt(n + 1.0), 0.03)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.5, max_pairs=40000)
                out = pbd_repair(start, target, n, f2, s2, rng, iters=90 if n < 400 else 55)
                if out is not None:
                    cand_arr = out[0]
            elif move < 86:
                start = shear_shelf_candidate(
                    n, rng, ref_layout=current_layout,
                    mixed=(n >= 5 and rng.random() < 0.60),
                    coarse=20, fine=5,
                )
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=40000)
                out = pbd_repair(start, target, n, f2, s2, rng, iters=100 if n < 400 else 60)
                if out is not None:
                    cand_arr = out[0]
            elif move < 92:
                if rng.random() < 0.72:
                    start, _ = rigid_cluster_reassembly(current_layout, rng)
                else:
                    start = orientation_scramble(current_layout, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.8, max_pairs=40000)
                out = pbd_repair(start, target, n, f2, s2, rng, iters=120 if n < 400 else 70)
                if out is not None:
                    cand_arr = out[0]
            elif move < 97:
                start, _ = inject_twist_defect(current_layout, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=40000)
                out = pbd_repair(
                    start, target, n, f2, s2, rng,
                    iters=115 if n < 400 else 65,
                    damp=0.70,
                    shake=0.004,
                )
                if out is not None:
                    cand_arr = out[0]
            else:
                start = rotate_layout(current_layout, float(rng.normal(0.0, 0.03)))
                out = pbd_repair(start, target, n, first, second, rng, iters=80 if n < 400 else 50)
                if out is not None:
                    cand_arr = out[0]

            if cand_arr is not None:
                res = certify_candidate(n, cand_arr)
                if res is not None:
                    new_side = res[1]
                    improved = False
                    if new_side < best_side - 1e-12:
                        best_layout, best_side = res[0], new_side
                        first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
                        current_layout, current_side = best_layout.copy(), best_side
                        delta = min(0.05, delta * 1.4)
                        fails = 0
                        improved = True
                    if not improved:
                        if new_side <= current_side * (1.0 + 0.002) and new_side < best_side * 1.03:
                            current_layout, current_side = res[0], new_side
                        fails += 1
                        delta *= 0.9
                else:
                    fails += 1
                    delta *= 0.9
            else:
                fails += 1
                delta *= 0.85
        except Exception:
            fails += 1
            delta *= 0.85

        if delta < 1e-6:
            delta = 0.004
        if fails > 42:
            if n >= 3 and rng.random() < 0.45:
                try:
                    current_layout = shear_shelf_candidate(
                        n, rng, ref_layout=best_layout,
                        mixed=(n >= 5), coarse=24, fine=7,
                    )
                    current_side = layout_side(current_layout)
                except Exception:
                    current_layout = best_layout.copy()
                    current_side = best_side
            elif n >= 4 and rng.random() < 0.22:
                try:
                    current_layout, _ = inject_twist_defect(best_layout, rng)
                    current_side = layout_side(current_layout)
                except Exception:
                    current_layout = best_layout.copy()
                    current_side = best_side
            elif rng.random() < 0.35 and n >= 3:
                try:
                    current_layout, _ = rigid_cluster_reassembly(best_layout, rng)
                    current_side = layout_side(current_layout)
                except Exception:
                    current_layout = best_layout.copy()
                    current_side = best_side
            elif seeds and rng.random() < 0.6:
                current_layout = center_layout(seeds[int(rng.integers(0, len(seeds)))])
                current_side = layout_side(current_layout)
            else:
                current_layout = best_layout.copy()
                current_side = best_side
            first, second = neighbor_pairs(current_layout, radius=OPT_RADIUS, max_pairs=40000)
            delta = 0.004 + 0.012 * rng.random()
            fails = 0

    if time_left() > 0.5 and heavy:
        try:
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS + 0.5, max_pairs=40000)
            out, _, ov = direct_relax(best_layout, n, first, second, penalty=130.0, maxiter=90)
            if ov <= 1e-8:
                res = certify_candidate(n, out)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if time_left() > 0.72 and n >= 3:
        try:
            for _ in range(2):
                if time_left() < 0.55:
                    break
                start = shear_shelf_candidate(
                    n, rng, ref_layout=best_layout,
                    mixed=(n >= 5 and rng.random() < 0.5),
                    coarse=24, fine=7,
                )
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=40000)
                out = pbd_repair(
                    start, best_side * (1.0 - 0.0015), n, f2, s2, rng,
                    iters=75 if n < 500 else 45,
                )
                if out is not None:
                    res = certify_candidate(n, out[0])
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if time_left() > 0.55 and n >= 3:
        try:
            start, _ = rigid_cluster_reassembly(best_layout, rng)
            f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.8, max_pairs=40000)
            out = pbd_repair(start, best_side * (1.0 - 0.0015), n, f2, s2, rng, iters=90 if n < 400 else 55)
            if out is not None:
                res = certify_candidate(n, out[0])
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    return best_layout, best_side


def main():
    n = int(sys.argv[1])
    key = str(n)

    try:
        cached = json.loads(INCUMBENTS.read_text()) if INCUMBENTS.exists() else {}
        if not isinstance(cached, dict):
            cached = {}
    except Exception:
        cached = {}

    layouts = {k: v for k, v in cached.items() if isinstance(v, list)}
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

    def write_output(nv, layout):
        k = str(nv)
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        valid = False
        side = layout_side(arr)
        try:
            er = evaluate_layout(nv, arr.tolist())
            valid = bool(getattr(er, "valid", False))
            side = float(er.side_length) if valid else side
        except Exception:
            valid = False
            side = layout_side(arr)

        merged = dict(cached)
        if valid:
            old = merged.get(k)
            if old is None:
                merged[k] = arr.tolist()
            else:
                try:
                    if side <= layout_side(np.asarray(old, dtype=float)) + 1e-9:
                        merged[k] = arr.tolist()
                except Exception:
                    merged[k] = arr.tolist()
        elif k in merged:
            try:
                arr = center_layout(wrap_angles(np.asarray(merged[k], dtype=float)))
            except Exception:
                pass

        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass
        try:
            RESULT.write_text(json.dumps({k: merged.get(k, arr.tolist())}))
        except Exception:
            pass

    if n <= 1:
        write_output(n, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.55

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
    except Exception:
        pass

    seeds = []
    if n >= 5 and time_left() > 1.2:
        try:
            corner_budget = 3.7 if n <= 700 else 2.5
            corner_deadline = min(deadline - 0.4, time.time() + corner_budget)
            seeds = corner_pack_candidates(n, layouts, rng, corner_deadline)
        except Exception:
            seeds = []

    if n >= 5 and time_left() > 1.35:
        try:
            shelf_budget = 0.55 if n <= 900 else 0.35
            shelf_deadline = min(deadline - 0.42, time.time() + shelf_budget)
            trials = 7 if n <= 500 else 4
            extra = oblique_shelf_seeds(
                n, best_layout, best_side, rng,
                max_trials=trials, deadline=shelf_deadline,
            )
            seeds = _extend_sorted(seeds, extra)
        except Exception:
            pass

    if n >= 5 and time_left() > 1.10:
        try:
            kk = math.isqrt(n)
            rr = n - kk * kk
            if 0 < rr <= max(16, kk // 2 + 6):
                cut_budget = 0.50 if n <= 700 else 0.30
                cut_deadline = min(deadline - 0.36, time.time() + cut_budget)
                cut_trials = 5 if n <= 400 else 3
                extra_cut = corner_cut_candidates(
                    n, layouts, best_layout, best_side, rng,
                    cut_deadline, max_trials=cut_trials,
                )
                if extra_cut:
                    seeds = _extend_sorted(seeds, extra_cut)
                    for seed in extra_cut[:8]:
                        if time_left() < 0.95:
                            break
                        res = certify_candidate(n, seed)
                        if res is not None and res[1] < best_side - 1e-12:
                            best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if n >= 5 and time_left() > 1.22:
        try:
            defect_budget = 0.42 if n <= 900 else 0.28
            defect_deadline = min(deadline - 0.38, time.time() + defect_budget)
            if n <= 500:
                defect_trials = 3
            elif n <= 1200:
                defect_trials = 2
            else:
                defect_trials = 1
            extra_def = defect_seed_candidates(
                n, layouts, best_layout, best_side, rng,
                max_trials=defect_trials, deadline=defect_deadline,
            )
            seeds = _extend_sorted(seeds, extra_def)
        except Exception:
            pass

    for seed in seeds[:32]:
        if time_left() < 0.8:
            break
        try:
            res = certify_candidate(n, seed)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if time_left() > 0.9:
        try:
            sl, ss = search_refine(n, best_layout, best_side, seeds, rng, deadline)
            if ss < best_side - 1e-12:
                res = certify_candidate(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if n >= 3 and n <= 700 and time_left() > 0.92:
        try:
            polish_budget = 0.62 if n <= 420 else 0.40
            polish_deadline = min(deadline - 0.34, time.time() + polish_budget)
            pl, ps = target_polish(n, best_layout, best_side, rng, polish_deadline, max_rounds=3)
            if ps < best_side - 1e-12:
                res = certify_candidate(n, pl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    final = center_layout(best_layout)
    try:
        if time_left() > 0.58:
            cnum = 150 if n <= 600 else 96
            fnum = 52 if n <= 420 else 28
            rot = best_global_rotation(final, coarse=cnum, fine=fnum)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
    except Exception:
        pass

    try:
        if not getattr(evaluate_layout(n, final.tolist()), "valid", False):
            final = center_layout(grid_layout(n))
    except Exception:
        final = center_layout(grid_layout(n))

    write_output(n, final)


if __name__ == "__main__":
    main()
