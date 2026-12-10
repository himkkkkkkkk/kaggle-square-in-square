import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
TIME_LIMIT = 8.35
START_TIME = time.time()
CHECK_RADIUS = 2.05
OPT_RADIUS = 2.8
LP_MAX_N = 800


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


def neighbor_pairs(layout, radius=CHECK_RADIUS, max_pairs=150000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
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
    f, s = neighbor_pairs(a, radius=radius, max_pairs=150000)
    if len(f) == 0:
        return True
    return bool(max_overlap(a, f, s) <= tol)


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


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if time_left() < 0.05:
        return None
    if all_pairs is None:
        all_pairs = (n <= 320)
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS, max_pairs=150000)
        if len(first) == 0 and n > 1:
            if n <= 700:
                first, second = np.triu_indices(n, 1)
            else:
                return None
    P = len(first)
    if P == 0:
        return center_layout(a), layout_side(a)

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
    sep = np.abs(dot_d) - H
    valid = sep >= -1e-7

    if randomize > 0.0 and rng is not None and rng.random() < randomize:
        scores = rng.random(sep.shape)
        scores[~valid] = -1e9
        k = np.argmax(scores, axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sep[all_invalid], axis=1)
    else:
        sep_valid = np.where(valid, sep, np.inf)
        k = np.argmin(sep_valid, axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sep[all_invalid], axis=1)

    idx = np.arange(P)
    a_sel = axes[idx, k]
    H_sel = H[idx, k]
    d_sel = dot_d[idx, k]
    sgn = np.where(d_sel >= 0.0, 1.0, -1.0)

    data = np.concatenate([
        -sgn * a_sel[:, 0],
        -sgn * a_sel[:, 1],
        sgn * a_sel[:, 0],
        sgn * a_sel[:, 1],
    ])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)

    h = 0.5 * (np.abs(c) + np.abs(s))
    C = 4 * n
    data_c = np.empty(2 * C, dtype=float)
    row_c = np.repeat(np.arange(C), 2)
    col_c = np.empty(2 * C, dtype=int)
    b_c = np.empty(C, dtype=float)

    for i in range(n):
        hi = h[i]
        base = 4 * i
        data_c[base * 2] = 2.0
        col_c[base * 2] = i
        data_c[base * 2 + 1] = -1.0
        col_c[base * 2 + 1] = 2 * n
        b_c[base] = -2.0 * hi

        data_c[(base + 1) * 2] = -2.0
        col_c[(base + 1) * 2] = i
        data_c[(base + 1) * 2 + 1] = -1.0
        col_c[(base + 1) * 2 + 1] = 2 * n
        b_c[base + 1] = -2.0 * hi

        data_c[(base + 2) * 2] = 2.0
        col_c[(base + 2) * 2] = n + i
        data_c[(base + 2) * 2 + 1] = -1.0
        col_c[(base + 2) * 2 + 1] = 2 * n
        b_c[base + 2] = -2.0 * hi

        data_c[(base + 3) * 2] = -2.0
        col_c[(base + 3) * 2] = n + i
        data_c[(base + 3) * 2 + 1] = -1.0
        col_c[(base + 3) * 2 + 1] = 2 * n
        b_c[base + 3] = -2.0 * hi

    A_cont = coo_matrix((data_c, (row_c, col_c)), shape=(C, 2 * n + 1))
    A = vstack([A_pair, A_cont]).tocsr()
    b = np.concatenate([b_pair, b_c])

    c_obj = np.zeros(2 * n + 1)
    c_obj[2 * n] = 1.0
    bounds_list = [(None, None)] * (2 * n) + [(0.0, None)]
    try:
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list, method="highs")
    except Exception:
        return None
    if not res.success:
        return None

    new_x = res.x[:n]
    new_y = res.x[n:2 * n]
    new_arr = a.copy()
    new_arr[:, 0] = new_x
    new_arr[:, 1] = new_y
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last_valid = None
    for _ in range(max_outer):
        if time_left() < 0.05:
            break
        res = lp_solve(cur, n, rng, randomize=randomize, all_pairs=(n <= 320))
        if res is None:
            break
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, side
        cur = new
        last_valid = new
    if last_valid is not None and is_overlap_free(last_valid, tol=1e-7):
        return last_valid, layout_side(last_valid)
    return None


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


def _shelf_counts(n, rows, rng):
    rows = max(1, min(int(rows), int(n)))
    base = n // rows
    rem = n - base * rows
    counts = [base + (1 if i < rem else 0) for i in range(rows)]
    if rows > 1 and rng.random() < 0.52:
        order = rng.permutation(rows)
        counts = [counts[int(i)] for i in order]
    while counts and counts[-1] == 0:
        counts.pop()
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
        lo = max(1, int(math.floor(r0 * 0.70))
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
    if idx != n:
        return center_layout(grid_layout(n))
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
    uniq = []
    seen = []
    try:
        ordered = sorted(out, key=layout_side)
    except Exception:
        ordered = out
    for arr in ordered:
        try:
            side = layout_side(arr)
        except Exception:
            continue
        if all(abs(side - s0) > 1e-9 for s0 in seen):
            seen.append(side)
            uniq.append(arr)
    return uniq[:10]


def pbd_repair(layout, target_side, n, first, second, rng=None, iters=120, damp=0.72, shake=0.003):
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
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def _pick_window_indices(layout, rng):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 2:
        return np.arange(n, dtype=int)
    maxk = min(n, max(3, int(0.62 * n)), 96)
    if maxk < 2:
        return np.arange(n, dtype=int)
    mode = int(rng.integers(0, 3))
    if mode == 0:
        k = int(rng.integers(2, maxk + 1))
        seed = int(rng.integers(0, n))
        dx = a[:, 0] - a[seed, 0]
        dy = a[:, 1] - a[seed, 1]
        order = np.argsort(dx * dx + dy * dy)
        return np.asarray(order[:min(k, n)], dtype=int)
    if mode == 1:
        axis = int(rng.integers(0, 2))
        coord = a[:, axis]
        q = float(rng.uniform(0.15, 0.85))
        width = float(rng.uniform(0.28, 0.72))
        lo = float(np.quantile(coord, max(0.0, q - 0.5 * width)))
        hi = float(np.quantile(coord, min(1.0, q + 0.5 * width)))
        idx = np.where((coord >= lo) & (coord <= hi))[0]
        if len(idx) > maxk:
            idx = np.asarray(rng.choice(idx, size=maxk, replace=False), dtype=int)
        if len(idx) >= 2:
            return np.asarray(idx, dtype=int)
    k = int(rng.integers(2, maxk + 1))
    seed = int(rng.integers(0, n))
    dx = a[:, 0] - a[seed, 0]
    dy = a[:, 1] - a[seed, 1]
    order = np.argsort(dx * dx + dy * dy)
    return np.asarray(order[:min(k, n)], dtype=int)


def window_local_relax(layout, n, first, second, rng, sel=None, penalty=105.0, maxiter=64):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 2 or len(arr) != n:
        return arr
    if sel is None:
        sel = _pick_window_indices(arr, rng)
    sel = np.asarray(sel, dtype=int)
    if len(sel) == 0:
        return arr
    if len(sel) >= n:
        out, _, ov = direct_relax(arr, n, first, second, penalty=float(penalty), maxiter=int(maxiter))
        return out if ov <= 2e-8 else arr
    try:
        f2, s2 = neighbor_pairs(arr, radius=OPT_RADIUS + 1.0, max_pairs=40000)
        first, second = f2, s2
    except Exception:
        pass
    full = arr.ravel().copy()
    sel_vars = (3 * sel[:, None] + np.arange(3, dtype=int)).ravel()
    x0 = full[sel_vars].copy()
    limit = max(5.0, math.sqrt(float(n)) * 1.8 + 2.0)
    bounds = []
    for _ in range(len(sel)):
        bounds.extend([(-limit, limit), (-limit, limit), (-math.pi / 4.0, math.pi / 4.0)])

    def fun(z):
        fv = full.copy()
        fv[sel_vars] = z
        e, g = direct_energy_grad(fv, n, first, second, float(penalty))
        return e, g[sel_vars]

    try:
        res = minimize(
            fun,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-14, "gtol": 1e-8, "maxls": 30, "maxcor": 15},
        )
        out = full.copy()
        out[sel_vars] = np.asarray(res.x, dtype=float)
        out = wrap_angles(center_layout(out.reshape(n, 3)))
        return out
    except Exception:
        return arr


def window_reconfigure_candidate(layout, n, first, second, rng):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if n <= 2:
        return arr
    sel = _pick_window_indices(arr, rng)
    if len(sel) < 2:
        return arr
    scale = 0.006 + 0.030 * float(rng.random())
    arr[sel, 0] += rng.normal(0.0, scale, len(sel))
    arr[sel, 1] += rng.normal(0.0, scale, len(sel))
    if rng.random() < 0.70:
        k = max(1, min(len(sel), int(math.ceil(len(sel) * float(rng.uniform(0.15, 0.70))))))
        chosen = np.asarray(rng.choice(sel, size=k, replace=False), dtype=int)
        choices = np.array([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0], dtype=float)
        arr[chosen, 2] = rng.choice(choices, size=k)
    arr = wrap_angles(center_layout(arr))
    try:
        f2, s2 = neighbor_pairs(arr, radius=OPT_RADIUS + 1.0, max_pairs=40000)
    except Exception:
        f2, s2 = first, second
    return window_local_relax(
        arr, n, f2, s2, rng, sel=sel,
        penalty=110.0, maxiter=72 if n < 500 else 48,
    )


def hinge_rotation_candidate(layout, rng):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(a)
    if n < 3:
        return a
    try:
        f, s = neighbor_pairs(a, radius=1.65, max_pairs=16000)
    except Exception:
        return a
    if len(f) == 0:
        return a
    th = a[:, 2]
    c, sn = np.cos(th), np.sin(th)
    _, _, _, _, _, _, _, _, _, sep = _pair_terms(a[:, 0], a[:, 1], c, sn, f, s)
    min_sep = np.min(sep, axis=1)
    contact = np.where(min_sep < 0.32)[0]
    if len(contact) == 0:
        dd = (a[f, 0] - a[s, 0]) ** 2 + (a[f, 1] - a[s, 1]) ** 2
        contact = np.array([int(np.argmin(dd))], dtype=int)
    order = np.argsort(min_sep[contact])[:min(8, len(contact))]
    pick = int(contact[int(order[int(rng.integers(0, len(order)))])])
    i, j = int(f[pick]), int(s[pick])
    p_i, p_j = a[i, :2], a[j, :2]
    d = p_j - p_i
    norm = float(math.hypot(d[0], d[1]))
    if norm < 1e-9:
        return a
    normal = d / norm
    mid = 0.5 * (p_i + p_j)
    mask = np.zeros(n, dtype=bool)
    mode = int(rng.integers(0, 100))
    if mode < 70 or n > 800:
        proj = (a[:, :2] - mid) @ normal
        mask = proj >= 0.0
        if rng.random() < 0.68:
            if int(np.sum(mask)) > int(np.sum(~mask)):
                mask = ~mask
        if int(np.sum(mask)) < 2 or int(np.sum(~mask)) < 2:
            mask[:] = False
            mask[i] = True
    else:
        try:
            comps = contact_components(a, radius=1.38, max_pairs=14000)
        except Exception:
            comps = []
        chosen = None
        for comp in comps:
            if i in comp:
                chosen = comp
                break
        if chosen is not None and len(chosen) >= 2 and len(chosen) < n:
            mask[np.asarray(chosen, dtype=int)] = True
        else:
            mask[:] = False
            mask[i] = True
    if int(np.sum(mask)) == 0 or int(np.sum(mask)) == n:
        return a
    ang = float(rng.normal(0.0, 0.24))
    if abs(ang) < 0.025:
        ang = 0.06 * (1.0 if rng.random() < 0.5 else -1.0)
    ca, sa = math.cos(ang), math.sin(ang)
    rel = a[mask, :2] - mid
    a[mask, 0] = mid[0] + ca * rel[:, 0] - sa * rel[:, 1]
    a[mask, 1] = mid[1] + sa * rel[:, 0] + ca * rel[:, 1]
    a[mask, 2] += ang
    a[mask, :2] += rng.normal(0.0, 0.018, (int(np.sum(mask)), 2))
    return wrap_angles(center_layout(a))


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


def choose_gap_counts(r, max_gaps):
    best = None
    best_max = 10 ** 9
    for a in range(1, max_gaps + 1):
        b = max(1, (r + a - 1) // a)
        if b <= max_gaps:
            mx = max(a, b)
            if mx < best_max:
                best_max = mx
                best = (a, b)
    return best


def make_grid_gap_seed(n, a, b, g, extra_angle, rng):
    m = math.isqrt(n)
    r = n - m * m
    if r <= 0 or m < 2:
        return None
    if a < 1 or b < 1 or a > m - 1 or b > m - 1:
        return None
    if a * b < r:
        return None

    def select_gaps(count):
        gaps = []
        for i in range(count):
            idx = int(round((i + 0.5) * (m - 1) / count))
            idx = min(max(idx, 0), m - 2)
            gaps.append(idx)
        gaps = sorted(set(gaps))
        while len(gaps) < count:
            candidates = [x for x in range(m - 1) if x not in gaps]
            if not candidates:
                break
            gaps.append(int(rng.choice(candidates)))
            gaps = sorted(set(gaps))
        return gaps[:count]

    col_gaps = select_gaps(a)
    row_gaps = select_gaps(b)
    if len(col_gaps) < a or len(row_gaps) < b:
        return None

    col_starts = []
    x = 0.0
    for j in range(m):
        col_starts.append(x)
        x += 1.0
        if j in col_gaps:
            x += g
    row_starts = []
    y = 0.0
    for j in range(m):
        row_starts.append(y)
        y += 1.0
        if j in row_gaps:
            y += g

    pts = []
    for j in range(m):
        for k in range(m):
            pts.append([col_starts[j] + 0.5, row_starts[k] + 0.5, 0.0])

    intersections = []
    for j in col_gaps:
        for k in row_gaps:
            xc = col_starts[j] + 1.0 + g / 2.0
            yc = row_starts[k] + 1.0 + g / 2.0
            intersections.append((xc, yc))
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        ang = extra_angle
        if rng.random() < 0.5:
            ang = -ang
        pts.append([xc, yc, ang])

    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(0, span), rng.uniform(0, span),
                        rng.choice([0.0, math.pi / 4, -math.pi / 4])])

    arr = np.array(pts[:n], dtype=float)
    return center_layout(wrap_angles(arr))


def make_boundary_seed(n, rng):
    m = math.isqrt(n)
    r = n - m * m
    if r <= 0 or m < 2:
        return None
    pts = []
    for j in range(m):
        for k in range(m):
            pts.append([j + 0.5, k + 0.5, 0.0])
    positions = []
    for j in range(m):
        positions.append([j + 0.5, m + 0.5, math.pi / 4])
    for j in range(m):
        positions.append([j + 0.5, -0.5, math.pi / 4])
    for k in range(m):
        positions.append([-0.5, k + 0.5, math.pi / 4])
    for k in range(m):
        positions.append([m + 0.5, k + 0.5, math.pi / 4])
    rng.shuffle(positions)
    for i in range(min(r, len(positions))):
        pts.append(positions[i])
    if len(pts) < n:
        span = m + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(-0.5, span), rng.uniform(-0.5, span),
                        rng.choice([0.0, math.pi / 4, -math.pi / 4])])
    return center_layout(wrap_angles(np.array(pts[:n], dtype=float)))


def make_checkerboard_seed(n, spacing, rng):
    w = math.isqrt(n - 1) + 1
    cells = [(r, c) for r in range(w) for c in range(w)]
    rng.shuffle(cells)
    chosen = cells[:n]
    arr = np.zeros((n, 3), dtype=float)
    for i, (r, c) in enumerate(chosen):
        arr[i, 0] = c * spacing
        arr[i, 1] = r * spacing
        if (r + c) % 2 == 0:
            arr[i, 2] = 0.0
        else:
            arr[i, 2] = math.pi / 4
    return center_layout(wrap_angles(arr))


def search_refine(n, best_layout, best_side, seeds, rng, deadline):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)

    for seed in seeds[:18]:
        if time_left() < 0.7 or time.time() > deadline:
            break
        try:
            cand = center_layout(np.asarray(seed, dtype=float))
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
            if n <= LP_MAX_N and move < 8 and time_left() > 0.95:
                if rng.random() < 0.55:
                    start = perturb_layout(
                        current_layout, rng,
                        0.003 + 0.008 / math.sqrt(n + 1.0),
                        0.02 + 0.03 * rng.random(),
                    )
                else:
                    start = current_layout
                out = lp_compact(
                    start, n, rng,
                    randomize=(0.55 if rng.random() < 0.55 else 0.0),
                    max_outer=2 if n <= 500 else 1,
                )
                if out is not None and is_overlap_free(out[0]):
                    cand_arr = out[0]
            elif move < 28:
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
                    start = center_layout(np.asarray(seeds[int(rng.integers(0, len(seeds)))], dtype=float))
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
            elif move < 98:
                try:
                    if rng.random() < 0.60:
                        start = hinge_rotation_candidate(current_layout, rng)
                    else:
                        start = window_reconfigure_candidate(current_layout, n, first, second, rng)
                except Exception:
                    start = current_layout
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.85, max_pairs=40000)
                out = pbd_repair(start, target, n, f2, s2, rng, iters=110 if n < 400 else 65)
                if out is not None:
                    cand_arr = out[0]
                else:
                    try:
                        loc = window_local_relax(
                            start, n, f2, s2, rng,
                            penalty=115.0, maxiter=58 if n < 500 else 42,
                        )
                        if is_overlap_free(loc):
                            cand_arr = loc
                    except Exception:
                        pass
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
            elif rng.random() < 0.35 and n >= 3:
                try:
                    current_layout, _ = rigid_cluster_reassembly(best_layout, rng)
                    current_side = layout_side(current_layout)
                except Exception:
                    current_layout = best_layout.copy()
                    current_side = best_side
            elif seeds and rng.random() < 0.6:
                current_layout = center_layout(np.asarray(seeds[int(rng.integers(0, len(seeds)))], dtype=float))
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

    if time_left() > 0.52 and n >= 3:
        try:
            start = hinge_rotation_candidate(best_layout, rng)
            f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.8, max_pairs=40000)
            out = pbd_repair(start, best_side * (1.0 - 0.0015), n, f2, s2, rng, iters=85 if n < 400 else 50)
            if out is not None:
                res = certify_candidate(n, out[0])
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    if time_left() > 0.9 and n <= LP_MAX_N:
        try:
            lp_res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if lp_res is not None and is_overlap_free(lp_res[0]):
                c_res = certify_candidate(n, lp_res[0])
                if c_res is not None and c_res[1] < best_side - 1e-12:
                    best_layout, best_side = c_res[0], c_res[1]
        except Exception:
            pass

    return best_layout, best_side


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
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        except Exception:
            arr = center_layout(grid_layout(nv))

        res = certify_candidate(nv, arr)
        merged = dict(cached)
        if res is not None:
            arr, side, _ = res
            old = merged.get(k)
            better = True
            if isinstance(old, list):
                old_res = certify_candidate(nv, old)
                if old_res is not None and old_res[1] <= side + 1e-12:
                    better = False
            if better:
                merged[k] = arr.tolist()
        elif k not in merged:
            fallback = center_layout(grid_layout(nv))
            fres = certify_candidate(nv, fallback)
            if fres is not None:
                merged[k] = fres[0].tolist()
            else:
                merged[k] = fallback.tolist()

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
        if k in merged:
            out[k] = merged[k]
        elif res is not None:
            out[k] = center_layout(res[0]).tolist()
        else:
            out[k] = center_layout(grid_layout(nv)).tolist()
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if n <= 1:
        write_output(n, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and (not np.isfinite(best_side) or res[1] < best_side - 1e-12):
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

    if n <= LP_MAX_N and time_left() > 1.1:
        try:
            lp_res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if lp_res is not None and is_overlap_free(lp_res[0]):
                res = certify_candidate(n, lp_res[0])
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
        except Exception:
            pass

    b_compacted = []
    if n <= 600 and time_left() > 1.6:
        b_deadline = min(deadline - 0.9, time.time() + (0.9 if n <= 250 else 0.55))
        max_b_lp = 14 if n <= 120 else (9 if n <= 260 else (5 if n <= 500 else 3))
        attempts = 0

        def try_b_seed(seed):
            nonlocal best_layout, best_side, attempts
            if seed is None or attempts >= max_b_lp:
                return
            if time_left() < 1.0 or time.time() > b_deadline:
                return
            attempts += 1
            try:
                comp = lp_compact(seed, n, rng, randomize=0.0, max_outer=2 if n <= 350 else 1)
            except Exception:
                comp = None
            if comp is not None and is_overlap_free(comp[0]):
                b_compacted.append(comp[0])
                res = certify_candidate(n, comp[0])
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]

        m = math.isqrt(n)
        rem = n - m * m
        if rem > 0 and m >= 3:
            counts = choose_gap_counts(rem, m - 1)
            if counts is not None:
                aa, bb = counts
                g_values = [math.sqrt(2.0) - 1.0 + 0.02, math.sqrt(2.0) - 1.0 + 0.10]
                if n <= 220:
                    g_values += [0.50, 0.60]
                for g in g_values:
                    for ea in (math.pi / 4, -math.pi / 4):
                        if attempts >= max_b_lp or time_left() < 1.0 or time.time() > b_deadline:
                            break
                        try:
                            seed = make_grid_gap_seed(n, aa, bb, g, ea, rng)
                        except Exception:
                            seed = None
                        try_b_seed(seed)

        if time_left() > 1.0 and time.time() < b_deadline and attempts < max_b_lp:
            reps = 3 if n <= 180 else 1
            for _ in range(reps):
                if attempts >= max_b_lp or time_left() < 1.0 or time.time() > b_deadline:
                    break
                try:
                    seed = make_boundary_seed(n, rng)
                except Exception:
                    seed = None
                try_b_seed(seed)

        if time_left() > 1.0 and time.time() < b_deadline and attempts < max_b_lp:
            spacings = [1.0, 1.15, 1.30, 1.50]
            if n > 300:
                spacings = spacings[:2]
            for spacing in spacings:
                if attempts >= max_b_lp or time_left() < 1.0 or time.time() > b_deadline:
                    break
                try:
                    seed = make_checkerboard_seed(n, spacing, rng)
                except Exception:
                    seed = None
                try_b_seed(seed)

    seeds = list(b_compacted)

    if n >= 5 and time_left() > 1.2:
        try:
            corner_budget = 3.7 if n <= 700 else 2.5
            corner_deadline = min(deadline - 0.4, time.time() + corner_budget)
            extra = corner_pack_candidates(n, layouts, rng, corner_deadline)
            if extra:
                seeds.extend(extra)
        except Exception:
            pass

    if n >= 5 and time_left() > 1.35:
        try:
            shelf_budget = 0.55 if n <= 900 else 0.35
            shelf_deadline = min(deadline - 0.42, time.time() + shelf_budget)
            trials = 7 if n <= 500 else 4
            extra = oblique_shelf_seeds(
                n, best_layout, best_side, rng,
                max_trials=trials, deadline=shelf_deadline,
            )
            if extra:
                seeds.extend(extra)
        except Exception:
            pass

    if seeds:
        try:
            seeds = sorted(seeds, key=lambda s: layout_side(np.asarray(s, dtype=float)))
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

    if n >= 3 and time_left() > 1.05:
        try:
            for _ in range(2):
                if time_left() < 0.82:
                    break
                start = hinge_rotation_candidate(best_layout, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=40000)
                out = pbd_repair(
                    start, best_side * (1.0 - 0.0018), n, f2, s2, rng,
                    iters=95 if n < 400 else 55,
                )
                if out is not None:
                    res = certify_candidate(n, out[0])
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                if time_left() < 0.78:
                    break
                f2, s2 = neighbor_pairs(best_layout, radius=OPT_RADIUS + 0.9, max_pairs=40000)
                start = window_reconfigure_candidate(best_layout, n, f2, s2, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=40000)
                out = pbd_repair(
                    start, best_side * (1.0 - 0.0018), n, f2, s2, rng,
                    iters=85 if n < 400 else 50,
                )
                if out is not None:
                    res = certify_candidate(n, out[0])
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

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.35:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
    except Exception:
        pass

    res_final = certify_candidate(n, final)
    if res_final is not None:
        final = center_layout(res_final[0])
    else:
        final = center_layout(grid_layout(n))

    write_output(n, final)


if __name__ == "__main__":
    main()
