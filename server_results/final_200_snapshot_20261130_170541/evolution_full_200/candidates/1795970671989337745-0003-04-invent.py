import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, linprog, minimize_scalar
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
STATS = {"phases": {}, "exceptions": []}

PROCESS_START = time.time()
WALL_BUDGET = 5.8
HARD_BUDGET = 7.8
LBFGS_MAX_N = 420


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 50:
        STATS["exceptions"].append({
            "phase": phase, "type": type(error).__name__, "message": str(error)[:240]
        })


def tracked(name, function):
    def wrapper(*args, **kwargs):
        started = time.time()
        stat = phase_stats(name)
        stat["calls"] += 1
        try:
            result = function(*args, **kwargs)
            if result is not None:
                stat["valid"] += 1
            return result
        except Exception as error:
            record_exception(name, error)
            raise
        finally:
            stat["seconds"] += time.time() - started
    wrapper.__name__ = name
    return wrapper


def instrument_primitives():
    names = (
        "row_stagger_seed", "supergrid_seed", "pinwheel_seed", "make_gap_seed",
        "lp_compact", "lbfgsb_search", "lb_shrink_iter", "shrink_relax",
        "ruin_recreate", "best_global_rotation", "perturb_layout",
        "rotate_contact_cluster", "morph_orientation_field",
        "mixed_lattice_seed", "penalty_compress",
    )
    for name in names:
        function = globals().get(name)
        if callable(function) and not getattr(function, "_tracked", False):
            wrapper = tracked(name, function)
            wrapper._tracked = True
            globals()[name] = wrapper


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
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def best_global_rotation(layout, coarse=64, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [i for i in range(cnum)
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12
              and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)),
                                  bounds=(a0 - span, a0 + span),
                                  method="bounded",
                                  options={"xatol": 1e-13, "maxiter": 40})
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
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
        order = sorted(range(H),
                       key=lambda i: (abs(i - (H - 1) / 2.0), i),
                       reverse=True)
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
            c = min(i + j, (k - 1 - i) + j,
                    i + (k - 1 - j), (k - 1 - i) + (k - 1 - j))
            return (c, rng.random())
        order = sorted(cells, key=corner_score)
    else:
        order = list(cells)
        rng.shuffle(order)
    holes = set(order[:min(q, len(order))])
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
        cells.sort(key=lambda ij: (abs(ij[0] - cx) + abs(ij[1] - cy),
                                   rng.random()))
    elif variant % 3 == 1:
        cells.sort(key=lambda ij: (-(abs(ij[0] - cx) + abs(ij[1] - cy)),
                                   rng.random()))
    else:
        cells.sort(key=lambda ij: (math.atan2(ij[0] - cx, ij[1] - cy),
                                   rng.random()))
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


def neighbor_pairs(layout, radius=1.55, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray")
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


def contact_components(layout, radius=1.55, max_pairs=90000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return []
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    parent = list(range(n))

    def find2(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(f.tolist(), s.tolist()):
        ri = find2(int(i))
        rj = find2(int(j))
        if ri != rj:
            parent[ri] = rj
    groups = {}
    for i in range(n):
        r = find2(i)
        groups.setdefault(r, []).append(i)
    return list(groups.values())


def rotate_contact_cluster(layout, rng, angle=None):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n < 3:
        return None
    try:
        comps = contact_components(a, radius=1.55,
                                   max_pairs=(50000 if n > 500 else 90000))
    except Exception:
        return None
    if not comps:
        return None
    limit_size = max(2, min(n - 1, int(0.78 * n)))
    cands = [c for c in comps if 2 <= len(c) <= limit_size]
    if not cands:
        return None
    cands.sort(key=len, reverse=True)
    top = cands[:min(6, len(cands))]
    idx = np.asarray(top[int(rng.integers(len(top)))], dtype=int)
    if angle is None:
        choices = (math.pi / 4.0, -math.pi / 4.0,
                   math.pi / 8.0, -math.pi / 8.0,
                   0.17, -0.17, 0.31, -0.31)
        angle = float(choices[int(rng.integers(len(choices)))])
    cx = float(np.mean(a[idx, 0]))
    cy = float(np.mean(a[idx, 1]))
    c, s = math.cos(angle), math.sin(angle)
    x = a[idx, 0] - cx
    y = a[idx, 1] - cy
    a[idx, 0] = cx + c * x - s * y
    a[idx, 1] = cy + s * x + c * y
    a[idx, 2] += angle
    return center_layout(wrap_angles(a))


def pair_data(a, first, second):
    P = len(first)
    if P == 0:
        return (np.zeros((0, 4), dtype=float),
                np.zeros((0, 4, 2), dtype=float),
                np.zeros((0, 4), dtype=float),
                np.zeros((0, 4), dtype=float))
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
    return sep, axes, dot_d, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    if n <= 300:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
    if len(first) == 0:
        return -1.0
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
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n
            or not np.all(np.isfinite(arr))):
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
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy)))
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy)))
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy)))
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy)))
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def clear_candidate(cand, selected):
    arr = np.asarray(selected, dtype=float)
    if arr.ndim != 2 or len(arr) == 0:
        return True
    sep = _batch_sep(np.array([float(cand[0])], dtype=float),
                     np.array([float(cand[1])], dtype=float),
                     np.array([float(cand[2])], dtype=float), arr)
    if sep.size == 0:
        return True
    return float(np.min(sep)) >= -1e-9


def mixed_lattice_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return center_layout(grid_layout(n))
    k += 1
    off = 0.5 * (k - 1)
    axis = []
    for i in range(k):
        for j in range(k):
            axis.append((float(i - off), float(j - off), 0.0))
    mode = int((int(variant) // 2) % 6)
    shift = 0.5 if (int(variant) % 2) else 0.0
    inv = 1.0 / math.sqrt(2.0)
    maxc = 0.5 * k + 0.80
    M = k + 2
    rot = []
    ang = -math.pi / 4.0 if mode == 4 else math.pi / 4.0
    for u in range(-M, M + 1):
        for v in range(-M, M + 1):
            uu = u + shift
            vv = v + shift
            x = (uu - vv) * inv
            y = (uu + vv) * inv
            if abs(x) <= maxc and abs(y) <= maxc:
                rot.append((x, y, ang))

    def rot_key(c):
        x, y, _ = c
        jit = 0.035 * float(rng.random())
        if mode == 0:
            return abs(x) + abs(y) + jit
        if mode == 1:
            return -x * y + 0.04 * (abs(x) + abs(y)) + jit
        if mode == 2:
            return abs(x - y) + 0.03 * (abs(x) + abs(y)) + jit
        if mode == 3:
            return -(abs(x) + abs(y)) + jit
        if mode == 4:
            return -x * y + jit
        return x + y + jit

    def axis_key(c):
        x, y, _ = c
        jit = 0.035 * float(rng.random())
        if mode == 0:
            return -(abs(x) + abs(y)) + jit
        if mode == 1:
            return x * y + jit
        if mode == 2:
            return -(abs(x - y)) + 0.05 * (abs(x) + abs(y)) + jit
        if mode == 3:
            return abs(x) + abs(y) + jit
        if mode == 4:
            return -x * y + jit
        return -(x + y) + jit

    ratios = (0.40, 0.40, 0.36, 0.30, 0.46, 0.38)
    r = int(round(n * ratios[mode]))
    r = max(0, min(n, r))

    rot_items = list(enumerate(rot))
    axis_items = list(enumerate(axis))
    rot_items.sort(key=lambda item: rot_key(item[1]))
    axis_items.sort(key=lambda item: axis_key(item[1]))

    selected = []
    sel_arr = np.zeros((0, 3), dtype=float)
    used = set()
    for idx, c in rot_items:
        if len(selected) >= r:
            break
        if clear_candidate(c, sel_arr):
            selected.append([c[0], c[1], c[2]])
            used.add(("r", idx))
            sel_arr = np.asarray(selected, dtype=float)
    for idx, c in axis_items:
        if len(selected) >= n:
            break
        if clear_candidate(c, sel_arr):
            selected.append([c[0], c[1], c[2]])
            used.add(("a", idx))
            sel_arr = np.asarray(selected, dtype=float)
    if len(selected) < n:
        extra = []
        for idx, c in rot_items:
            if ("r", idx) not in used:
                extra.append(("r", idx, c,
                              abs(c[0]) + abs(c[1]) + 0.05 * float(rng.random())))
        for idx, c in axis_items:
            if ("a", idx) not in used:
                extra.append(("a", idx, c,
                              abs(c[0]) + abs(c[1]) + 0.10 + 0.05 * float(rng.random())))
        extra.sort(key=lambda z: z[3])
        for typ, idx, c, _ in extra:
            if len(selected) >= n:
                break
            if clear_candidate(c, sel_arr):
                selected.append([c[0], c[1], c[2]])
                used.add((typ, idx))
                sel_arr = np.asarray(selected, dtype=float)
    if len(selected) != n:
        return None
    arr = np.asarray(selected, dtype=float)
    return center_layout(wrap_angles(arr))


def penalty_compress(base, n, rng, target_L, max_iter=60, stop_at=None):
    if time_left() < 0.05:
        return None
    if stop_at is not None and time.time() >= stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(base, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    target = float(target_L)
    if target <= 1e-9:
        return None
    first, second = _pair_list(a, n, radius=2.0, max_pairs=300000)
    if len(first) == 0 and n > 1:
        return None
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]
    lb = np.full(3 * n, -np.inf)
    ub = np.full(3 * n, np.inf)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    lb[0::3] = -1.5 * target
    ub[0::3] = 1.5 * target
    lb[1::3] = -1.5 * target
    ub[1::3] = 1.5 * target
    bounds_list = list(zip(lb, ub))
    best = None
    best_side = float("inf")
    total_iter = int(max(8, max_iter))
    for rho in (20.0, 200.0, 2000.0, 20000.0):
        if time_left() < 0.08:
            break
        if stop_at is not None and time.time() >= stop_at:
            break
        try:
            res = minimize(
                pack_penalty_grad, z,
                args=(n, first, second, 10.0 * rho, rho, target),
                method="L-BFGS-B", jac=True, bounds=bounds_list,
                options={"maxiter": total_iter, "maxfun": 2 * total_iter,
                         "ftol": 1e-12, "gtol": 1e-8},
            )
            z = res.x
        except Exception as error:
            record_exception("penalty_compress", error)
            break
        new = np.empty((n, 3), dtype=float)
        new[:, 0] = z[0::3]
        new[:, 1] = z[1::3]
        new[:, 2] = z[2::3]
        new = center_layout(wrap_angles(new))
        if not np.all(np.isfinite(new)):
            continue
        sd = layout_side(new)
        if sd < best_side and max_overlap_layout(new) <= 2e-5:
            best = new.copy()
            best_side = sd
        if is_overlap_free(new, tol=1e-7) and sd <= target + 5e-5:
            best = new.copy()
            best_side = sd
            break
        if n <= 160:
            f2, s2 = _pair_list(new, n, radius=2.0, max_pairs=250000)
            if len(f2):
                first, second = f2, s2
    if best is None:
        return None
    best = center_layout(wrap_angles(best))
    if not np.all(np.isfinite(best)):
        return None
    if max_overlap_layout(best) > 5e-7:
        return None
    if layout_side(best) > layout_side(a) + 1e-6:
        return None
    return best


def ruin_recreate(layout, n, rng, k=3, max_anchors=26):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if len(a) != n or n < 4:
        return None
    try:
        k = int(max(1, min(int(k), n - 2)))
        idx = np.asarray(rng.choice(n, size=k, replace=False), dtype=int)
    except Exception:
        return None
    keep = np.ones(n, dtype=bool)
    keep[idx] = False
    rest = a[keep].copy()
    pool = a[idx].copy()
    order = np.asarray(rng.permutation(k), dtype=int)
    ang_set = (0.0, math.pi / 4.0, -math.pi / 4.0,
               math.pi / 8.0, -math.pi / 8.0, 0.23, -0.23)

    for oi in order:
        th0 = float(pool[int(oi), 2])
        angles = [th0]
        for av in ang_set:
            if len(angles) >= 4:
                break
            if abs(av - th0) > 1e-6:
                angles.append(float(av))
        m = len(rest)
        if m == 0:
            rest = np.array([[0.0, 0.0, angles[0]]], dtype=float)
            continue
        if m <= max_anchors:
            anchors = np.arange(m)
        else:
            anchors = np.asarray(rng.choice(m, size=max_anchors, replace=False),
                                 dtype=int)
        thr = rest[:, 2]
        hr = 0.5 * (np.abs(np.cos(thr)) + np.abs(np.sin(thr)))
        mnx0 = float(np.min(rest[:, 0] - hr))
        mxx0 = float(np.max(rest[:, 0] + hr))
        mny0 = float(np.min(rest[:, 1] - hr))
        mxy0 = float(np.max(rest[:, 1] + hr))

        cand_x = []
        cand_y = []
        cand_t = []
        for j in anchors:
            cjx = float(rest[j, 0])
            cjy = float(rest[j, 1])
            cjt = float(rest[j, 2])
            ux, uy = math.cos(cjt), math.sin(cjt)
            vx, vy = -uy, ux
            for th in angles:
                ct = math.cos(th)
                st = math.sin(th)
                hiu = 0.5 * (abs(ct * ux + st * uy) + abs(-st * ux + ct * uy))
                hiv = 0.5 * (abs(ct * vx + st * vy) + abs(-st * vx + ct * vy))
                d1 = 0.5 + hiu
                d2 = 0.5 + hiv
                cand_x.extend((cjx + ux * d1, cjx - ux * d1,
                               cjx + vx * d2, cjx - vx * d2))
                cand_y.extend((cjy + uy * d1, cjy - uy * d1,
                               cjy + vy * d2, cjy - vy * d2))
                cand_t.extend((th, th, th, th))
        for th in angles[:2]:
            ct = math.cos(th)
            st = math.sin(th)
            hi = 0.5 * (abs(ct) + abs(st))
            for px in (mnx0 + hi, mxx0 - hi):
                for py in (mny0 + hi, mxy0 - hi):
                    cand_x.append(px)
                    cand_y.append(py)
                    cand_t.append(th)

        cx = np.asarray(cand_x, dtype=float)
        cy = np.asarray(cand_y, dtype=float)
        ct = np.asarray(cand_t, dtype=float)
        C = len(cx)
        if C == 0:
            break
        minsep = np.empty(C, dtype=float)
        for s0 in range(0, C, 64):
            s1 = min(C, s0 + 64)
            sep = _batch_sep(cx[s0:s1], cy[s0:s1], ct[s0:s1], rest)
            if sep.shape[1]:
                minsep[s0:s1] = np.min(sep, axis=1)
            else:
                minsep[s0:s1] = 1.0
        hc = 0.5 * (np.abs(np.cos(ct)) + np.abs(np.sin(ct)))
        nx0 = np.minimum(mnx0, cx - hc)
        nx1 = np.maximum(mxx0, cx + hc)
        ny0 = np.minimum(mny0, cy - hc)
        ny1 = np.maximum(mxy0, cy + hc)
        side = np.maximum(nx1 - nx0, ny1 - ny0)
        feas = minsep >= -1e-9
        if np.any(feas):
            score = np.where(feas, side, np.inf) + 1e-9 * (cx + cy)
            sel = int(np.argmin(score))
        else:
            sel = int(np.argmax(minsep))
        rest = np.vstack([rest, [cx[sel], cy[sel], ct[sel]]])
    return center_layout(wrap_angles(rest))


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0:3 * n:3]
    y = z[1:3 * n:3]
    th = z[2:3 * n:3]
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

        dproj_dth_i = np.where(kmax == 0, dx * vix + dy * viy,
                               np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0))
        dproj_dth_j = np.where(kmax == 2, dx * vjx + dy * vjy,
                               np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0))

        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)

        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)

        F += rho_ov * float(np.sum(e * e))
        gx = (gx + np.bincount(first, weights=gxi, minlength=n)
              + np.bincount(second, weights=-gxi, minlength=n))
        gy = (gy + np.bincount(first, weights=gyi, minlength=n)
              + np.bincount(second, weights=-gyi, minlength=n))
        gth = (gth + np.bincount(first, weights=gthi, minlength=n)
               + np.bincount(second, weights=gthj, minlength=n))

    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g


def _pair_list(a, n, radius=1.9, max_pairs=90000):
    if n <= 60:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0:
        if n <= 300:
            return np.triu_indices(n, 1)
        return np.array([], dtype=int), np.array([], dtype=int)
    return f, s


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


def lb_shrink_iter(a, n, rng, target_L, max_iter=60, stop_at=None):
    if time_left() < 0.28:
        return None
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(a, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    a_c = clamp_to_square(a, target_L)
    if a_c is None:
        return None

    first, second = _pair_list(a_c, n)
    if len(first) == 0 and n > 1:
        return None

    z = np.empty(3 * n)
    z[0::3] = a_c[:, 0]
    z[1::3] = a_c[:, 1]
    z[2::3] = a_c[:, 2]

    lb = np.full(3 * n, -np.inf)
    ub = np.full(3 * n, np.inf)
    lb[2::3] = -np.pi / 4.0
    ub[2::3] = np.pi / 4.0
    bounds_list = list(zip(lb, ub))

    rem = (stop_at - time.time()) if stop_at is not None else time_left()
    if rem <= 0.03:
        return None
    n_outer = min(int(max_iter), max(5, int(rem * 38.0)))
    if n > 250:
        n_outer = min(n_outer, 12)
    if n > 420:
        n_outer = min(n_outer, 8)

    for rho in (45.0, 450.0, 4500.0):
        if time_left() < 0.22:
            return None
        if stop_at is not None and time.time() > stop_at:
            return None
        try:
            res = minimize(
                pack_penalty_grad, z,
                args=(n, first, second, 10.0 * rho, rho, float(target_L)),
                method="L-BFGS-B", jac=True, bounds=bounds_list,
                options={"maxiter": n_outer, "maxfun": 2 * n_outer,
                         "ftol": 1e-13, "gtol": 1e-9},
            )
            z = res.x
            if len(first) <= 4000:
                a_check = np.empty((n, 3))
                a_check[:, 0] = z[0::3]
                a_check[:, 1] = z[1::3]
                a_check[:, 2] = z[2::3]
                f2, s2 = _pair_list(center_layout(a_check), n, radius=1.6)
                if len(f2) > 0:
                    first, second = f2, s2
        except Exception:
            return None

    new = np.empty((n, 3))
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if not np.all(np.isfinite(new)):
        return None
    if max_overlap_layout(new) > 5e-7:
        return None
    mnx, mxx, mny, mxy = geo_bounds(new)
    side = max(mxx - mnx, mxy - mny)
    if side > float(target_L) + 1e-5:
        return None
    return new


def lbfgsb_search(seed, n, rng, stop_at=None):
    if stop_at is None:
        stop_at = time.time() + max(0.40, time_left() - 0.30)
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    best = None
    best_side = float("inf")
    if is_overlap_free(a, tol=1e-6):
        best = a.copy()
        best_side = layout_side(a)
    cur = a.copy()
    cur_side = best_side if best is not None else layout_side(a)

    if n <= 60:
        n_outer = 8
    elif n <= 160:
        n_outer = 5
    elif n <= 320:
        n_outer = 3
    else:
        n_outer = 2

    for _ in range(n_outer):
        if time_left() < 0.42 or time.time() > stop_at:
            break
        found = False
        if n <= 40:
            fracs = (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99,
                     0.993, 0.997, 0.9990, 0.9997)
        elif n <= 150:
            fracs = (0.90, 0.94, 0.96, 0.98, 0.99, 0.993, 0.997,
                     0.9990, 0.9997)
        elif n <= 300:
            fracs = (0.993, 0.997, 0.9990, 0.9997)
        else:
            fracs = (0.995, 0.9990, 0.9997)
        for frac in fracs:
            if time_left() < 0.38 or time.time() > stop_at:
                break
            target = cur_side * frac
            cand = lb_shrink_iter(
                cur, n, rng, target,
                max_iter=(80 if n <= 40 else (42 if n <= 150 else 24)),
                stop_at=stop_at,
            )
            if cand is None:
                continue
            sd = layout_side(cand)
            if sd < cur_side - 1e-9:
                cur = cand
                cur_side = sd
                if sd < best_side - 1e-9 and is_overlap_free(cand, tol=1e-6):
                    best = cand.copy()
                    best_side = sd
                    found = True
                    break
        if not found:
            break
    return best


def shrink_relax(base, target, rng, max_iter=80, heat=0.0, stop_at=None):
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
    for it in range(max_iter):
        if time_left() < 0.03:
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
                return center_layout(wrap_angles(a))
            continue
        sep, axes, dot_d, _ = pair_data(a, first, second)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(first)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            if is_overlap_free(a, tol=5e-7):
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
            disp[:, d] = (np.bincount(f1, weights=0.5 * delta * v[:, d],
                                      minlength=len(a))
                          - np.bincount(f2, weights=0.5 * delta * v[:, d],
                                        minlength=len(a)))
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(f2, minlength=len(a))
        disp /= np.maximum(deg, 1)[:, None]
        step = 0.65 + 0.20 * rng.random()
        a[:, :2] += step * disp
        if it % 10 == 0:
            a[:, 0] += rng.normal(0.0, 0.0015, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0015, size=len(a))
    a = clamp_to_square(a, target)
    if a is not None and is_overlap_free(a, tol=5e-7):
        return center_layout(wrap_angles(a))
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


def clamp_movable_bounds(a, movable, bounds_list):
    if not bounds_list:
        return True
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    for axis, sign, target_ext in bounds_list:
        ext = sign * a[:, axis] + h
        bad = movable & (ext > target_ext + 1e-11)
        if np.any(bad):
            a[bad, axis] -= sign * (ext[bad] - target_ext)
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    for axis, sign, target_ext in bounds_list:
        ext = sign * a[:, axis] + h
        if np.any(movable & (ext > target_ext + 1e-8)):
            return False
    return True


def local_relax_cluster(layout, movable, rng, bounds_list=None, max_iter=24):
    a = np.asarray(layout, dtype=float).copy()
    n = len(a)
    mov = np.asarray(movable, dtype=bool)
    if n == 0 or not np.any(mov):
        return None
    if not clamp_movable_bounds(a, mov, bounds_list):
        return None
    step = 0.72
    for it in range(max_iter):
        if time_left() < 0.05:
            return None
        first, second = neighbor_pairs(a, radius=1.55, max_pairs=250000)
        if len(first):
            mask = mov[first] | mov[second]
            f1 = first[mask]
            f2 = second[mask]
        else:
            f1 = np.array([], dtype=int)
            f2 = np.array([], dtype=int)
        if len(f1) == 0:
            return a
        sep, axes, dot_d, _ = pair_data(a, f1, f2)
        kaxis = np.argmax(sep, axis=1)
        max_sep = sep[np.arange(len(f1)), kaxis]
        ov = max_sep < -1e-10
        if not np.any(ov):
            return a
        ids = np.nonzero(ov)[0]
        axis = axes[ids, kaxis[ids]]
        dot = dot_d[ids, kaxis[ids]]
        sgn = np.where(dot >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 0.8)
        f1o = f1[ids]
        f2o = f2[ids]
        m1 = mov[f1o]
        m2 = mov[f2o]
        both = m1 & m2
        w1 = np.where(both, 0.5, np.where(m1, 1.0, 0.0))
        w2 = np.where(both, 0.5, np.where(m2, 1.0, 0.0))
        disp = np.zeros((n, 2), dtype=float)
        for d in range(2):
            disp[:, d] = (np.bincount(f1o, weights=w1 * delta * v[:, d],
                                      minlength=n)
                          - np.bincount(f2o, weights=w2 * delta * v[:, d],
                                        minlength=n))
        den = (np.bincount(f1o, weights=w1, minlength=n)
               + np.bincount(f2o, weights=w2, minlength=n))
        st = step * (0.75 + 0.25 * rng.random())
        upd = st * disp[mov, :2] / np.maximum(den[mov], 1.0)[:, None]
        a[mov, 0] += upd[:, 0]
        a[mov, 1] += upd[:, 1]
        if not clamp_movable_bounds(a, mov, bounds_list):
            return None
        if it % 7 == 6:
            idx = np.nonzero(mov)[0]
            if len(idx):
                k = max(1, min(len(idx), max(1, len(idx) // 6)))
                sel = rng.choice(idx, size=k, replace=False)
                a[sel, 2] += rng.normal(0.0, 0.010, size=k)
                a = wrap_angles(a)
                if not clamp_movable_bounds(a, mov, bounds_list):
                    return None
    if clamp_movable_bounds(a, mov, bounds_list) and is_overlap_free(a, tol=5e-7):
        return a
    return None


def corner_evacuate(layout, rng, delta_frac=0.01, signs=None,
                    max_iter=None, band_depth=None):
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    n = len(arr)
    if n <= 1:
        return None
    old_side = layout_side(arr)
    if old_side <= 1e-12:
        return None
    if signs is None:
        sx = -1.0 if rng.random() < 0.5 else 1.0
        sy = -1.0 if rng.random() < 0.5 else 1.0
    else:
        sx, sy = float(signs[0]), float(signs[1])
    delta = max(1e-5, min(0.08 * old_side, float(delta_frac) * old_side))
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    extx = sx * arr[:, 0] + h
    exty = sy * arr[:, 1] + h
    maxx = float(np.max(extx))
    maxy = float(np.max(exty))
    tx = maxx - delta
    ty = maxy - delta
    oppx = float(np.max(-sx * arr[:, 0] + h))
    oppy = float(np.max(-sy * arr[:, 1] + h))
    if band_depth is None:
        band = max(2.2, min(6.0, 0.38 * old_side))
    else:
        band = max(2.0 * delta, float(band_depth))
    mov = (extx > maxx - band) | (exty > maxy - band)
    if not np.any(mov):
        return None
    shiftx = np.maximum(0.0, extx - tx)
    shifty = np.maximum(0.0, exty - ty)
    arr[mov, 0] -= sx * shiftx[mov]
    arr[mov, 1] -= sy * shifty[mov]
    bounds_list = [(0, sx, tx), (1, sy, ty), (0, -sx, oppx), (1, -sy, oppy)]
    if not clamp_movable_bounds(arr, mov, bounds_list):
        return None
    if max_iter is None:
        if n <= 260:
            max_iter = 28
        elif n <= 900:
            max_iter = 18
        else:
            max_iter = 12
    res = local_relax_cluster(arr, mov, rng, bounds_list=bounds_list,
                              max_iter=max_iter)
    if res is None:
        return None
    res = center_layout(wrap_angles(res))
    try:
        side = layout_side(res)
    except Exception:
        return None
    if (side < old_side - max(1e-7, 0.25 * delta)
            and is_overlap_free(res, tol=5e-7)):
        return res
    return None


def select_gaps(count, limit, rng, mode=0):
    if count <= 0 or limit <= 0:
        return []
    count = min(int(count), int(limit))
    if count >= limit:
        return list(range(limit))
    if mode == 1:
        vals = list(range(limit))
        rng.shuffle(vals)
        return sorted(vals[:count])
    arr = np.floor((np.arange(count) + 0.5) * limit / count).astype(int)
    res = []
    for v in arr:
        v = int(min(max(v, 0), limit - 1))
        if v not in res:
            res.append(v)
    while len(res) < count:
        cand = [i for i in range(limit) if i not in res]
        if not cand:
            break
        res.append(int(rng.choice(cand)))
    return sorted(res)


def make_gap_seed(n, m, r, a, b, gx, gy, extra_angle, rng,
                  mode=0, neighbor_alpha=0.0):
    limit = m - 1
    if m < 2 or limit < 1:
        return None
    a = max(1, min(int(a), limit))
    b = max(1, min(int(b), limit))
    if a * b < r:
        return None
    col_gaps = select_gaps(a, limit, rng, mode=mode)
    row_gaps = select_gaps(b, limit, rng, mode=mode)
    col_starts = []
    x = 0.0
    for j in range(m):
        col_starts.append(x)
        x += 1.0
        if j in col_gaps:
            x += gx
    row_starts = []
    y = 0.0
    for k in range(m):
        row_starts.append(y)
        y += 1.0
        if k in row_gaps:
            y += gy
    pts = []
    for j in range(m):
        for k in range(m):
            ang = 0.0
            if neighbor_alpha > 0.0:
                adj_col = (j in col_gaps) or ((j - 1) in col_gaps)
                adj_row = (k in row_gaps) or ((k - 1) in row_gaps)
                if adj_col and adj_row:
                    ang = neighbor_alpha if ((j + k) & 1) == 0 else -neighbor_alpha
            pts.append([col_starts[j] + 0.5, row_starts[k] + 0.5, ang])
    intersections = []
    for j in col_gaps:
        xc = col_starts[j] + 1.0 + gx / 2.0
        for k in row_gaps:
            yc = row_starts[k] + 1.0 + gy / 2.0
            intersections.append([xc, yc])
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        pts.append([xc, yc, extra_angle])
    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(0.0, span), rng.uniform(0.0, span),
                        rng.choice([0.0, math.pi / 4.0])])
    arr = np.array(pts[:n], dtype=float)
    return center_layout(wrap_angles(arr))


def gap_counts(r, m):
    if r <= 0 or m < 2:
        return []
    limit = m - 1
    cand = set()

    def add(a):
        a = int(a)
        if a < 1:
            return
        b = int(math.ceil(r / float(a)))
        if 1 <= a <= limit and 1 <= b <= limit:
            cand.add((a, b))

    seeds_a = [1, 2, 3, 4, 5, 6, 8, 10, r, (r + 1) // 2,
               int(math.ceil(r / float(limit)))]
    for a in seeds_a:
        add(a)
    for b in seeds_a:
        a = int(math.ceil(r / float(max(1, b))))
        if 1 <= a <= limit and 1 <= b <= limit:
            cand.add((a, b))
    for a in range(1, min(limit, max(2, int(math.isqrt(r)) + 2)) + 1):
        add(a)

    def score(ab):
        a, b = ab
        T = 1.50 / (1.0 / a + 1.0 / b)
        return (T, max(a, b), abs(a - b))

    return sorted(cand, key=score)[:12]


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if all_pairs is None:
        all_pairs = (n <= 140)
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=2.10, max_pairs=250000)
        if len(first) == 0:
            if n <= 250:
                first, second = np.triu_indices(n, 1)
            else:
                return None
    P = len(first)
    if P == 0:
        return center_layout(a), layout_side(a)
    sep, axes, dot_d, H = pair_data(a, first, second)
    valid = sep >= -1e-7
    if randomize > 0.0 and rng is not None and rng.random() < randomize:
        scores = rng.random(sep.shape)
        scores[~valid] = -1.0e9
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
    data = np.concatenate([-sgn * a_sel[:, 0], -sgn * a_sel[:, 1],
                           sgn * a_sel[:, 0], sgn * a_sel[:, 1]])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)
    th = a[:, 2]
    c = np.cos(th)
    s = np.sin(th)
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
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list,
                      method="highs")
    except Exception:
        return None
    if not res.success:
        return None
    new_arr = a.copy()
    new_arr[:, 0] = res.x[:n]
    new_arr[:, 1] = res.x[n:2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last = None
    for _ in range(max_outer):
        if time_left() < 0.15:
            break
        res = lp_solve(cur, n, rng, randomize=randomize,
                       all_pairs=(n <= 140))
        if res is None:
            break
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, layout_side(new)
        cur = new
        last = new
    if last is not None and is_overlap_free(last, tol=1e-6):
        return last, layout_side(last)
    return None


def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception:
        pass
    return {}


def _dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception:
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception:
        try:
            path.write_text(text)
        except Exception:
            pass


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)

    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = None

    res = certify_candidate(nv, arr) if arr is not None else None

    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
            changed = True
        else:
            out_val = old
    else:
        if key not in cache:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                if gr is not None:
                    out_val = center_layout(gr[0]).tolist()
                else:
                    out_val = g.tolist()
            except Exception:
                out_val = []
            cache[key] = out_val
            changed = True
        else:
            out_val = cache.get(key)

    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
            changed = True
        except Exception:
            out_val = []

    if changed:
        _dump_json(INCUMBENTS, cache)

    try:
        _dump_json(RESULT, {key: out_val})
    except Exception:
        pass
    STATS.update({
        "n": nv,
        "seed": int(os.environ.get("SEARCH_SEED", "0")),
        "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
        "best_side": layout_side(out_val) if out_val else None,
        "elapsed": time.time() - PROCESS_START,
    })
    _dump_json(STATS_PATH, STATS)


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    instrument_primitives()
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cold = os.environ.get("SEARCH_COLD_START") == "1"

    best_layout = None
    best_side = float("inf")

    if key in cache and not cold:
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
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n),
                    cache)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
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
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if (arr.ndim == 2 and arr.shape == (n, 3)
                    and np.all(np.isfinite(arr))):
                val = arr.tolist()
            else:
                val = center_layout(grid_layout(n)).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
        except Exception:
            pass
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception:
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
        phase_stats("accept")["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3):
            return False
        if not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            phase_stats("accept")["accepted"] += 1
            return True
        return False

    start_now = time.time()
    new_deadline = start_now + 0.35 * WALL_BUDGET
    new_seeds = []
    attempts = 0
    while time.time() < new_deadline and time_left() > 0.45 and attempts < 220:
        attempts += 1
        s = mixed_lattice_seed(n, rng, attempts - 1)
        if s is None:
            continue
        try:
            if not is_overlap_free(s, tol=1e-6):
                continue
        except Exception:
            continue
        new_seeds.append(s.copy())
        if accept(s):
            pass

    if new_seeds:
        try:
            new_seeds.sort(key=lambda a: layout_side(a))
        except Exception:
            pass
        top = new_seeds[:8]
        for seed in top:
            if time.time() >= new_deadline or time_left() < 0.55:
                break
            cur = seed.copy()
            cur_side = layout_side(cur)
            fracs = (0.999, 0.997, 0.994, 0.990, 0.985, 0.978)
            for frac in fracs:
                if time.time() >= new_deadline or time_left() < 0.55:
                    break
                low = math.sqrt(n) * 1.00005
                target = max(low, min(cur_side, best_side) * frac)
                if target >= best_side - 1e-10 and target >= cur_side - 1e-10:
                    target = max(low, cur_side * 0.9995)
                stop_at = min(new_deadline,
                              time.time() + max(0.18, min(0.55, time_left() * 0.28)))
                cand = penalty_compress(
                    cur, n, rng, target,
                    max_iter=(80 if n <= 60 else (52 if n <= 150 else 34)),
                    stop_at=stop_at,
                )
                if cand is not None:
                    if accept(cand):
                        pass
                    sd = layout_side(cand)
                    if sd < cur_side - 1e-9:
                        cur = cand
                        cur_side = sd
                if time.time() >= new_deadline:
                    break
            if time.time() < new_deadline and time_left() > 0.55:
                target = max(math.sqrt(n) * 1.00005, cur_side * 0.995)
                stop_at = min(new_deadline, time.time() + 0.35)
                rep = shrink_relax(cur, target, rng, max_iter=60,
                                   heat=0.004, stop_at=stop_at)
                if rep is not None:
                    accept(rep)

    while time.time() < new_deadline and time_left() > 0.40 and attempts < 600:
        attempts += 1
        s = mixed_lattice_seed(n, rng, attempts)
        if s is None:
            continue
        try:
            if not is_overlap_free(s, tol=1e-6):
                continue
        except Exception:
            continue
        if accept(s):
            pass
        if time_left() > 0.60 and time.time() < new_deadline:
            target = max(math.sqrt(n) * 1.0001, layout_side(s) * 0.998)
            stop_at = min(new_deadline, time.time() + 0.25)
            cand = penalty_compress(s, n, rng, target, max_iter=24,
                                    stop_at=stop_at)
            if cand is not None:
                accept(cand)

    diverse = [best_layout.copy()]

    def add_seed(s, accept_valid=True):
        if s is None:
            return
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            return
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return
        if not is_overlap_free(arr, tol=5e-7):
            return
        phase_stats("seed_ingest")["calls"] += 1
        phase_stats("seed_ingest")["valid"] += 1
        if len(diverse) < 20:
            diverse.append(arr.copy())
        if accept_valid:
            accept(arr)

    nvar = 3 if n <= 150 else 2
    for v in range(nvar):
        add_seed(row_stagger_seed(n, rng, v))
        add_seed(supergrid_seed(n, rng, v))
    for v in range(2 if n <= 320 else 1):
        add_seed(pinwheel_seed(n, rng, v))

    m = math.isqrt(n)
    r = n - m * m
    if r > 0 and m >= 2 and time_left() > 1.0:
        try:
            counts = gap_counts(r, m)
            limit = 4 if n <= 120 else 2
            for gi, (a, b) in enumerate(counts[:limit]):
                factors = (1.32, 1.50) if n <= 80 else (1.45,)
                for tf in factors:
                    T = tf / (1.0 / a + 1.0 / b)
                    gx = max(1e-4, T / a)
                    gy = max(1e-4, T / b)
                    ang = math.pi / 4.0 if (gi % 2 == 0) else -math.pi / 4.0
                    alpha = math.pi / 4.0 if (n <= 120 and (gi % 3) == 2) else 0.0
                    add_seed(make_gap_seed(n, m, r, a, b, gx, gy, ang, rng,
                                           mode=gi % 2,
                                           neighbor_alpha=alpha))
        except Exception as error:
            record_exception("gap_seed", error)

    if time_left() > 1.0:
        for _ in range(2 if n <= 120 else 1):
            add_seed(perturb_layout(best_layout, rng,
                                    0.08 + 0.12 * rng.random()))

    try:
        diverse.sort(key=lambda a: layout_side(a))
    except Exception:
        pass

    attempts = 0
    max_attempts = 24 if n <= 80 else (16 if n <= 150 else 10)
    while time_left() > 0.72 and attempts < max_attempts:
        attempts += 1
        low = math.sqrt(n) * 1.00005
        gap_total = max(0.0, best_side - low)
        frac_table = (0.010, 0.020, 0.035, 0.055, 0.080,
                      0.120, 0.180, 0.260, 0.360, 0.500)
        frac = frac_table[attempts % len(frac_table)]
        if gap_total > 1e-10:
            target = best_side - gap_total * frac
        else:
            target = best_side * 0.9995
        target = max(low, min(best_side * 0.9995, target))
        if target >= best_side - 1e-10:
            target = best_side * 0.9995

        if attempts % 4 == 0 and len(diverse) > 1:
            base = diverse[(attempts // 4) % len(diverse)].copy()
        elif attempts % 3 == 0:
            base = perturb_layout(best_layout, rng,
                                  0.06 + 0.10 * rng.random())
        else:
            base = best_layout.copy()

        stop_at = time.time() + max(0.22, min(0.75, time_left() * 0.30))
        cand = penalty_compress(
            base, n, rng, target,
            max_iter=(70 if n <= 60 else (46 if n <= 150 else 30)),
            stop_at=stop_at,
        )
        if cand is not None:
            accept(cand)
        else:
            rep = shrink_relax(
                base, target, rng,
                max_iter=(70 if n <= 150 else 44),
                heat=0.004 if attempts % 2 == 0 else 0.0,
                stop_at=stop_at,
            )
            if rep is not None:
                accept(rep)

        if attempts % 5 == 0 and len(diverse) > 1 and time_left() > 0.70:
            seed = diverse[attempts % len(diverse)]
            stop_at = time.time() + max(0.22, min(0.60, time_left() * 0.25))
            cand2 = penalty_compress(
                seed, n, rng, max(low, best_side * 0.995),
                max_iter=30, stop_at=stop_at,
            )
            if cand2 is not None:
                accept(cand2)

    if n <= 200 and time_left() > 1.0:
        try:
            res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if res is not None:
                accept(res[0])
        except Exception as error:
            record_exception("lp_compact", error)

    if time_left() > 0.35:
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=96 if n <= 300 else 48,
                fine=24 if n <= 300 else 10,
            )
            accept(rot)
        except Exception as error:
            record_exception("best_global_rotation", error)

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
        final = center_layout(grid_layout(n))
    else:
        final = center_layout(wrap_angles(res[0]))

    write_state(n, final, cache)


def main():
    try:
        run_algorithm()
    except Exception as error:
        record_exception("run_algorithm", error)
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            write_state(n, center_layout(grid_layout(n)), cache)
        except Exception:
            pass


if __name__ == "__main__":
    main()
