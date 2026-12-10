import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.20
START_TIME = time.time()

CHECK_RADIUS = 1.55
LP_RADIUS = 2.10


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


def best_global_rotation(layout, coarse=64, fine=18):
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
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_side - 1e-13:
                best_side, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_side - 1e-13:
            best_side, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=CHECK_RADIUS, max_pairs=300000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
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
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                       max_pairs=300000)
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
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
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


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)

    if all_pairs is None:
        all_pairs = (n <= 180)

    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=LP_RADIUS,
                                       max_pairs=250000)
        if len(first) == 0:
            if n <= 350:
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

    data = np.concatenate([
        -sgn * a_sel[:, 0],
        -sgn * a_sel[:, 1],
        sgn * a_sel[:, 0],
        sgn * a_sel[:, 1],
    ])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)),
                        shape=(P, 2 * n + 1))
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

    A_cont = coo_matrix((data_c, (row_c, col_c)),
                        shape=(C, 2 * n + 1))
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
        if time_left() < 0.12:
            break
        res = lp_solve(cur, n, rng, randomize=randomize,
                       all_pairs=(n <= 180))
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
            pts.append([col_starts[j] + 0.5,
                        row_starts[k] + 0.5, ang])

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
            pts.append([rng.uniform(0.0, span),
                        rng.uniform(0.0, span),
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

    seeds_a = [1, 2, 3, 4, 5, 6, 8, 10, r,
               (r + 1) // 2, int(math.ceil(r / float(limit)))]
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


def shrink_relax(base, target, rng, max_iter=80, heat=0.0):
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

        a = clamp_to_square(a, target)
        if a is None:
            return None

        if heat > 0.0 and it % 4 == 0:
            k = max(1, len(a) // 20)
            k = min(k, len(a))
            idx = rng.choice(len(a), size=k, replace=False)
            decay = max(0.0, 1.0 - it / float(max_iter))
            a[idx, 2] += rng.normal(0.0, heat * decay, size=len(idx))
            a = wrap_angles(a)

        first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                       max_pairs=250000)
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
        delta = -max_sep[ids]
        delta = np.minimum(delta, 1.5)

        f1 = first[ids]
        f2 = second[ids]
        disp = np.zeros((len(a), 2), dtype=float)
        for d in range(2):
            disp[:, d] = (
                np.bincount(f1, weights=0.5 * delta * v[:, d],
                            minlength=len(a)) -
                np.bincount(f2, weights=0.5 * delta * v[:, d],
                            minlength=len(a))
            )
        deg = (np.bincount(f1, minlength=len(a)) +
               np.bincount(f2, minlength=len(a)))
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


def random_seed_in_side(n, side, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    cells = [(r, c) for r in range(w) for c in range(w)]
    rng.shuffle(cells)
    spacing = float(side) / float(w)
    arr = np.zeros((n, 3), dtype=float)
    for i, (r, c) in enumerate(cells[:n]):
        arr[i, 0] = (c + 0.5) * spacing - 0.5 * side
        arr[i, 1] = (r + 0.5) * spacing - 0.5 * side
        if rng.random() < 0.70:
            arr[i, 2] = 0.0 if rng.random() < 0.5 else math.pi / 4.0
        else:
            arr[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
    return center_layout(wrap_angles(arr))


def point_overlap_cost(x, y, th, arr):
    if arr is None or len(arr) == 0:
        return 0.0
    xj = arr[:, 0]
    yj = arr[:, 1]
    thj = arr[:, 2]
    c = math.cos(th)
    s = math.sin(th)
    cj = np.cos(thj)
    sj = np.sin(thj)
    dx = x - xj
    dy = y - yj

    seps = []
    for ux, uy in ((c, s), (-s, c)):
        dui = ux * c + uy * s
        dvi = -ux * s + uy * c
        duj = ux * cj + uy * sj
        dvj = -ux * sj + uy * cj
        H = 0.5 * (abs(dui) + abs(dvi) + abs(duj) + abs(dvj))
        dot = dx * ux + dy * uy
        seps.append(np.abs(dot) - H)

    for ux, uy in ((cj, sj), (-sj, cj)):
        dui = ux * c + uy * s
        dvi = -ux * s + uy * c
        duj = ux * cj + uy * sj
        dvj = -ux * sj + uy * cj
        H = 0.5 * (abs(dui) + abs(dvi) + abs(duj) + abs(dvj))
        dot = dx * ux + dy * uy
        seps.append(np.abs(dot) - H)

    max_sep = np.maximum.reduce(seps)
    ov = np.maximum(0.0, -max_sep)
    return float(np.sum(ov * ov))


def total_overlap_cost(a):
    n = len(a)
    if n <= 1:
        return 0.0
    total = 0.0
    for i in range(n - 1):
        total += point_overlap_cost(a[i, 0], a[i, 1], a[i, 2], a[i + 1:])
    return float(total)


def anneal_to_target(base, target, rng, steps, T0=0.01):
    a = center_layout(wrap_angles(np.asarray(base, dtype=float).copy()))
    n = len(a)
    if n <= 1:
        return a
    cur = layout_side(a)
    if cur > target and cur > 1e-15:
        a[:, :2] *= target / cur
    a = clamp_to_square(a, target)
    if a is None:
        return None

    half = 0.5 * float(target)
    total = total_overlap_cost(a)
    if total <= 1e-18 and is_overlap_free(a, 1e-8):
        return center_layout(wrap_angles(a))

    others = []
    for i in range(n):
        others.append(np.r_[0:i, i + 1:n].astype(int))

    best_a = a.copy()
    best_cost = total
    base_temp = float(T0) if T0 is not None else 0.01
    if base_temp <= 0.0:
        base_temp = 0.01

    for step in range(int(steps)):
        if (step & 127) == 0 and time_left() < 0.05:
            break

        cool = 1.0 - step / float(max(1, steps))
        temp = base_temp * (cool * cool) + 1e-7

        i = int(rng.integers(n))
        ids = others[i]
        old_cost = point_overlap_cost(a[i, 0], a[i, 1], a[i, 2], a[ids])

        ox, oy, oth = float(a[i, 0]), float(a[i, 1]), float(a[i, 2])
        r = rng.random()
        if r < 0.58:
            sigma = (0.008 + 0.070 * cool) * max(1.0, target)
            nx = ox + rng.normal(0.0, sigma)
            ny = oy + rng.normal(0.0, sigma)
            nth = oth
        elif r < 0.91:
            nx = ox
            ny = oy
            nth = oth + rng.normal(0.0, 0.025 + 0.22 * cool)
        else:
            nth = oth + rng.normal(0.0, 0.35 + 0.65 * cool)
            h_tmp = 0.5 * (abs(math.cos(nth)) + abs(math.sin(nth)))
            if h_tmp > half + 1e-12:
                continue
            lo = -half + h_tmp
            hi = half - h_tmp
            nx = float(rng.uniform(lo, hi))
            ny = float(rng.uniform(lo, hi))

        h_new = 0.5 * (abs(math.cos(nth)) + abs(math.sin(nth)))
        if h_new > half + 1e-12:
            continue
        lo = -half + h_new
        hi = half - h_new
        if nx < lo:
            nx = lo
        elif nx > hi:
            nx = hi
        if ny < lo:
            ny = lo
        elif ny > hi:
            ny = hi

        new_cost = point_overlap_cost(nx, ny, nth, a[ids])
        delta = new_cost - old_cost
        if delta > 0.0:
            if rng.random() >= math.exp(-delta / temp):
                continue

        a[i, 0] = nx
        a[i, 1] = ny
        a[i, 2] = nth
        total += delta

        if total < best_cost - 1e-14:
            best_cost = total
            best_a = a.copy()
            if total <= 1e-16 and is_overlap_free(a, 1e-8):
                return center_layout(wrap_angles(a))

    return center_layout(wrap_angles(best_a))


def anneal_search(n, best_layout, best_side, accept, rng,
                  budget_seconds=1.35, max_attempts=12):
    if n <= 1 or n > 190:
        return best_side
    t_end = time.time() + max(0.15, float(budget_seconds))
    fracs = [0.04, 0.08, 0.13, 0.19, 0.26, 0.34, 0.44, 0.55]
    attempt = 0

    while (time_left() > 0.75 and time.time() < t_end and
           attempt < int(max_attempts)):
        gap = max(0.0, best_side - math.sqrt(n) * 1.0001)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-5:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - 0.002)
        target = max(target, math.sqrt(n) * 1.0001)
        if target >= best_side - 1e-7:
            target = best_side * 0.998

        if attempt % 7 == 6:
            base = random_seed_in_side(n, max(target, best_side * 0.995), rng)
        else:
            base = best_layout

        steps = int(min(70000, max(3500, 2200000.0 / max(1, n))))
        T0 = 0.006 if (attempt % 4 == 3) else (0.018 if attempt < 3 else 0.010)
        cand = anneal_to_target(base, target, rng, steps, T0=T0)
        if cand is not None:
            cand = center_layout(wrap_angles(cand))
            side_c = layout_side(cand)
            if (side_c < best_side - 1e-8 and
                    is_overlap_free(cand, 1e-7)):
                if accept(cand):
                    best_side = side_c
                    best_layout = cand
                    if time_left() > 0.55:
                        res = lp_compact(cand, n, rng, randomize=0.22,
                                         max_outer=2)
                        if res is not None and res[1] < best_side - 1e-9:
                            if accept(res[0]):
                                best_side = res[1]
                                best_layout = res[0]
            else:
                if time_left() > 0.55:
                    iters = 80 if n <= 80 else 55
                    rep = shrink_relax(cand, target, rng,
                                       max_iter=iters,
                                       heat=0.0015 if (attempt % 3 == 0) else 0.0)
                    if rep is not None and is_overlap_free(rep, 1e-7):
                        side_r = layout_side(rep)
                        if side_r < best_side - 1e-8 and accept(rep):
                            best_side = side_r
                            best_layout = rep

        attempt += 1
        if time_left() < 0.80:
            break

    return best_side


def lns_reconstruct(base, target, rng, n, max_remove):
    a = center_layout(wrap_angles(np.asarray(base, dtype=float).copy()))
    cur = layout_side(a)
    if cur > target and cur > 1e-15:
        a[:, :2] *= target / cur
    a = clamp_to_square(a, target)
    if a is None:
        return None

    if n <= 6:
        k = max(1, n // 3)
    else:
        k = int(min(n - 1, max(2, max_remove)))
    if k <= 0:
        return None

    rem_idx = rng.choice(n, size=k, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[rem_idx] = False
    placed = a[keep].copy()
    removed = a[rem_idx].copy()

    half = 0.5 * float(target)
    trials = 90 if n <= 250 else (55 if n <= 700 else 35)

    for t in range(k):
        best_cost = float("inf")
        best = None
        for tr in range(trials + 1):
            if tr == 0 and t < len(removed):
                th = float(removed[t, 2])
                x0 = float(removed[t, 0])
                y0 = float(removed[t, 1])
            else:
                r = rng.random()
                if r < 0.50:
                    th = 0.0
                elif r < 0.86:
                    th = math.pi / 4.0
                else:
                    th = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
                if rng.random() < 0.25:
                    th += rng.normal(0.0, 0.12)
                x0 = None
                y0 = None

            h = 0.5 * (abs(math.cos(th)) + abs(math.sin(th)))
            if h > half + 1e-12:
                continue
            lo = -half + h
            hi = half - h

            if x0 is not None:
                x = min(max(x0, lo), hi)
                y = min(max(y0, lo), hi)
            elif len(placed) > 0 and rng.random() < 0.55:
                j = int(rng.integers(len(placed)))
                x = float(placed[j, 0] + rng.normal(0.0, 0.55))
                y = float(placed[j, 1] + rng.normal(0.0, 0.55))
                x = min(max(x, lo), hi)
                y = min(max(y, lo), hi)
            else:
                x = float(rng.uniform(lo, hi))
                y = float(rng.uniform(lo, hi))

            cost = point_overlap_cost(x, y, th, placed)
            if cost < best_cost:
                best_cost = cost
                best = (x, y, th)
                if best_cost <= 1e-16:
                    break

        if best is None:
            return None
        placed = np.vstack((placed, np.array([[best[0], best[1], best[2]]],
                                             dtype=float)))

    return center_layout(wrap_angles(placed))


def lns_search(n, best_layout, best_side, accept, rng,
               budget_seconds=1.20, max_attempts=10):
    if n <= 2:
        return best_side
    t_end = time.time() + max(0.15, float(budget_seconds))
    fracs = [0.04, 0.08, 0.13, 0.18, 0.25, 0.33, 0.42]
    attempt = 0

    while (time_left() > 0.75 and time.time() < t_end and
           attempt < int(max_attempts)):
        gap = max(0.0, best_side - math.sqrt(n) * 1.0001)
        frac = fracs[attempt % len(fracs)]
        if gap > 1e-5:
            target = best_side - gap * frac
        else:
            target = best_side * (1.0 - 0.002)
        target = max(target, math.sqrt(n) * 1.0001)
        if target >= best_side - 1e-7:
            target = best_side * 0.997

        max_remove = 3 + int(min(0.12 * n, 24.0))
        if n <= 20:
            max_remove = max(2, n // 4)

        cand = lns_reconstruct(best_layout, target, rng, n, max_remove)
        if cand is not None:
            iters = 100 if n <= 250 else (70 if n <= 700 else 45)
            rep = shrink_relax(cand, target, rng, max_iter=iters,
                               heat=0.0015 if (attempt % 4 == 0) else 0.0)
            if rep is not None and is_overlap_free(rep, 1e-7):
                side_r = layout_side(rep)
                if side_r < best_side - 1e-8 and accept(rep):
                    best_side = side_r
                    best_layout = rep
                    if time_left() > 0.58 and n <= 950:
                        res = lp_compact(rep, n, rng, randomize=0.20,
                                         max_outer=2)
                        if res is not None and res[1] < best_side - 1e-9:
                            if accept(res[0]):
                                best_side = res[1]
                                best_layout = res[0]

        attempt += 1
        if time_left() < 0.80:
            break

    return best_side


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
        fallback = center_layout(grid_layout(nv))
        merged[key] = fallback.tolist()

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

    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")

    if key in cached:
        res = certify_candidate(n, cached[key])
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
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    def accept(cand):
        nonlocal best_layout, best_side
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if len(arr) != n or not np.all(np.isfinite(arr)):
            return False
        if not is_overlap_free(arr, tol=1e-7):
            return False
        sd = layout_side(arr)
        if sd >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    LP_ENABLE = (n <= 900)

    try:
        if time_left() > 0.8:
            rot = best_global_rotation(best_layout,
                                       coarse=64 if n <= 400 else 48,
                                       fine=18 if n <= 400 else 12)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    m = math.isqrt(n)
    r = n - m * m

    if r > 0 and m >= 2 and time_left() > 0.45:
        for (a, b) in gap_counts(r, m)[:8]:
            if time_left() < 0.40:
                break
            S = 1.46
            T = S / (1.0 / a + 1.0 / b)
            predicted = m + T
            if predicted >= best_side - 1e-6:
                continue
            gx = T / a
            gy = T / b
            seed = make_gap_seed(n, m, r, a, b, gx, gy,
                                 math.pi / 4.0, rng, mode=0,
                                 neighbor_alpha=0.0)
            if seed is not None and is_overlap_free(seed, tol=5e-7):
                accept(seed)

    if LP_ENABLE and time_left() > 1.2 and r > 0 and m >= 2:
        if n <= 120:
            budget = 30
        elif n <= 300:
            budget = 22
        elif n <= 600:
            budget = 12
        else:
            budget = 8

        calls = 0
        counts = gap_counts(r, m)
        for (a, b) in counts:
            if calls >= budget or time_left() < 0.75:
                break
            for S in (1.45, 1.15, 0.95, 0.82):
                if calls >= budget or time_left() < 0.75:
                    break
                T = S / (1.0 / a + 1.0 / b)
                gx = T / a
                gy = T / b
                extra_angles = [math.pi / 4.0]
                if S <= 1.0:
                    extra_angles.append(0.0)
                for ea in extra_angles:
                    if calls >= budget or time_left() < 0.70:
                        break
                    mode = 0 if (calls % 3) != 2 else 1
                    alpha = 0.0
                    if S < 1.10 and (calls % 2) == 0:
                        alpha = 0.10
                    seed = make_gap_seed(n, m, r, a, b, gx, gy, ea,
                                         rng, mode=mode,
                                         neighbor_alpha=alpha)
                    if seed is None:
                        continue
                    calls += 1

                    if (is_overlap_free(seed, tol=5e-7) and
                            layout_side(seed) < best_side - 1e-8):
                        accept(seed)

                    res = lp_compact(seed, n, rng, randomize=0.35,
                                     max_outer=2)
                    if res is not None:
                        accept(res[0])

    if LP_ENABLE and time_left() > 0.8:
        res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
        if res is not None:
            accept(res[0])

    # New structural search: stochastic hard-penalty annealing on small n.
    if n <= 190 and time_left() > 2.15:
        budget = min(1.35, max(0.35, time_left() - 1.85))
        best_side = anneal_search(n, best_layout, best_side, accept, rng,
                                  budget_seconds=budget, max_attempts=10)

    # New structural search: large-neighborhood ruin-and-recreate for the
    # remaining n, plus a short second pass on small n if time remains.
    if time_left() > 2.05:
        budget = min(1.30, max(0.30, time_left() - 1.75))
        max_att = 8 if n > 190 else 5
        best_side = lns_search(n, best_layout, best_side, accept, rng,
                               budget_seconds=budget, max_attempts=max_att)

    # Shrink-shake-relax remains as an incumbent-safe local compactor.
    attempt = 0
    fracs = [0.06, 0.12, 0.20, 0.28, 0.36, 0.44, 0.52,
             0.62, 0.72, 0.82, 0.90]

    if n <= 190:
        max_attempts = 95
    elif n <= 500:
        max_attempts = 150
    else:
        max_attempts = 210

    while time_left() > 0.70 and attempt < max_attempts:
        attempt += 1

        low = math.sqrt(n) * 1.0001
        gap_total = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        target = best_side - gap_total * frac
        if target <= low:
            target = low + 1e-7
        if target >= best_side - 1e-10:
            target = best_side * 0.9998

        if attempt % 11 == 0:
            base = random_seed_in_side(n, best_side, rng)
        elif attempt % 3 == 0:
            base = perturb_layout(best_layout, rng,
                                  0.06 + 0.08 * rng.random())
        else:
            base = best_layout.copy()

        heat = 0.006 if (attempt % 2) == 0 else 0.0
        if n <= 250:
            iters = 100
        elif n <= 800:
            iters = 72
        else:
            iters = 48

        cand = shrink_relax(base, target, rng,
                            max_iter=iters, heat=heat)
        if cand is not None:
            if is_overlap_free(cand, tol=5e-7):
                if layout_side(cand) < best_side - 1e-8:
                    accept(cand)
                if LP_ENABLE and time_left() > 0.85:
                    res = lp_compact(cand, n, rng, randomize=0.25,
                                     max_outer=2)
                    if res is not None:
                        accept(res[0])

        if (attempt % 5 == 0 and LP_ENABLE and
                time_left() > 1.0 and n <= 600):
            base = perturb_layout(best_layout, rng, 0.12)
            res = lp_compact(base, n, rng, randomize=0.5,
                             max_outer=2)
            if res is not None:
                accept(res[0])

        if time_left() < 0.55:
            break

    try:
        if time_left() > 0.40:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 300 else 64,
                fine=32 if n <= 300 else 16,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    if LP_ENABLE and time_left() > 0.65:
        res = lp_compact(best_layout, n, rng, randomize=0.0,
                         max_outer=2)
        if res is not None:
            accept(res[0])

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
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
