import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")

STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 6.80
HARD_BUDGET = 8.35

# The first part of the wall clock is reserved for genuinely new structural
# primitives before legacy local search is allowed to run.
NOVEL_FRACTION = 0.38


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append(
            {
                "phase": phase,
                "type": type(error).__name__,
                "message": str(error)[:240],
            }
        )


def tracked_phase(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            started = time.time()
            stat = phase_stats(name)
            stat["calls"] += 1
            try:
                out = fn(*args, **kwargs)
                if out is not None:
                    stat["valid"] += 1
                return out
            except Exception as error:
                record_exception(name, error)
                return None
            finally:
                stat["seconds"] += time.time() - started

        wrapper.__name__ = name
        return wrapper

    return deco


# --------------------------------------------------------------------------- #
# geometry core
# --------------------------------------------------------------------------- #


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
    return float(
        max(
            np.max(xr + h) - np.min(xr - h),
            np.max(yr + h) - np.min(yr - h),
        )
    )


@tracked_phase("best_global_rotation")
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
        i
        for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[imin])
    best_val = float(sides[imin])
    for idx in minima[: min(len(minima), 8)]:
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
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(
        best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True
    ):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


# --------------------------------------------------------------------------- #
# separation kernels / certification
# --------------------------------------------------------------------------- #


def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception as error:
        record_exception("neighbor_pairs", error)
        pairs = None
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
        return (
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4, 2), dtype=float),
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4), dtype=float),
        )
    x, y, th = a[:, 0], a[:, 1], a[:, 2]
    c, s = np.cos(th), np.sin(th)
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
    return np.abs(dot_d) - H, axes, dot_d, H


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    if n <= 260:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=1.75, max_pairs=300000)
        if len(first) == 0:
            first, second = np.triu_indices(n, 1)
    sep, _, _, _ = pair_data(a, first, second)
    overlap = np.maximum(0.0, -np.max(sep, axis=1))
    return float(np.max(overlap)) if len(overlap) else -1.0


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) != n
        or not np.all(np.isfinite(arr))
    ):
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
        0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy))
    )
    t2 = np.abs(dx * vix + dy * viy) - (
        0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy))
    )
    t3 = np.abs(dx * ujx + dy * ujy) - (
        0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy))
    )
    t4 = np.abs(dx * vjx + dy * vjy) - (
        0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy))
    )
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))


def _candidate_fit(cand_arr, chosen):
    c = np.asarray(cand_arr, dtype=float)
    if c.ndim != 2 or len(c) == 0:
        return np.zeros(0, dtype=bool)
    if len(chosen) == 0:
        return np.ones(len(c), dtype=bool)
    sep = _batch_sep(c[:, 0], c[:, 1], c[:, 2], np.asarray(chosen, dtype=float))
    if sep.ndim != 2 or sep.shape[1] == 0:
        return np.ones(len(c), dtype=bool)
    return np.min(sep, axis=1) >= -1e-7


# --------------------------------------------------------------------------- #
# structural seeds
# --------------------------------------------------------------------------- #


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array(
        [[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float
    )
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
        order = sorted(
            range(H), key=lambda i: (abs(i - (H - 1) / 2.0), i), reverse=True
        )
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
        order = sorted(
            cells,
            key=lambda ij: (
                min(ij[0], ij[1], k - 1 - ij[0], k - 1 - ij[1]),
                -(ij[0] + ij[1]),
                rng.random(),
            ),
        )
    elif variant % 4 == 2:
        order = sorted(
            cells,
            key=lambda ij: (
                min(
                    ij[0] + ij[1],
                    (k - 1 - ij[0]) + ij[1],
                    ij[0] + (k - 1 - ij[1]),
                    (k - 1 - ij[0]) + (k - 1 - ij[1]),
                ),
                rng.random(),
            ),
        )
    else:
        order = list(cells)
        rng.shuffle(order)
    holes = set(order[: min(q, len(order))])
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
        cells.sort(key=lambda ij: (abs(ij[0] - cx) + abs(ij[1] - cy), rng.random()))
    elif variant % 3 == 1:
        cells.sort(key=lambda ij: (-(abs(ij[0] - cx) + abs(ij[1] - cy)), rng.random()))
    else:
        cells.sort(key=lambda ij: (math.atan2(ij[0] - cx, ij[1] - cy), rng.random()))
    pts = []
    for i, j in cells[:n]:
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
        pts.append(
            [x, y, (ang + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0]
        )
    return center_layout(wrap_angles(np.array(pts, dtype=float)))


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


def make_gap_seed(n, m, r, a, b, gx, gy, extra_angle, rng, mode=0, neighbor_alpha=0.0):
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
            intersections.append([xc, row_starts[k] + 1.0 + gy / 2.0])
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        pts.append([xc, yc, extra_angle])
    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append(
                [rng.uniform(0.0, span), rng.uniform(0.0, span), rng.choice([0.0, math.pi / 4.0])]
            )
    return center_layout(wrap_angles(np.array(pts[:n], dtype=float)))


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

    seeds_a = [1, 2, 3, 4, 5, 6, 8, 10, r, (r + 1) // 2, int(math.ceil(r / float(limit)))]
    for a in seeds_a:
        add(a)
    for b in seeds_a:
        add(int(math.ceil(r / float(max(1, b)))))
    for a in range(1, min(limit, max(2, int(math.isqrt(r)) + 2)) + 1):
        add(a)

    def score(ab):
        a, b = ab
        return (1.50 / (1.0 / a + 1.0 / b), max(a, b), abs(a - b))

    return sorted(cand, key=score)[:12]


# --------------------------------------------------------------------------- #
# shared structural primitives: corner profiles + rotated lattice + fill
# --------------------------------------------------------------------------- #


def tri_num(t):
    t = int(t)
    return t * (t + 1) // 2


def _corner_profile_raw(C, prof, sx, sy):
    """All cells of a corner profile, measured from a corner at (sx*C, sy*C)."""
    C = float(C)
    out = []
    for j, w in enumerate(prof):
        yy = sy * (C - float(j))
        for i in range(int(max(0, w))):
            xx = sx * (C - float(i))
            out.append([xx, yy, 0.0])
    return np.asarray(out, dtype=float).reshape(-1, 3)


def _rotated_lattice_all(P, Q, theta):
    P = int(max(0, P))
    Q = int(max(0, Q))
    if P <= 0 or Q <= 0:
        return np.zeros((0, 3), dtype=float)
    cth = math.cos(float(theta))
    sth = math.sin(float(theta))
    ux, uy = cth, sth
    vx, vy = -sth, cth
    out = []
    for p in range(P):
        for q in range(Q):
            a = float(p) - 0.5 * (P - 1)
            b = float(q) - 0.5 * (Q - 1)
            x = a * ux + b * vx
            y = a * uy + b * vy
            out.append([x, y, float(theta)])
    return np.asarray(out, dtype=float).reshape(-1, 3)


def _rotated_lattice_cells(C, P, Q, theta, order):
    arr = _rotated_lattice_all(P, Q, theta)
    if len(arr) == 0:
        return arr
    h = 0.5 * (abs(math.cos(float(theta))) + abs(math.sin(float(theta))))
    ok = (np.abs(arr[:, 0]) + h <= C + 0.5 + 1e-9) & (
        np.abs(arr[:, 1]) + h <= C + 0.5 + 1e-9
    )
    arr = arr[ok]
    if len(arr) == 0:
        return arr
    radius = arr[:, 0] * arr[:, 0] + arr[:, 1] * arr[:, 1]
    if order == 1:
        arr = arr[np.argsort(radius)]
    elif order == 2:
        arr = arr[np.argsort(-radius)]
    return arr


def _grid_fill_cells(C, fill_mode):
    """Axis-aligned integer-lattice holes inside a container of half side C+0.5."""
    C = float(C)
    if C < -1e-9:
        return np.zeros((0, 3), dtype=float)
    kmax = int(math.floor(2.0 * C + 1e-9))
    vals = set()
    for i in range(kmax + 1):
        for s in (-1.0, 1.0):
            v = s * (C - float(i))
            if abs(v) <= C + 1e-9:
                vals.add(round(v, 9))
    if not vals:
        return np.zeros((0, 3), dtype=float)
    vals = sorted(vals)
    scored = []
    for x in vals:
        for y in vals:
            if fill_mode == 0:
                score = abs(x) + abs(y)
            elif fill_mode == 1:
                score = -(abs(x) + abs(y))
            elif fill_mode == 2:
                score = x * x + y * y
            else:
                score = -(x * x + y * y)
            scored.append((score, x, y))
    scored.sort(key=lambda z: z[0])
    return np.asarray([[z[1], z[2], 0.0] for z in scored], dtype=float)


def _grid_fill_candidates(C, step):
    """Candidates on a (possibly half-integer) grid, in the corner-diamond style."""
    C = float(C)
    step = float(step)
    if C < -1e-9 or step <= 0.0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    nmax = int(math.floor(2.0 * C / step)) + 2
    vals = np.arange(max(1, nmax), dtype=float) * step
    xs = np.concatenate((-C + vals, C - vals))
    xs = np.unique(np.round(xs, 10))
    xs = xs[(xs >= -C - 1e-9) & (xs <= C + 1e-9)]
    if len(xs) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    cx = X.ravel()
    cy = Y.ravel()
    good = (np.abs(cx) <= C + 1e-9) & (np.abs(cy) <= C + 1e-9)
    return cx[good], cy[good]


def _select_fill_cells(cx, cy, need, fill_mode, rng, step):
    need = int(need)
    if need <= 0:
        return np.zeros((0, 3), dtype=float)
    if len(cx) < need:
        return None
    if fill_mode == 0:
        score = np.abs(cx) + np.abs(cy)
    elif fill_mode == 1:
        score = -(np.abs(cx) + np.abs(cy))
    elif fill_mode == 2:
        score = np.maximum(np.abs(cx), np.abs(cy))
    else:
        score = rng.random(len(cx))
    order = np.argsort(score)
    if step >= 1.0 - 1e-9:
        sel = order[:need]
        return np.column_stack(
            [cx[sel], cy[sel], np.zeros(need, dtype=float)]
        )
    selected = []
    for oi in order:
        if len(selected) >= need:
            break
        if selected:
            sel_arr = np.asarray(selected, dtype=float)
            sep2 = _batch_sep(
                np.array([cx[oi]]),
                np.array([cy[oi]]),
                np.array([0.0]),
                sel_arr,
            )
            if np.min(sep2) < -1e-7:
                continue
        selected.append([float(cx[oi]), float(cy[oi]), 0.0])
    if len(selected) == need:
        return np.asarray(selected, dtype=float)
    return None


def corner_diag_base(C, arms, r, s, sign):
    profiles = tuple(
        tuple(range(int(t), 0, -1)) if int(t) > 0 else ()
        for t in arms
    )
    theta = math.pi / 4.0 if sign >= 0 else -math.pi / 4.0
    signs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    pieces = []
    for prof, (sx, sy) in zip(profiles, signs):
        cells = _corner_profile_raw(C, prof, sx, sy)
        if len(cells):
            pieces.append(cells)
    lat = _rotated_lattice_all(int(r), int(s), theta)
    if len(lat):
        pieces.append(lat)
    if pieces:
        return np.vstack(pieces)
    return np.zeros((0, 3), dtype=float)


def corner_diag_fits(C, arms, r, s, sign, tol=1e-7):
    arr = corner_diag_base(C, arms, r, s, sign)
    if len(arr) == 0:
        return True
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    half = float(C) + 0.5
    if np.any(np.abs(arr[:, 0]) + h > half + tol) or np.any(
        np.abs(arr[:, 1]) + h > half + tol
    ):
        return False
    if len(arr) > 1:
        sep = _batch_sep(arr[:, 0], arr[:, 1], arr[:, 2], arr)
        m = len(arr)
        sep[np.arange(m), np.arange(m)] = 1.0e9
        if np.min(sep) < -tol:
            return False
    return True


def corner_diag_build(n, arms, r, s, sign, rng, fill_mode=0):
    arms = tuple(int(a) for a in arms)
    r = int(r)
    s = int(s)
    n = int(n)
    if any(a < 0 for a in arms) or r < 0 or s < 0:
        return None
    base_count = sum(tri_num(a) for a in arms) + r * s
    if base_count > n:
        return None
    maxarm = max(arms) if arms else 0
    hi = max(
        2.0,
        maxarm + 1.0,
        0.70710678118 * (r + s) + 2.0,
        math.sqrt(max(1, n)) + 2.0,
    )
    for _ in range(8):
        if corner_diag_fits(hi, arms, r, s, sign):
            break
        hi = hi * 1.3 + 1.0
    if not corner_diag_fits(hi, arms, r, s, sign):
        return None
    lo = 0.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if corner_diag_fits(mid, arms, r, s, sign):
            hi = mid
        else:
            lo = mid
    C = hi
    for attempt in range(12):
        arr = corner_diag_base(C, arms, r, s, sign)
        need = n - len(arr)
        if need < 0:
            return None
        if need == 0:
            out = center_layout(wrap_angles(arr))
            if len(out) == n and is_overlap_free(out, tol=1e-6):
                return out
        else:
            step = 0.5 if (need > 3 or attempt % 2 == 0) else 1.0
            cx, cy = _grid_fill_candidates(C, step)
            if len(arr) and len(cx):
                sep = _batch_sep(cx, cy, np.zeros(len(cx)), arr)
                keep = np.min(sep, axis=1) >= -1e-7
                cx = cx[keep]
                cy = cy[keep]
            if len(cx) >= need:
                fm = (int(fill_mode) + attempt) % 4
                selected = _select_fill_cells(cx, cy, need, fm, rng, step)
                if selected is not None:
                    out = (
                        np.vstack([arr, selected])
                        if len(arr)
                        else selected
                    )
                    out = center_layout(wrap_angles(out))
                    if len(out) == n and is_overlap_free(out, tol=1e-6):
                        return out
        C += 0.35
    return None


def diag_options(D):
    D = int(max(0, D))
    if D <= 0:
        return [(0, 0)]
    best = []
    maxdim = min(18, int(math.sqrt(max(1, D))) + 5)
    for r in range(0, maxdim + 1):
        for s in range(0, maxdim + 1):
            prod = r * s
            if prod <= D:
                rem = D - prod
                if prod == 0 and rem > 0:
                    score = rem * 3.0 + 0.5
                else:
                    score = rem * 2.0 + abs(r - s) * 0.05
                best.append((score, r, s))
    best.sort(key=lambda z: z[0])
    out = []
    seen = set()
    for score, r, s in best:
        if (r, s) in seen:
            continue
        seen.add((r, s))
        out.append((int(r), int(s)))
        if len(out) >= 12:
            break
    return out


def corner_diag_templates(n, rng):
    cand = []

    def add(arms, r, s, sign):
        A = sum(tri_num(a) for a in arms)
        q = A + int(r) * int(s)
        if q > n:
            return
        filler = n - q
        if filler > 22:
            return
        maxarm = max(arms) if arms else 0
        diag_half = 0.35355339059 * (int(r) + int(s) - 2) + 0.70710678
        heur = filler * 0.6 + max(
            maxarm * 0.55, diag_half - 0.5, 0.0
        )
        cand.append((heur, tuple(int(a) for a in arms), int(r), int(s), int(sign)))

    for t in range(0, 9):
        arms = (t, t, t, t)
        A = 4 * tri_num(t)
        if A <= n:
            D = n - A
            for r, s in diag_options(D):
                add(arms, r, s, 1)
                add(arms, r, s, -1)

    for t in range(0, 9):
        for u in range(0, 9):
            if t == u:
                continue
            arms = (t, u, t, u)
            A = 2 * tri_num(t) + 2 * tri_num(u)
            if A <= n:
                D = n - A
                for r, s in diag_options(D)[:6]:
                    add(arms, r, s, 1)
                    add(arms, r, s, -1)
            arms = (t, 0, t, 0)
            A = 2 * tri_num(t)
            if A <= n:
                D = n - A
                for r, s in diag_options(D)[:5]:
                    add(arms, r, s, 1)
                    add(arms, r, s, -1)
            arms = (t, u, 0, 0)
            A = tri_num(t) + tri_num(u)
            if A <= n:
                D = n - A
                for r, s in diag_options(D)[:4]:
                    add(arms, r, s, 1)

    for t in range(0, 10):
        for u in range(0, 10):
            base = tri_num(t) + tri_num(u)
            if base > n:
                continue
            for v in range(0, 3):
                for w in range(0, 3):
                    A = base + tri_num(v) + tri_num(w)
                    if A > n:
                        continue
                    D = n - A
                    for r, s in diag_options(D)[:5]:
                        add((t, v, u, w), r, s, 1)
                        add((t, v, u, w), r, s, -1)

    for _ in range(220):
        arms = tuple(int(rng.integers(0, 9)) for _ in range(4))
        A = sum(tri_num(a) for a in arms)
        if A > n:
            continue
        D = n - A
        if D < 0:
            continue
        opts = diag_options(D)
        for r, s in opts[:4]:
            add(arms, r, s, 1 if rng.random() < 0.5 else -1)

    cand.sort(key=lambda z: z[0])
    uniq = []
    seen = set()
    for heur, arms, r, s, sign in cand:
        key = (arms, r, s, sign)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((arms, r, s, sign))
        if len(uniq) >= 240:
            break
    return uniq


def corner_diag_candidates(n, rng, deadline):
    stat = phase_stats("corner_diamond")
    templates = corner_diag_templates(n, rng)
    tried = set()
    idx = 0
    for arms, r, s, sign in templates:
        if time.time() > deadline or time_left() < 1.05:
            break
        key = (arms, r, s, sign)
        if key in tried:
            continue
        tried.add(key)
        stat["calls"] += 1
        try:
            arr = corner_diag_build(n, arms, r, s, sign, rng, fill_mode=idx % 4)
        except Exception as error:
            record_exception("corner_diag_build", error)
            arr = None
        idx += 1
        if (
            arr is not None
            and len(arr) == n
            and np.all(np.isfinite(arr))
            and is_overlap_free(arr, tol=1e-6)
        ):
            stat["valid"] += 1
            yield arr

    trials = 0
    while time.time() < deadline and time_left() > 1.05 and trials < 20000:
        trials += 1
        arms = tuple(int(rng.integers(0, 8)) for _ in range(4))
        A = sum(tri_num(a) for a in arms)
        if A > n:
            continue
        D = n - A
        opts = diag_options(D)
        if not opts:
            continue
        r, s = opts[int(rng.integers(0, min(len(opts), 4)))]
        sign = 1 if rng.random() < 0.5 else -1
        key = (arms, r, s, sign)
        if key in tried:
            continue
        tried.add(key)
        stat["calls"] += 1
        try:
            arr = corner_diag_build(n, arms, r, s, sign, rng, fill_mode=trials % 4)
        except Exception as error:
            record_exception("corner_diag_build", error)
            arr = None
        if (
            arr is not None
            and len(arr) == n
            and np.all(np.isfinite(arr))
            and is_overlap_free(arr, tol=1e-6)
        ):
            stat["valid"] += 1
            yield arr


def _place_profiles(C, profiles, chosen, n):
    signs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    for prof, (sx, sy) in zip(profiles, signs):
        if not prof or len(chosen) >= n:
            continue
        cells = _corner_profile_raw(C, prof, sx, sy)
        if len(cells) == 0:
            continue
        h = 0.5 * (np.abs(np.cos(cells[:, 2])) + np.abs(np.sin(cells[:, 2])))
        ok = (np.abs(cells[:, 0]) + h <= C + 0.5 + 1e-9) & (
            np.abs(cells[:, 1]) + h <= C + 0.5 + 1e-9
        )
        cells = cells[ok]
        if len(cells) == 0:
            continue
        if len(chosen):
            cells = cells[_candidate_fit(cells, chosen)]
        if len(cells):
            chosen = np.vstack([chosen, cells]) if len(chosen) else cells
            if len(chosen) > n:
                chosen = chosen[:n]
    return chosen


def build_frame_at_H(n, H, profiles, P, Q, theta, order, fill_mode):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if H <= 0.5:
        return None
    C = 0.5 * (float(H) - 1.0)
    chosen = np.zeros((0, 3), dtype=float)
    chosen = _place_profiles(C, profiles, chosen, n)
    if len(chosen) < n and int(P) > 0 and int(Q) > 0:
        lat = _rotated_lattice_cells(C, int(P), int(Q), float(theta), int(order))
        if len(lat):
            if len(chosen):
                lat = lat[_candidate_fit(lat, chosen)]
            if len(lat):
                chosen = np.vstack([chosen, lat]) if len(chosen) else lat
                if len(chosen) > n:
                    chosen = chosen[:n]
    if len(chosen) >= n:
        return center_layout(wrap_angles(chosen[:n].copy()))
    if len(chosen) < n:
        gc = _grid_fill_cells(C, int(fill_mode))
        if len(gc):
            if len(chosen):
                gc = gc[_candidate_fit(gc, chosen)]
            need = n - len(chosen)
            if len(gc) >= need:
                chosen = (
                    np.vstack([chosen, gc[:need]])
                    if len(chosen)
                    else gc[:need]
                )
                if len(chosen) == n and np.all(np.isfinite(chosen)):
                    return center_layout(wrap_angles(chosen.copy()))
    return None


@tracked_phase("frame_build")
def auto_frame(n, profiles, P, Q, theta, order, fill_mode, deadline=None):
    root = math.sqrt(max(1.0, float(n)))
    lo = max(0.70, 0.64 * root)
    hi = max(lo + 0.9, root + 4.2)
    best = build_frame_at_H(n, hi, profiles, P, Q, theta, order, fill_mode)
    if best is None:
        hi = max(hi + 2.4, root + 7.2)
        best = build_frame_at_H(n, hi, profiles, P, Q, theta, order, fill_mode)
        if best is None:
            return None
    for _ in range(15):
        if time_left() < 0.06:
            break
        if deadline is not None and time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        cand = build_frame_at_H(n, mid, profiles, P, Q, theta, order, fill_mode)
        if cand is not None:
            hi = mid
            best = cand
        else:
            lo = mid
        if hi - lo < 2e-4:
            break
    return best


def _frame_profiles(n):
    root = math.sqrt(max(1.0, float(n)))
    lmax = max(1, min(15, int(math.ceil(root)) + 1))
    profs = []
    seen = set()

    def add(p):
        p = tuple(int(max(0, v)) for v in p)
        if len(p) == 0 or sum(p) <= 0 or p in seen:
            return
        if sum(p) > n:
            return
        seen.add(p)
        profs.append(p)

    for l in range(1, lmax + 1):
        add(tuple(range(l, 0, -1)))
        add(tuple([l] * l))
        for t in range(2, min(5, l) + 1):
            add(tuple([l] * t + list(range(l - 1, 0, -1))))
    profs.sort(key=lambda p: abs(sum(p) - 0.35 * n))
    return profs[:28]


def _frame_templates(n):
    profs = _frame_profiles(n)
    combos = []
    seen = set()

    def add(ps):
        key = tuple(ps)
        if key in seen:
            return
        seen.add(key)
        combos.append(key)

    add(((), (), (), ()))
    for p in profs:
        add((p, p, p, p))
        add((p, (), p, ()))
        add(((), p, (), p))
        add((p, (), (), p))
    core = profs[:12]
    for a in core:
        for b in profs[:7]:
            if a == b:
                continue
            add((a, b, a, b))
            add((a, b, b, a))
    return combos


@tracked_phase("frame_generation")
def generate_frame_seeds(n, rng, deadline, max_templates=16):
    if n < 2:
        return []
    combos = _frame_templates(n)
    if not combos:
        return []
    thetas = (math.pi / 4.0, -math.pi / 4.0, 0.0, 0.424, -0.424)
    scored = []
    for combo in combos:
        ccount = sum(sum(p) for p in combo)
        if ccount > n:
            continue
        rem = int(n - ccount)
        pq = set()
        if rem <= 0:
            pq.add((0, 0))
        else:
            p0 = max(1, int(round(math.sqrt(float(rem)))))
            pq.add((p0, p0))
            pq.add((p0, max(1, int(math.ceil(rem / float(p0))))))
            pq.add((max(1, int(math.ceil(rem / float(p0)))), p0))
            if p0 > 1:
                pq.add((p0 - 1, max(1, int(math.ceil(rem / float(p0 - 1))))))
        for P, Q in pq:
            for th in thetas:
                if (P <= 0 or Q <= 0) and abs(th) > 1e-12:
                    continue
                for order in (0, 1):
                    for fill in (0, 1, 2):
                        score = float(abs(ccount + P * Q - n))
                        if ccount == 0:
                            score -= 0.55
                        scored.append(
                            (score, combo, int(P), int(Q), float(th), int(order), int(fill))
                        )
    if not scored:
        return []
    scored.sort(key=lambda z: z[0])
    seeds = []
    built = 0
    used = set()
    for item in scored:
        if built >= max_templates:
            break
        if time.time() > deadline or time_left() < 1.05:
            break
        _, combo, P, Q, th, order, fill = item
        key = (combo, P, Q, round(th, 3), order, fill)
        if key in used:
            continue
        used.add(key)
        built += 1
        arr = auto_frame(
            n, combo, P, Q, th, order, fill, deadline=deadline
        )
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))

    extra = 0
    top = min(len(scored), 64)
    while (
        time.time() < deadline
        and time_left() > 1.05
        and extra < 40
        and top > 0
    ):
        extra += 1
        _, combo, P, Q, th, order, fill = scored[int(rng.integers(0, top))]
        P2, Q2 = int(P), int(Q)
        if P2 > 0 and Q2 > 0 and rng.random() < 0.6:
            P2 = max(1, P2 + int(rng.integers(-1, 2)))
            Q2 = max(1, Q2 + int(rng.integers(-1, 2)))
        th2 = float(th) + float(rng.normal(0.0, 0.042))
        arr = auto_frame(
            n, combo, P2, Q2, th2, int(order), int(fill), deadline=deadline
        )
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    if not seeds:
        return []
    seeds.sort(key=lambda z: z[0])
    out = []
    last = None
    for side, arr in seeds:
        if last is None or side < last - 1e-9:
            out.append(arr)
            last = side
        if len(out) >= 16:
            break
    return out


# --------------------------------------------------------------------------- #
# diagonal mix (secondary structural generator)
# --------------------------------------------------------------------------- #


def build_mix_at_H(n, H, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    if H <= 0.5:
        return None
    hth = 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if H < hth + 0.5 + 1e-12:
        return None
    rots = np.zeros((0, 3), dtype=float)
    if P > 0 and Q > 0:
        ux, uy = math.cos(theta), math.sin(theta)
        vx, vy = -math.sin(theta), math.cos(theta)
        rel = []
        for i in range(int(P)):
            for j in range(int(Q)):
                rel.append([i * ux - j * vx, i * uy - j * vy])
        rel = np.asarray(rel, dtype=float)
        mnx, mny = float(np.min(rel[:, 0])), float(np.min(rel[:, 1]))
        base_x = -H + hth + float(padx) * H - mnx
        base_y = -H + hth + float(pady) * H - mny
        lower = rel + np.array([base_x, base_y], dtype=float)
        if np.any(np.abs(lower[:, 0]) + hth > H + 1e-9) or np.any(
            np.abs(lower[:, 1]) + hth > H + 1e-9
        ):
            return None
        lower_rot = np.column_stack(
            [lower, np.full(len(lower), theta, dtype=float)]
        )
        rots = lower_rot
        if bool(two_patches):
            upper = lower_rot.copy()
            upper[:, 0] *= -1.0
            upper[:, 1] *= -1.0
            if np.any(np.abs(upper[:, 0]) + hth > H + 1e-9) or np.any(
                np.abs(upper[:, 1]) + hth > H + 1e-9
            ):
                return None
            sep_cross = _batch_sep(
                lower[:, 0], lower[:, 1], np.full(len(lower), theta), upper
            )
            rots = (
                lower_rot
                if (sep_cross.size and np.min(sep_cross) < -1e-7)
                else np.vstack([lower_rot, upper])
            )
    R = len(rots)
    if R > n:
        return None
    lo_x = -H + 0.5 - float(ox)
    hi_x = H - 0.5 - float(ox)
    lo_y = -H + 0.5 - float(oy)
    hi_y = H - 0.5 - float(oy)
    imin = int(math.ceil(lo_x - 1e-12))
    imax = int(math.floor(hi_x + 1e-12))
    jmin = int(math.ceil(lo_y - 1e-12))
    jmax = int(math.floor(hi_y + 1e-12))
    if imin > imax or jmin > jmax:
        return None
    xs = np.arange(imin, imax + 1, dtype=float) + float(ox)
    ys = np.arange(jmin, jmax + 1, dtype=float) + float(oy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    axx = X.ravel()
    axy = Y.ravel()
    if R:
        sep = _batch_sep(axx, axy, np.zeros(len(axx)), rots)
        if sep.size:
            keep = np.min(sep, axis=1) >= -1e-7
            axx = axx[keep]
            axy = axy[keep]
    need = n - R
    if need < 0 or len(axx) < need:
        return None
    if need > 0:
        if sel_mode == 0:
            score = np.maximum(np.abs(axx), np.abs(axy))
        elif sel_mode == 1:
            score = axx * axx + axy * axy
        elif sel_mode == 2:
            score = -axx + axy
        elif sel_mode == 3:
            score = axx - axy
        elif sel_mode == 4:
            score = -np.maximum(np.abs(axx), np.abs(axy))
        else:
            score = axx * axx + axy * axy
        order = np.argsort(score)[:need]
        axis_pts = np.column_stack(
            [axx[order], axy[order], np.zeros(need, dtype=float)]
        )
    else:
        axis_pts = np.zeros((0, 3), dtype=float)
    arr = np.vstack([rots, axis_pts]) if len(axis_pts) else rots.copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


@tracked_phase("diagonal_mix_build")
def auto_mix(n, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches):
    root = math.sqrt(max(1, n))
    lo = max(0.78, 0.90 * 0.5 * root)
    hi = max(lo + 0.6, 0.5 * (root + 3.4))
    best = build_mix_at_H(
        n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
    )
    if best is None:
        return None
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        cand = build_mix_at_H(
            n, mid, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
        )
        if cand is None:
            lo = mid
        else:
            hi = mid
            best = cand
        if hi - lo < 1e-4:
            break
    cand = build_mix_at_H(
        n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches
    )
    return cand if cand is not None else best


@tracked_phase("diagonal_mix_generation")
def generate_mix_seeds(n, rng, deadline):
    if n < 2:
        return []
    pvals = [1, 2, 3, 4, 5, 6, 7, 8, 10]
    qvals = [2, 3, 4]
    thetas = [math.pi / 4.0, -math.pi / 4.0, 0.78, -0.78]
    pads = [(0.02, 0.02), (0.10, 0.06), (0.16, 0.10), (0.08, 0.16)]
    offsets = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.0, 0.5)]
    templates = []
    for P in pvals:
        for Q in qvals:
            if 2 * P * Q <= n:
                for th in thetas[:3]:
                    for pad in pads:
                        for off in offsets[:2]:
                            for md in (0, 2, 3):
                                templates.append(
                                    (
                                        th,
                                        P,
                                        Q,
                                        pad[0],
                                        pad[1],
                                        off[0],
                                        off[1],
                                        md,
                                        True,
                                    )
                                )
    for P in pvals:
        for Q in qvals:
            if P * Q <= n:
                for th in thetas[:2]:
                    templates.append((th, P, Q, 0.12, 0.10, 0.0, 0.0, 0, False))
    templates.append((0.0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, True))
    if not templates:
        return []
    order = rng.permutation(len(templates))
    limit = min(len(templates), 44 if n <= 120 else 30)
    seeds = []
    for oi in order[:limit]:
        if time.time() > deadline or time_left() < 1.05:
            break
        th, P, Q, px, py, ox, oy, md, two = templates[int(oi)]
        arr = auto_mix(n, th, P, Q, px, py, ox, oy, md, two)
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    seeds.sort(key=lambda item: item[0])
    return seeds


# --------------------------------------------------------------------------- #
# continuous optimisers
# --------------------------------------------------------------------------- #


def pair_list(a, n, radius=1.90, max_pairs=120000):
    if n <= 70:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    if len(f) == 0 and n <= 160:
        return np.triu_indices(n, 1)
    return f, s


def pack_penalty_grad(z, n, first, second, rho_fit, rho_ov, L):
    x = z[0 : 3 * n : 3]
    y = z[1 : 3 * n : 3]
    th = z[2 : 3 * n : 3]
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
        dui = np.stack([np.ones(P), np.zeros(P), cij, sij], axis=1)
        dvi = np.stack([np.zeros(P), np.ones(P), -sij, cij], axis=1)
        duj = np.stack([cij, -sij, np.ones(P), np.zeros(P)], axis=1)
        dvj = np.stack([sij, cij, np.zeros(P), np.ones(P)], axis=1)
        pr = np.stack([pr0, pr1, pr2, pr3], axis=1)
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
        dproj_dth_i = np.where(
            kmax == 0,
            dx * vix + dy * viy,
            np.where(kmax == 1, -(dx * uix + dy * uiy), 0.0),
        )
        dproj_dth_j = np.where(
            kmax == 2,
            dx * vjx + dy * vjy,
            np.where(kmax == 3, -(dx * ujx + dy * ujy), 0.0),
        )
        G = 0.5 * (np.sign(sij) * cij - np.sign(cij) * sij)
        gthi = coeff * (spm * dproj_dth_i - G)
        gthj = coeff * (spm * dproj_dth_j + G)
        F += rho_ov * float(np.sum(e * e))
        gx = (
            gx
            + np.bincount(first, weights=gxi, minlength=n)
            + np.bincount(second, weights=-gxi, minlength=n)
        )
        gy = (
            gy
            + np.bincount(first, weights=gyi, minlength=n)
            + np.bincount(second, weights=-gyi, minlength=n)
        )
        gth = (
            gth
            + np.bincount(first, weights=gthi, minlength=n)
            + np.bincount(second, weights=gthj, minlength=n)
        )
    g = np.empty_like(z)
    g[0 : 3 * n : 3] = gx
    g[1 : 3 * n : 3] = gy
    g[2 : 3 * n : 3] = gth
    return F, g


@tracked_phase("penalty_compact")
def penalty_compact(seed, n, rng, target, max_iter=36, stop_at=None):
    if stop_at is not None and time.time() > stop_at:
        return None
    a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if target < 1.41421356237 and n > 1:
        return None
    hmax = 0.5 * float(
        np.max(np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    )
    if target < 2.0 * hmax + 1e-7:
        return None
    cur_side = layout_side(a)
    if cur_side <= 1e-15:
        return None
    if cur_side > target:
        a[:, :2] *= float(target) / cur_side
        a = center_layout(wrap_angles(a))
        hvec = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        if np.any(hvec > 0.5 * target + 1e-9):
            return None
    first, second = pair_list(a, n)
    if len(first) == 0 and n > 1:
        first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]
    lb = np.full(3 * n, -float(target) / 2.0)
    ub = np.full(3 * n, float(target) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))
    for rho in (60.0, 600.0, 6000.0):
        if time_left() < 0.05 or (stop_at is not None and time.time() > stop_at):
            return None
        iters = int(max_iter)
        if rho > 1000.0:
            iters = max(12, iters // 2)
        try:
            res = minimize(
                pack_penalty_grad,
                z,
                args=(n, first, second, 18.0 * rho, rho, float(target)),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_list,
                options={
                    "maxiter": iters,
                    "maxfun": 3 * iters,
                    "ftol": 1e-12,
                    "gtol": 1e-8,
                },
            )
            z = res.x
        except Exception as error:
            record_exception("penalty_lbfgs", error)
            return None
    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if (
        not np.all(np.isfinite(new))
        or max_overlap_layout(new) > 5e-7
        or layout_side(new) > float(target) + 2e-4
    ):
        return None
    return new


@tracked_phase("lbfgsb_search")
def lbfgsb_search(seed, n, rng, stop_at=None):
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
    n_outer = 3 if n <= 60 else 2 if n <= 150 else 1
    for _ in range(n_outer):
        if time_left() < 0.50 or (stop_at is not None and time.time() > stop_at):
            break
        found = False
        if n <= 60:
            fracs = (0.90, 0.94, 0.97, 0.985, 0.993, 0.997)
        elif n <= 150:
            fracs = (0.95, 0.975, 0.988, 0.995, 0.998)
        else:
            fracs = (0.975, 0.990, 0.996)
        for frac in fracs:
            if time_left() < 0.45 or (
                stop_at is not None and time.time() > stop_at
            ):
                break
            target = cur_side * frac
            cand = penalty_compact(
                cur,
                n,
                rng,
                target,
                max_iter=(60 if n <= 60 else 44 if n <= 150 else 30),
                stop_at=stop_at,
            )
            if cand is None:
                continue
            sd = layout_side(cand)
            if sd < cur_side - 1e-9 and is_overlap_free(cand, tol=5e-7):
                cur = cand
                cur_side = sd
                if sd < best_side - 1e-9:
                    best = cand.copy()
                    best_side = sd
                found = True
                break
        if not found:
            break
    return best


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


@tracked_phase("shrink_relax")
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
    for it in range(int(max_iter)):
        if time_left() < 0.04 or (stop_at is not None and time.time() > stop_at):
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
        sgn = np.where(dot_d[ids, kaxis[ids]] >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 1.5)
        f1 = first[ids]
        f2 = second[ids]
        disp = np.zeros((len(a), 2), dtype=float)
        for d in range(2):
            disp[:, d] = (
                np.bincount(f1, weights=0.5 * delta * v[:, d], minlength=len(a))
                - np.bincount(
                    f2, weights=0.5 * delta * v[:, d], minlength=len(a)
                )
            )
        deg = np.bincount(f1, minlength=len(a)) + np.bincount(
            f2, minlength=len(a)
        )
        disp /= np.maximum(deg, 1)[:, None]
        a[:, :2] += (0.65 + 0.20 * rng.random()) * disp
        if it % 10 == 0:
            a[:, 0] += rng.normal(0.0, 0.0015, size=len(a))
            a[:, 1] += rng.normal(0.0, 0.0015, size=len(a))
    a = clamp_to_square(a, target)
    return (
        center_layout(wrap_angles(a))
        if a is not None and is_overlap_free(a, tol=5e-7)
        else None
    )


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
        ri, rj = find2(int(i)), find2(int(j))
        if ri != rj:
            parent[ri] = rj
    groups = {}
    for i in range(n):
        groups.setdefault(find2(i), []).append(i)
    return list(groups.values())


@tracked_phase("rotate_contact_cluster")
def rotate_contact_cluster(layout, rng, angle=None):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n < 3:
        return None
    comps = contact_components(
        a, radius=1.55, max_pairs=50000 if n > 500 else 90000
    )
    if not comps:
        return None
    limit_size = max(2, min(n - 1, int(0.78 * n)))
    cands = [c for c in comps if 2 <= len(c) <= limit_size]
    if not cands:
        return None
    cands.sort(key=len, reverse=True)
    top = cands[: min(6, len(cands))]
    idx = np.asarray(
        top[int(rng.integers(len(top)))], dtype=int
    )
    if angle is None:
        choices = (
            math.pi / 4.0,
            -math.pi / 4.0,
            math.pi / 8.0,
            -math.pi / 8.0,
            0.17,
            -0.17,
            0.31,
            -0.31,
        )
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


@tracked_phase("ruin_recreate")
def ruin_recreate(layout, n, rng, k=3, max_anchors=24):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if len(a) != n or n < 4:
        return None
    k = int(max(1, min(int(k), n - 2)))
    idx = np.asarray(rng.choice(n, size=k, replace=False), dtype=int)
    keep = np.ones(n, dtype=bool)
    keep[idx] = False
    rest = a[keep].copy()
    pool = a[idx].copy()
    order = np.asarray(rng.permutation(k), dtype=int)
    ang_set = (
        0.0,
        math.pi / 4.0,
        -math.pi / 4.0,
        math.pi / 8.0,
        -math.pi / 8.0,
        0.23,
        -0.23,
    )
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
        anchors = (
            np.arange(m)
            if m <= max_anchors
            else np.asarray(rng.choice(m, size=max_anchors, replace=False), dtype=int)
        )
        thr = rest[:, 2]
        hr = 0.5 * (np.abs(np.cos(thr)) + np.abs(np.sin(thr)))
        mnx0 = float(np.min(rest[:, 0] - hr))
        mxx0 = float(np.max(rest[:, 0] + hr))
        mny0 = float(np.min(rest[:, 1] - hr))
        mxy0 = float(np.max(rest[:, 1] + hr))
        cand_x, cand_y, cand_t = [], [], []
        for j in anchors:
            cjx, cjy, cjt = float(rest[j, 0]), float(rest[j, 1]), float(rest[j, 2])
            ux, uy = math.cos(cjt), math.sin(cjt)
            vx, vy = -uy, ux
            for th in angles:
                ct, st = math.cos(th), math.sin(th)
                hiu = 0.5 * (abs(ct * ux + st * uy) + abs(-st * ux + ct * uy))
                hiv = 0.5 * (abs(ct * vx + st * vy) + abs(-st * vx + ct * vy))
                d1 = 0.5 + hiu
                d2 = 0.5 + hiv
                cand_x.extend((cjx + ux * d1, cjx - ux * d1, cjx + vx * d2, cjx - vx * d2))
                cand_y.extend((cjy + uy * d1, cjy - uy * d1, cjy + vy * d2, cjy - vy * d2))
                cand_t.extend((th, th, th, th))
        for th in angles[:2]:
            ct, st = math.cos(th), math.sin(th)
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
            minsep[s0:s1] = np.min(sep, axis=1) if sep.shape[1] else 1.0
        hc = 0.5 * (np.abs(np.cos(ct)) + np.abs(np.sin(ct)))
        nx0 = np.minimum(mnx0, cx - hc)
        nx1 = np.maximum(mxx0, cx + hc)
        ny0 = np.minimum(mny0, cy - hc)
        ny1 = np.maximum(mxy0, cy + hc)
        side = np.maximum(nx1 - nx0, ny1 - ny0)
        feas = minsep >= -1e-9
        sel = (
            int(np.argmin(np.where(feas, side, np.inf) + 1e-9 * (cx + cy)))
            if np.any(feas)
            else int(np.argmax(minsep))
        )
        rest = np.vstack([rest, [cx[sel], cy[sel], ct[sel]]])
    return center_layout(wrap_angles(rest))


# --------------------------------------------------------------------------- #
# LP compaction + snapped-angle repair
# --------------------------------------------------------------------------- #


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if all_pairs is None:
        all_pairs = n <= 140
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
    sgn = np.where(dot_d[idx, k] >= 0.0, 1.0, -1.0)
    data = np.concatenate(
        [-sgn * a_sel[:, 0], -sgn * a_sel[:, 1], sgn * a_sel[:, 0], sgn * a_sel[:, 1]]
    )
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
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
    except Exception as error:
        record_exception("lp_solve", error)
        return None
    if not res.success:
        return None
    new_arr = a.copy()
    new_arr[:, 0] = res.x[:n]
    new_arr[:, 1] = res.x[n : 2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


@tracked_phase("lp_compact")
def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last = None
    for _ in range(max_outer):
        if time_left() < 0.12:
            break
        res = lp_solve(cur, n, rng, randomize=randomize, all_pairs=n <= 140)
        if res is None:
            break
        new, _ = res
        if is_overlap_free(new, tol=1e-7):
            return new, layout_side(new)
        cur = new
        last = new
    if last is not None and is_overlap_free(last, tol=1e-6):
        return last, layout_side(last)
    return None


@tracked_phase("snap_repair")
def snap_grid_repair(layout, n, rng):
    if n < 3 or time_left() < 1.35:
        return None
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    b = a.copy()
    b[:, 2] = np.round(b[:, 2] / (math.pi / 4.0)) * (math.pi / 4.0)
    b = wrap_angles(center_layout(b))
    res = lp_solve(b, n, rng, randomize=0.0, all_pairs=n <= 140)
    if res is None:
        return None
    new, _ = res
    if not is_overlap_free(new, tol=1e-7):
        return None
    return new


# --------------------------------------------------------------------------- #
# corner evacuation helpers
# --------------------------------------------------------------------------- #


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
        if np.any(movable & (sign * a[:, axis] + h > target_ext + 1e-8)):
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
    for it in range(max_iter):
        if time_left() < 0.05:
            return None
        first, second = neighbor_pairs(a, radius=1.55, max_pairs=250000)
        if len(first):
            mask = mov[first] | mov[second]
            f1, f2 = first[mask], second[mask]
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
        sgn = np.where(dot_d[ids, kaxis[ids]] >= 0.0, 1.0, -1.0)
        v = axis * sgn[:, None]
        delta = np.minimum(-max_sep[ids], 0.8)
        f1o, f2o = f1[ids], f2[ids]
        m1, m2 = mov[f1o], mov[f2o]
        both = m1 & m2
        w1 = np.where(both, 0.5, np.where(m1, 1.0, 0.0))
        w2 = np.where(both, 0.5, np.where(m2, 1.0, 0.0))
        disp = np.zeros((n, 2), dtype=float)
        for d in range(2):
            disp[:, d] = (
                np.bincount(f1o, weights=w1 * delta * v[:, d], minlength=n)
                - np.bincount(f2o, weights=w2 * delta * v[:, d], minlength=n)
            )
        den = np.bincount(f1o, weights=w1, minlength=n) + np.bincount(
            f2o, weights=w2, minlength=n
        )
        st = 0.72 * (0.75 + 0.25 * rng.random())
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


@tracked_phase("corner_evacuate")
def corner_evacuate(
    layout, rng, delta_frac=0.01, signs=None, max_iter=None, band_depth=None
):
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
    maxx, maxy = float(np.max(extx)), float(np.max(exty))
    tx, ty = maxx - delta, maxy - delta
    oppx = float(np.max(-sx * arr[:, 0] + h))
    oppy = float(np.max(-sy * arr[:, 1] + h))
    band = (
        max(2.2, min(6.0, 0.38 * old_side))
        if band_depth is None
        else max(2.0 * delta, float(band_depth))
    )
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
        max_iter = 26 if n <= 260 else 18 if n <= 900 else 12
    res = local_relax_cluster(arr, mov, rng, bounds_list=bounds_list, max_iter=max_iter)
    if res is None:
        return None
    res = center_layout(wrap_angles(res))
    side = layout_side(res)
    if side < old_side - max(1e-7, 0.25 * delta) and is_overlap_free(res, tol=5e-7):
        return res
    return None


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #


def load_incumbents():
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                return loaded
    except Exception as error:
        record_exception("load_incumbents", error)
    return {}


def _dump_json(path, obj):
    try:
        text = json.dumps(obj, separators=(",", ":"))
    except Exception as error:
        record_exception("dump_json_encode", error)
        return
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except Exception as error:
        record_exception("dump_json_write", error)
        try:
            path.write_text(text)
        except Exception as error2:
            record_exception("dump_json_fallback", error2)


def write_state(nv, layout, cache):
    key = str(nv)
    changed = False
    out_val = cache.get(key)
    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_state_prepare", error)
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
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None:
            out_val = center_layout(old_res[0]).tolist()
        else:
            try:
                g = center_layout(grid_layout(nv))
                gr = certify_candidate(nv, g)
                out_val = center_layout(gr[0]).tolist() if gr is not None else g.tolist()
            except Exception as error:
                record_exception("write_state_grid", error)
                out_val = []
            cache[key] = out_val
            changed = True
    if out_val is None:
        try:
            out_val = center_layout(grid_layout(nv)).tolist()
            cache[key] = out_val
            changed = True
        except Exception as error:
            record_exception("write_state_none", error)
            out_val = []
    if changed:
        _dump_json(INCUMBENTS, cache)
    _dump_json(RESULT, {key: out_val})
    try:
        best = layout_side(out_val) if out_val else None
    except Exception:
        best = None
    STATS.update(
        {
            "n": nv,
            "seed": int(os.environ.get("SEARCH_SEED", "0")),
            "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
            "best_side": best,
            "final_best_side": best,
            "valid_seeds": int(STATS.get("valid_seeds", 0)),
            "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
            "elapsed": time.time() - PROCESS_START,
        }
    )
    _dump_json(STATS_PATH, STATS)


def _valid_layout_for_n(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
        return None
    return arr if is_overlap_free(arr, tol=1e-6) else None


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def run_algorithm():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)
    cache = load_incumbents()
    rng = np.random.default_rng(int(os.environ.get("SEARCH_SEED", "0")))
    cold = os.environ.get("SEARCH_COLD_START") == "1"

    STATS["n"] = n
    STATS["valid_seeds"] = 0
    STATS["accepted_improvements"] = 0
    STATS["novel_budget_fraction"] = NOVEL_FRACTION

    best_layout = None
    best_side = float("inf")
    if (not cold) and key in cache:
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
        write_state(n, best_layout if len(best_layout) == n else grid_layout(n), cache)
        return

    root_int = math.isqrt(n)
    if root_int * root_int == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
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
            arr = _valid_layout_for_n(n, best_layout)
            if arr is None:
                arr = center_layout(grid_layout(n))
            val = center_layout(arr).tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update(
                {
                    "n": n,
                    "elapsed": time.time() - PROCESS_START,
                    "best_side": layout_side(val) if val else None,
                    "final_best_side": layout_side(val) if val else None,
                    "valid_seeds": int(STATS.get("valid_seeds", 0)),
                    "accepted_improvements": int(
                        STATS.get("accepted_improvements", 0)
                    ),
                }
            )
            _dump_json(STATS_PATH, STATS)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
            alarm_set = True
    except Exception as error:
        record_exception("set_alarm", error)
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
        stat = phase_stats("accept")
        stat["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if (
            arr.ndim != 2
            or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))
        ):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            stat["accepted"] += 1
            STATS["accepted_improvements"] = (
                int(STATS.get("accepted_improvements", 0)) + 1
            )
            return True
        return False

    # ---- incumbent polish -------------------------------------------------
    try:
        if time_left() > 1.0:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 42,
                fine=18 if n <= 160 else 12,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("initial_rotation", error)

    seed_pool = []
    diverse = []

    def ingest_seed(s, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            return None
        if (
            arr.ndim != 2
            or arr.shape != (n, 3)
            or not np.all(np.isfinite(arr))
        ):
            return None
        if novel:
            st = phase_stats("novel_seed")
            st["calls"] += 1
            if is_overlap_free(arr, tol=1e-6):
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if len(diverse) < 24:
            diverse.append(arr.copy())
        if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
            accept(arr)
        if len(seed_pool) < 120:
            seed_pool.append(arr.copy())
        return arr

    try:
        ingest_seed(best_layout, novel=False)
        ingest_seed(center_layout(grid_layout(n)), novel=False)
    except Exception as error:
        record_exception("initial_ingest", error)

    # ---- reserved novel primitive window ----------------------------------
    # Corner-diagonal staircases with a central rotated lattice are cheap and
    # match several reference motifs.  The generalized profile-frame builder
    # then explores non-triangular corner profiles and mixed fill patterns.
    novel_deadline = PROCESS_START + NOVEL_FRACTION * WALL_BUDGET
    try:
        cd_deadline = min(
            novel_deadline,
            time.time() + 0.40 * max(0.0, novel_deadline - time.time()),
        )
        cd_count = 0
        for arr in corner_diag_candidates(n, rng, cd_deadline):
            if time_left() < 1.05:
                break
            ingest_seed(arr, novel=True)
            cd_count += 1
            if cd_count >= 10:
                break

        frame_seeds = generate_frame_seeds(
            n,
            rng,
            novel_deadline,
            max_templates=14 if n <= 120 else 10,
        )
        for arr in frame_seeds:
            if time_left() < 1.05:
                break
            ingest_seed(arr, novel=True)

        if time.time() < novel_deadline and time_left() > 1.05:
            for arr in corner_diag_candidates(n, rng, novel_deadline):
                if time_left() < 1.05:
                    break
                ingest_seed(arr, novel=True)
    except Exception as error:
        record_exception("novel_phase", error)

    # ---- legacy structural seeds -----------------------------------------
    legacy_deadline = max(
        time.time(), PROCESS_START + 0.48 * WALL_BUDGET
    )
    try:
        nvar = 4 if n <= 150 else 3
        for v in range(nvar):
            if time.time() > legacy_deadline or time_left() < 1.05:
                break
            ingest_seed(row_stagger_seed(n, rng, v))
        for v in range(nvar):
            if time.time() > legacy_deadline or time_left() < 1.05:
                break
            ingest_seed(supergrid_seed(n, rng, v))
        for v in range(3 if n <= 130 else 2):
            if time.time() > legacy_deadline or time_left() < 1.05:
                break
            ingest_seed(pinwheel_seed(n, rng, v))
        m = math.isqrt(n)
        r = n - m * m
        if r > 0 and m >= 2 and time.time() < legacy_deadline and time_left() > 1.05:
            counts = gap_counts(r, m)
            limit_gap = 6 if n <= 120 else 4 if n <= 170 else 3
            for gi, (a, b) in enumerate(counts[:limit_gap]):
                if time.time() > legacy_deadline or time_left() < 1.05:
                    break
                factors = (1.45,)
                if n <= 90 and gi < 2:
                    factors = (1.32, 1.58)
                for tf in factors:
                    T = tf / (1.0 / a + 1.0 / b)
                    gx = max(1e-4, T / a)
                    gy = max(1e-4, T / b)
                    ang = math.pi / 4.0 if (gi % 2 == 0) else -math.pi / 4.0
                    alpha = (
                        math.pi / 4.0 if (n <= 130 and (gi % 3) == 2) else 0.0
                    )
                    ingest_seed(
                        make_gap_seed(
                            n,
                            m,
                            r,
                            a,
                            b,
                            gx,
                            gy,
                            ang,
                            rng,
                            mode=gi % 2,
                            neighbor_alpha=alpha,
                        )
                    )
        if n <= 80 and time_left() > 1.05:
            for _ in range(4):
                ingest_seed(
                    perturb_layout(best_layout, rng, 0.10 + 0.13 * rng.random())
                )
        if time_left() > 3.0 and time.time() < legacy_deadline:
            ms = generate_mix_seeds(
                n, rng, min(legacy_deadline, time.time() + 0.55)
            )
            for _, arr in ms[:6]:
                ingest_seed(arr)
        if time_left() > 2.8 and time.time() < legacy_deadline:
            for _ in range(2):
                ingest_seed(
                    perturb_layout(best_layout, rng, 0.05 + 0.10 * rng.random())
                )
    except Exception as error:
        record_exception("structural_seed_phase", error)

    try:
        seed_pool.sort(key=lambda s: layout_side(s))
    except Exception as error:
        record_exception("sort_seed_pool", error)

    for s in seed_pool[:10]:
        if time_left() < 1.2:
            break
        if is_overlap_free(s, tol=1e-6) and layout_side(s) < best_side - 1e-9:
            accept(s)

    try:
        if time_left() > 1.05 and n <= 700:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 42,
                fine=16 if n <= 160 else 10,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("mid_rotation", error)

    lp_calls = [0]

    def apply_lp(layout, randomize=0.0):
        if lp_calls[0] >= 5 or n > 200 or time_left() < 1.35:
            return False
        lp_calls[0] += 1
        try:
            res = lp_compact(layout, n, rng, randomize=randomize, max_outer=1)
        except Exception as error:
            record_exception("apply_lp", error)
            return False
        return accept(res[0]) if res is not None else False

    def apply_snap():
        if n < 3 or n > 200 or time_left() < 1.45:
            return False
        try:
            arr = snap_grid_repair(best_layout, n, rng)
        except Exception as error:
            record_exception("apply_snap", error)
            return False
        return accept(arr) if arr is not None else False

    if time_left() > 2.45:
        apply_lp(best_layout, randomize=0.25)
    if time_left() > 2.20:
        apply_snap()

    max_lbfgs = 4 if n <= 70 else 3 if n <= 140 else 2
    lbfgs_seeds = []
    for s in seed_pool:
        if len(lbfgs_seeds) >= max_lbfgs:
            break
        if is_overlap_free(s, tol=1e-6) and layout_side(s) < best_side * 1.55 + 1.0:
            lbfgs_seeds.append(s)
    if not lbfgs_seeds:
        lbfgs_seeds = [best_layout.copy()]
    for si, seed in enumerate(lbfgs_seeds):
        if time_left() < 1.10:
            break
        remain = max(1, len(lbfgs_seeds) - si)
        per = max(0.35, min(0.95, (time_left() - 0.85) / remain))
        stop_at = time.time() + per
        cand = lbfgsb_search(seed, n, rng, stop_at=stop_at)
        if cand is None:
            continue
        if n <= 180 and time_left() > 0.55:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=26 if n <= 110 else 20, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("lbfgs_rotation", error)
        if (
            is_overlap_free(cand, tol=1e-7)
            and accept(cand)
            and time_left() > 2.10
        ):
            apply_lp(best_layout, randomize=0.25)

    try:
        if time_left() > 1.15 and n <= 700:
            rot = best_global_rotation(
                best_layout,
                coarse=64 if n <= 160 else 36,
                fine=16 if n <= 160 else 8,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("pre_local_rotation", error)

    corner_signs = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
    fracs = [0.05, 0.09, 0.14, 0.20, 0.27, 0.35, 0.44, 0.54, 0.64, 0.74, 0.84, 0.93]
    max_attempts = 86 if n <= 80 else 68 if n <= 140 else 50
    attempt = 0
    snap_done = False
    while time_left() > 0.82 and attempt < max_attempts:
        attempt += 1
        low = math.sqrt(n) * 1.0001
        gap_total = max(0.0, best_side - low)
        frac = fracs[attempt % len(fracs)]
        target = (
            best_side - gap_total * frac
            if gap_total > 1e-10
            else best_side * 0.9996
        )
        if target <= low:
            target = low + 1e-7
        if target >= best_side - 1e-10:
            target = best_side * 0.9996
        base = None
        if attempt % 8 == 0 and time_left() > 1.20 and n >= 5:
            ev = corner_evacuate(
                best_layout,
                rng,
                fracs[attempt % 7] * 0.045,
                signs=corner_signs[attempt % 4],
            )
            if ev is not None:
                base = ev
        if base is None:
            if attempt % 5 == 0 and diverse:
                base = diverse[int(rng.integers(len(diverse)))].copy()
            elif attempt % 4 == 0 and n >= 5:
                rb = ruin_recreate(
                    best_layout,
                    n,
                    rng,
                    k=1 + int(rng.integers(0, 3)) + (1 if n > 45 else 0),
                )
                base = rb if rb is not None else best_layout.copy()
            elif attempt % 6 == 0 and n >= 4:
                rc = rotate_contact_cluster(best_layout, rng)
                base = rc if rc is not None else best_layout.copy()
            elif attempt % 3 == 0:
                base = perturb_layout(best_layout, rng, 0.04 + 0.10 * rng.random())
            else:
                base = best_layout.copy()
        stop_at = time.time() + max(0.28, min(0.74, time_left() * 0.32))
        if n <= 80:
            heat = (
                0.010
                if (attempt % 2 == 0)
                else 0.005
                if (attempt % 3 == 0)
                else 0.0
            )
        else:
            heat = 0.006 if (attempt % 3 == 0) else 0.0
        iters = 92 if n <= 120 else 66 if n <= 160 else 48
        cand = shrink_relax(
            base, target, rng, max_iter=iters, heat=heat, stop_at=stop_at
        )
        if cand is None and time_left() > 1.05:
            cand = penalty_compact(
                base,
                n,
                rng,
                target,
                max_iter=(44 if n <= 90 else 32 if n <= 155 else 22),
                stop_at=min(stop_at + 0.15, time.time() + 0.46),
            )
        if (
            cand is None
            and time_left() > 1.15
            and n <= 200
            and lp_calls[0] < 6
        ):
            lp_calls[0] += 1
            try:
                lres = lp_compact(
                    base,
                    n,
                    rng,
                    randomize=0.35 if (attempt % 2) else 0.0,
                    max_outer=1,
                )
            except Exception as error:
                record_exception("attempt_lp", error)
                lres = None
            if lres is not None:
                cand = lres[0]
        if cand is None or not is_overlap_free(cand, tol=5e-7):
            continue
        if n <= 175 and time_left() > 0.40:
            try:
                cand_rot = best_global_rotation(
                    cand, coarse=22 if n <= 120 else 16, fine=6
                )
                if layout_side(cand_rot) < layout_side(cand) - 1e-12:
                    cand = cand_rot
            except Exception as error:
                record_exception("attempt_rotation", error)
        accepted_now = accept(cand)
        if (
            accepted_now
            and not snap_done
            and n <= 200
            and time_left() > 1.9
        ):
            snap_done = True
            apply_snap()
        if accepted_now and n <= 200 and time_left() > 1.65:
            apply_lp(best_layout, randomize=0.25 if (attempt % 2) else 0.0)
        if time_left() < 0.62:
            break

    try:
        if time_left() > 0.30:
            rot = best_global_rotation(
                best_layout,
                coarse=128 if n <= 180 else 64,
                fine=32 if n <= 180 else 14,
            )
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("final_rotation", error)

    if time_left() > 1.45:
        apply_snap()
    if time_left() > 1.35:
        apply_lp(best_layout, randomize=0.0)

    if alarm_set:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception as error:
            record_exception("clear_alarm", error)

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        final = center_layout(res[0]) if res is not None else g
    else:
        final = center_layout(res[0])
    write_state(n, final, cache)


def main():
    try:
        run_algorithm()
    except Exception as error:
        record_exception("run_algorithm", error)
        try:
            n = int(sys.argv[1])
            cache = load_incumbents()
            key = str(n)
            old = cache.get(key)
            old_res = certify_candidate(n, old) if isinstance(old, list) else None
            if old_res is not None:
                final = center_layout(old_res[0])
            else:
                g = center_layout(grid_layout(n))
                gr = certify_candidate(n, g)
                final = center_layout(gr[0]) if gr is not None else g
            write_state(n, final, cache)
        except Exception as error2:
            record_exception("main_fallback", error2)


if __name__ == "__main__":
    main()
