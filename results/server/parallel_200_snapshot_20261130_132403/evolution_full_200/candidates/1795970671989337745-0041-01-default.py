import json, math, os, signal, sys, time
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

def time_left(): return WALL_BUDGET - (time.time() - PROCESS_START)

def phase_stats(name):
    return STATS["phases"].setdefault(name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})

def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append({"phase": phase, "type": type(error).__name__, "message": str(error)[:240]})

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
        return wrapper
    return deco

def geo_bounds(a):
    xy = a[:, :2]
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)), float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h))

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
    return float(max(np.max(xr + h) - np.min(xr - h), np.max(yr + h) - np.min(yr - h)))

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
    minima = [i for i in range(cnum) if sides[i] <= sides[(i - 1) % cnum] + 1e-12 and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[: min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)), bounds=(a0 - span, a0 + span), method="bounded", options={"xatol": 1e-13, "maxiter": 40})
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)

def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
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
        order = sorted(range(H), key=lambda i: (abs(i - (H - 1) / 2.0), i), reverse=True)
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
            c = min(i + j, (k - 1 - i) + j, i + (k - 1 - j), (k - 1 - i) + (k - 1 - j))
            return (c, rng.random())
        order = sorted(cells, key=corner_score)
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
            yc = row_starts[k] + 1.0 + gy / 2.0
            intersections.append([xc, yc])
    rng.shuffle(intersections)
    for i in range(min(r, len(intersections))):
        xc, yc = intersections[i]
        pts.append([xc, yc, extra_angle])
    if len(pts) < n:
        span = max(x, y) + 1.0
        while len(pts) < n:
            pts.append([rng.uniform(0.0, span), rng.uniform(0.0, span), rng.choice([0.0, math.pi / 4.0])])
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
    seeds_a = [1, 2, 3, 4, 5, 6, 8, 10, r, (r + 1) // 2, int(math.ceil(r / float(limit)))]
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

def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(r=float(radius), output_type="ndarray")
    except Exception:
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
        return np.zeros((0, 4), dtype=float), np.zeros((0, 4, 2), dtype=float), np.zeros((0, 4), dtype=float), np.zeros((0, 4), dtype=float)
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
    max_sep = np.max(sep, axis=1)
    overlap = np.maximum(0.0, -max_sep)
    return float(np.max(overlap)) if len(overlap) else -1.0

def is_overlap_free(layout, tol=1e-7): return max_overlap_layout(layout) <= tol

def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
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
    t1 = np.abs(dx * uix + dy * uiy) - (0.5 + 0.5 * (np.abs(ujx * uix + ujy * uiy) + np.abs(vjx * uix + vjy * uiy)))
    t2 = np.abs(dx * vix + dy * viy) - (0.5 + 0.5 * (np.abs(ujx * vix + ujy * viy) + np.abs(vjx * vix + vjy * viy)))
    t3 = np.abs(dx * ujx + dy * ujy) - (0.5 + 0.5 * (np.abs(uix * ujx + uiy * ujy) + np.abs(vix * ujx + viy * ujy)))
    t4 = np.abs(dx * vjx + dy * vjy) - (0.5 + 0.5 * (np.abs(uix * vjx + uiy * vjy) + np.abs(vix * vjx + viy * vjy)))
    return np.maximum(np.maximum(t1, t2), np.maximum(t3, t4))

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
        if np.any(np.abs(lower[:, 0]) + hth > H + 1e-9) or np.any(np.abs(lower[:, 1]) + hth > H + 1e-9):
            return None
        lower_rot = np.column_stack([lower, np.full(len(lower), theta, dtype=float)])
        rots = lower_rot
        if bool(two_patches):
            upper = lower_rot.copy()
            upper[:, 0] *= -1.0
            upper[:, 1] *= -1.0
            if np.any(np.abs(upper[:, 0]) + hth > H + 1e-9) or np.any(np.abs(upper[:, 1]) + hth > H + 1e-9):
                return None
            sep_cross = _batch_sep(lower[:, 0], lower[:, 1], np.full(len(lower), theta), upper)
            if sep_cross.size and np.min(sep_cross) < -1e-7:
                rots = lower_rot
            else:
                rots = np.vstack([lower_rot, upper])
    R = len(rots)
    if R > n:
        return None
    half = 0.5
    lo_x = -H + half - float(ox)
    hi_x = H - half - float(ox)
    lo_y = -H + half - float(oy)
    hi_y = H - half - float(oy)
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
        axis_pts = np.column_stack([axx[order], axy[order], np.zeros(need, dtype=float)])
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
    best = build_mix_at_H(n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches)
    if best is None:
        return None
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        cand = build_mix_at_H(n, mid, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches)
        if cand is None:
            lo = mid
        else:
            hi = mid
            best = cand
        if hi - lo < 1e-4:
            break
    cand = build_mix_at_H(n, hi, theta, P, Q, padx, pady, ox, oy, sel_mode, two_patches)
    return cand if cand is not None else best

def _corner_triangle_cells(H, legs):
    if H <= 0.0:
        return []
    half = 0.5 * float(H)
    signs = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    cells = []
    for leg, (sx, sy) in zip(legs, signs):
        leg = int(max(0, leg))
        if leg <= 0:
            continue
        for i in range(leg):
            for j in range(leg - i):
                x = sx * (half - 0.5 - float(i))
                y = sy * (half - 0.5 - float(j))
                if abs(x) + 0.5 <= half + 1e-9 and abs(y) + 0.5 <= half + 1e-9:
                    cells.append([float(x), float(y), 0.0])
    return cells

def _rotated_lattice_cells(H, P, Q, theta, order):
    P = int(max(0, P))
    Q = int(max(0, Q))
    if P <= 0 or Q <= 0:
        return []
    half = 0.5 * float(H)
    cth = math.cos(float(theta))
    sth = math.sin(float(theta))
    ux, uy = cth, sth
    vx, vy = -sth, cth
    h = 0.5 * (abs(cth) + abs(sth))
    raw = []
    for p in range(P):
        for q in range(Q):
            a = float(p) - 0.5 * (P - 1)
            b = float(q) - 0.5 * (Q - 1)
            x = a * ux + b * vx
            y = a * uy + b * vy
            if abs(x) + h <= half + 1e-9 and abs(y) + h <= half + 1e-9:
                raw.append([float(x), float(y), float(theta), a * a + b * b])
    if order == 1:
        raw.sort(key=lambda z: z[3])
    elif order == 2:
        raw.sort(key=lambda z: -z[3])
    return [[z[0], z[1], z[2]] for z in raw]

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

def _layout_sep_ok(cand, chosen):
    if len(chosen) == 0:
        return True
    sep = _batch_sep(np.asarray([cand[0]], dtype=float), np.asarray([cand[1]], dtype=float), np.asarray([cand[2]], dtype=float), np.asarray(chosen, dtype=float))
    return sep.size == 0 or float(np.min(sep)) >= -1e-7

@tracked_phase("corner_lattice_build")
def build_corner_lattice_at_H(n, H, legs, P, Q, theta, order, fill_mode):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if H <= 0.5:
        return None
    chosen = []
    for c in _corner_triangle_cells(H, legs):
        if _layout_sep_ok(c, chosen):
            chosen.append([float(c[0]), float(c[1]), float(c[2])])
            if len(chosen) >= n:
                return center_layout(wrap_angles(np.asarray(chosen[:n], dtype=float)))
    if P > 0 and Q > 0 and len(chosen) < n:
        lat = np.asarray(_rotated_lattice_cells(H, P, Q, theta, order), dtype=float)
        if len(lat):
            valid = _candidate_fit(lat, chosen)
            for idx in np.nonzero(valid)[0]:
                chosen.append([float(lat[idx, 0]), float(lat[idx, 1]), float(lat[idx, 2])])
                if len(chosen) >= n:
                    return center_layout(wrap_angles(np.asarray(chosen[:n], dtype=float)))
    if len(chosen) < n and H >= 1.0 - 1e-9:
        half = 0.5 * float(H)
        base = half - 0.5
        kmax = int(math.floor(H - 1.0 + 1e-9))
        if kmax >= 0 and base >= -1e-9:
            xs = set()
            ys = set()
            for i in range(kmax + 1):
                for s in (-1.0, 1.0):
                    x = s * (base - float(i))
                    if abs(x) + 0.5 <= half + 1e-9:
                        xs.add(round(x, 9))
                    y = s * (base - float(i))
                    if abs(y) + 0.5 <= half + 1e-9:
                        ys.add(round(y, 9))
            if xs and ys:
                cand = []
                for x in sorted(xs):
                    ax = abs(x)
                    for y in sorted(ys):
                        if fill_mode == 0:
                            score = ax + abs(y)
                        elif fill_mode == 1:
                            score = -(ax + abs(y))
                        elif fill_mode == 2:
                            score = x * x + y * y
                        else:
                            score = -(x * x + y * y)
                        cand.append([score, x, y])
                cand.sort(key=lambda z: z[0])
                farr = np.asarray([[z[1], z[2], 0.0] for z in cand], dtype=float)
                valid = _candidate_fit(farr, chosen)
                for idx in np.nonzero(valid)[0]:
                    chosen.append([float(farr[idx, 0]), float(farr[idx, 1]), 0.0])
                    if len(chosen) >= n:
                        return center_layout(wrap_angles(np.asarray(chosen[:n], dtype=float)))
    if len(chosen) == n:
        arr = center_layout(wrap_angles(np.asarray(chosen, dtype=float)))
        if np.all(np.isfinite(arr)):
            return arr
    return None

@tracked_phase("corner_lattice_auto")
def auto_corner_lattice(n, legs, P, Q, theta, order, fill_mode):
    root = math.sqrt(max(1.0, float(n)))
    lo = max(0.70, 0.64 * root)
    hi = max(lo + 0.9, root + 3.8)
    best = build_corner_lattice_at_H(n, hi, legs, P, Q, theta, order, fill_mode)
    if best is None:
        hi = max(hi + 2.0, root + 6.5)
        best = build_corner_lattice_at_H(n, hi, legs, P, Q, theta, order, fill_mode)
        if best is None:
            return None
    for _ in range(14):
        if time_left() < 0.08:
            break
        mid = 0.5 * (lo + hi)
        cand = build_corner_lattice_at_H(n, mid, legs, P, Q, theta, order, fill_mode)
        if cand is not None:
            hi = mid
            best = cand
        else:
            lo = mid
        if hi - lo < 2e-4:
            break
    return best

def _corner_leg_sets(n):
    root = math.sqrt(max(1.0, float(n)))
    maxleg = max(1, min(12, int(math.ceil(0.55 * root)) + 3))
    seen = []
    seen_set = set()
    def add(legs):
        t = tuple(int(max(0, v)) for v in legs)
        if t not in seen_set:
            seen_set.add(t)
            seen.append(t)
    add((0, 0, 0, 0))
    for l in range(1, maxleg + 1):
        add((l, l, l, l))
        add((l, 0, l, 0))
        add((0, l, 0, l))
    for l in range(1, maxleg + 1):
        for s in range(0, min(4, l) + 1):
            add((l, s, l, s))
            add((s, l, s, l))
            add((l, s, s, l))
            add((s, l, l, s))
    return seen

def _corner_lattice_templates(n):
    leg_sets = _corner_leg_sets(n)
    thetas = (math.pi / 4.0, -math.pi / 4.0, 0.0, 0.424, -0.424, 0.30, -0.30, 0.60, -0.60)
    raw = []
    for legs in leg_sets:
        ccount = sum(l * (l + 1) // 2 for l in legs)
        if ccount > n + max(4, n // 8) and n > 6:
            continue
        rem = int(n - ccount)
        pq = set()
        if rem <= 0:
            pq.add((0, 0))
        else:
            p0 = max(1, int(round(math.sqrt(float(rem)))))
            p2 = max(1, int(round(rem / float(p0))))
            pq.add((p0, p0))
            pq.add((p0, p2))
            pq.add((p2, p0))
            for p in (max(1, p0 - 1), p0 + 1):
                q = max(1, int(math.ceil(rem / float(p))))
                pq.add((p, q))
        if not pq:
            pq.add((0, 0))
        for P, Q in pq:
            for theta in thetas:
                for order in (0, 1):
                    for fill in (0, 1, 2):
                        score = float(abs(ccount + int(P) * int(Q) - n)) - (0.25 if legs == (0, 0, 0, 0) else 0.0)
                        raw.append((score, legs, int(P), int(Q), float(theta), int(order), int(fill)))
    raw.sort(key=lambda z: (z[0], abs(z[2] * z[3] - max(0, n - sum(l * (l + 1) // 2 for l in z[1])))))
    picked = []
    seen = {}
    for item in raw:
        _, legs, P, Q, theta, order, fill = item
        key = (legs, P, Q, round(theta, 3))
        cnt = seen.get(key, 0)
        if cnt >= 2:
            continue
        seen[key] = cnt + 1
        picked.append(item)
        if len(picked) >= 96:
            break
    return picked

@tracked_phase("corner_lattice_generation")
def generate_corner_lattice_seeds(n, rng, deadline, max_templates=24):
    if n < 2:
        return []
    tpls = _corner_lattice_templates(n)
    if not tpls:
        return []
    seeds = []
    attempts = 0
    idx = 0
    while idx < len(tpls) and attempts < max_templates and time.time() < deadline:
        score, legs, P, Q, theta, order, fill = tpls[idx]
        idx += 1
        attempts += 1
        arr = auto_corner_lattice(n, legs, P, Q, theta, order, fill)
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    extra = 0
    while time.time() < deadline and extra < 120 and tpls:
        extra += 1
        _, legs, P, Q, theta, order, fill = tpls[int(rng.integers(0, min(len(tpls), 72)))]
        P2 = int(P)
        Q2 = int(Q)
        if P2 > 0 and Q2 > 0 and rng.random() < 0.55:
            P2 = max(1, P2 + int(rng.integers(-1, 2)))
            Q2 = max(1, Q2 + int(rng.integers(-1, 2)))
        th = float(theta) + float(rng.normal(0.0, 0.036))
        arr = auto_corner_lattice(n, legs, P2, Q2, th, int(order), int(fill))
        if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
            seeds.append((layout_side(arr), arr))
    if not seeds:
        return []
    seeds.sort(key=lambda z: z[0])
    out = []
