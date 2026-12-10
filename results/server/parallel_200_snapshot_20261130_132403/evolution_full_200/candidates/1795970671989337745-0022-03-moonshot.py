import json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
STATS_PATH = Path(__file__).with_name("stats.json")
STATS = {"phases": {}, "exceptions": [], "valid_seeds": 0, "accepted_improvements": 0}
PROCESS_START = time.time()
WALL_BUDGET = 6.80
HARD_BUDGET = 8.35
SQ2 = math.sqrt(2.0)
PI4 = math.pi / 4.0


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def phase_stats(name):
    return STATS["phases"].setdefault(
        name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0}
    )


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 80:
        STATS["exceptions"].append(
            {"phase": phase, "type": type(error).__name__, "message": str(error)[:240]}
        )


def tracked_phase(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            started = time.time()
            st = phase_stats(name)
            st["calls"] += 1
            try:
                out = fn(*args, **kwargs)
                if out is not None:
                    st["valid"] += 1
                return out
            except Exception as error:
                record_exception(name, error)
                return None
            finally:
                st["seconds"] += time.time() - started
        wrapper.__name__ = name
        return wrapper
    return deco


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
        a[:, 2] = (a[:, 2] + PI4) % (math.pi / 2.0) - PI4
    return a


def tri_count(k):
    if k <= 0:
        return 0
    return k * (k + 1) // 2


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    return center_layout(
        np.array([[i % w + 0.5, i // w + 0.5, 0.0] for i in range(n)], dtype=float)
    )


def row_stagger_seed(n, rng, variant=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    k = math.isqrt(n)
    if k * k == n:
        return grid_layout(n)
    W = k + 1 if variant % 3 == 0 else max(1, k) if variant % 3 == 1 else k + 2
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
        for j in range(c):
            pts.append([x0 + j, y + 0.5, 0.0])
        y += 1.0
    arr = np.array(pts, dtype=float)
    if len(arr) < n:
        while len(arr) < n:
            arr = np.vstack([arr, [0.5, 0.5, 0.0]])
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
    holes = set(order[:min(q, len(order))])
    pts = [[i + 0.5, j + 0.5, 0.0] for i, j in cells if (i, j) not in holes]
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
        pts.append([x, y, (ang + PI4) % (math.pi / 2.0) - PI4])
    return center_layout(wrap_angles(np.array(pts, dtype=float)))


def neighbor_pairs(layout, radius=1.55, max_pairs=250000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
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
        return (
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4, 2), dtype=float),
            np.zeros((0, 4), dtype=float),
            np.zeros((0, 4), dtype=float),
        )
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


def is_overlap_free(layout, tol=1e-7):
    return max_overlap_layout(layout) <= tol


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


def central_cells(M, keep_count, variant, rng):
    if M <= 0 or keep_count <= 0:
        return []
    total = M * M
    keep_count = min(int(keep_count), total)
    cells = [(i, j) for i in range(M) for j in range(M)]
    if keep_count >= total:
        return cells
    c0 = (M - 1) * 0.5

    def key(ij):
        i, j = ij
        a = i - c0
        b = j - c0
        ax = (a - b) / SQ2
        ay = (a + b) / SQ2
        if variant % 4 == 0:
            return (max(abs(a), abs(b)), abs(a) + abs(b), ax * ax + ay * ay, i, j)
        if variant % 4 == 1:
            return (abs(a) + abs(b), max(abs(a), abs(b)), i, j)
        if variant % 4 == 2:
            return (a * a + b * b, max(abs(a), abs(b)), i, j)
        return (rng.random(), i, j)

    return sorted(cells, key=key)[:keep_count]


def central_cells_to_layout(M, keep_count, variant, rng):
    cells = central_cells(M, keep_count, variant, rng)
    if not cells:
        return np.zeros((0, 3), dtype=float)
    pts = []
    c0 = (M - 1) * 0.5
    for i, j in cells:
        a = i - c0
        b = j - c0
        x = (a - b) / SQ2
        y = (a + b) / SQ2
        pts.append([x, y, PI4])
    return np.asarray(pts, dtype=float)


def central_extent(M, keep_count, variant, rng):
    arr = central_cells_to_layout(M, keep_count, variant, rng)
    if len(arr) == 0:
        return 0.0
    h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    return float(max(np.max(np.abs(arr[:, 0]) + h), np.max(np.abs(arr[:, 1]) + h)))


def corner_block_centers(k, sx, sy, R):
    if k <= 0:
        return []
    pts = []
    for i in range(int(k)):
        for j in range(int(k)):
            if i + j <= int(k) - 1:
                x = sx * (R - 0.5 - i)
                y = sy * (R - 0.5 - j)
                pts.append([x, y, 0.0])
    return pts


def build_corner_diag(n, R, kvals, M, keep_count, shape_variant, extra_variant, rng):
    if R <= 0.0:
        return None
    arrs = []
    c0 = (M - 1) * 0.5 if M > 0 else 0.0
    if keep_count > 0 and M > 0:
        for i, j in central_cells(M, keep_count, shape_variant, rng):
            a = i - c0
            b = j - c0
            x = (a - b) / SQ2
            y = (a + b) / SQ2
            arrs.append([x, y, PI4])
    signs = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
    for idx, (sx, sy) in enumerate(signs):
        k = kvals[idx] if idx < len(kvals) else 0
        arrs.extend(corner_block_centers(k, sx, sy, R))
    arr = np.asarray(arrs, dtype=float).reshape(-1, 3)
    if len(arr) > n:
        return None
    if len(arr):
        h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
        if np.any(np.abs(arr[:, 0]) + h > R + 1e-7):
            return None
        if np.any(np.abs(arr[:, 1]) + h > R + 1e-7):
            return None
        if max_overlap_layout(arr) > 1e-7:
            return None
    need = n - len(arr)
    if need < 0:
        return None
    if need > 0:
        step = 0.5
        xs = np.arange(-R + 0.5, R - 0.5 + 1e-9, step)
        ys = np.arange(-R + 0.5, R - 0.5 + 1e-9, step)
        if len(xs) == 0 or len(ys) == 0:
            return None
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        cx = X.ravel()
        cy = Y.ravel()
        if len(cx) < need:
            return None
        if len(arr):
            sep = _batch_sep(cx, cy, np.zeros(len(cx)), arr)
            feasible = np.min(sep, axis=1) >= -1e-7
            cx = cx[feasible]
            cy = cy[feasible]
        if len(cx) < need:
            return None
        if extra_variant % 5 == 0:
            score = np.maximum(np.abs(cx), np.abs(cy))
        elif extra_variant % 5 == 1:
            score = np.abs(cx) + np.abs(cy)
        elif extra_variant % 5 == 2:
            score = -(np.abs(cx) + np.abs(cy))
        elif extra_variant % 5 == 3:
            score = -np.maximum(np.abs(cx), np.abs(cy))
        else:
            score = rng.random(len(cx))
        order = np.argsort(score)
        selected = []
        for oi in order:
            if len(selected) >= need:
                break
            px = float(cx[int(oi)])
            py = float(cy[int(oi)])
            if selected:
                sel_arr = np.asarray([[sx, sy, 0.0] for sx, sy in selected], dtype=float)
                sep2 = _batch_sep(np.asarray([px]), np.asarray([py]), np.asarray([0.0]), sel_arr)
                if float(np.min(sep2)) < -1e-7:
                    continue
            selected.append((px, py))
        if len(selected) < need:
            return None
        extra = np.asarray([[sx, sy, 0.0] for sx, sy in selected], dtype=float)
        arr = np.vstack([arr, extra]) if len(arr) else extra
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    arr = center_layout(wrap_angles(arr))
    if max_overlap_layout(arr) > 1e-7:
        return None
    return arr


def corner_seed_specs(n, rng):
    specs = []
    seen = set()

    def add(kvals, M, keep_count, shape_variant):
        kvals = tuple(int(k) for k in kvals)
        if any(k < 0 for k in kvals):
            return
        if M < 0 or keep_count < 0 or keep_count > M * M:
            return
        cc = sum(tri_count(k) for k in kvals)
        if cc + keep_count > n:
            return
        key = (kvals, int(M), int(keep_count), int(shape_variant))
        if key not in seen:
            seen.add(key)
            specs.append(key)

    for k in range(0, 10):
        base = [k, k, k, k]
        candidates = [tuple(base)]
        if k < 9:
            for pos in range(4):
                kv = base.copy()
                kv[pos] += 1
                candidates.append(tuple(kv))
            kv = base.copy()
            kv[0] += 1
            kv[2] += 1
            candidates.append(tuple(kv))
            kv = base.copy()
            kv[1] += 1
            kv[3] += 1
            candidates.append(tuple(kv))
        for kv in candidates:
            cc = sum(tri_count(x) for x in kv)
            if cc > n:
                continue
            rem = n - cc
            if rem == 0:
                add(kv, 0, 0, 0)
                continue
            m = math.isqrt(rem)
            if m >= 0:
                for sv in range(3):
                    add(kv, m, m * m, sv)
            m2 = int(math.ceil(math.sqrt(rem)))
            if m2 > 0:
                for sv in range(3):
                    add(kv, m2, rem, sv)

    scored = []
    for spec in specs:
        kvals, M, keep_count, sv = spec
        cc = sum(tri_count(k) for k in kvals)
        extras = n - cc - keep_count
        if extras < 0:
            continue
        maxk = max(kvals) if kvals else 0
        ext = central_extent(M, keep_count, sv, rng)
        lower = max(0.5, float(maxk), ext, 0.5)
        est = max(2.0 * lower, math.sqrt(max(1, n))) + 0.025 * max(0, extras)
        scored.append((est, spec))
    scored.sort(key=lambda z: z[0])
    out = []
    seen_sig = set()
    for est, spec in scored:
        kvals, M, keep_count, sv = spec
        sig = (kvals, M, keep_count)
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        out.append(spec)
        if len(out) >= 28:
            break
    return out


def find_corner_diag_seed(n, spec, rng, deadline):
    kvals, M, keep_count, sv = spec
    maxk = max(kvals) if kvals else 0
    ext = central_extent(M, keep_count, sv, rng)
    lo = max(0.5, float(maxk), ext)
    hi = max(lo + 1.2, 0.5 * math.sqrt(max(1, n)) + 3.5, float(maxk) + 1.4)
    best = None
    best_side = float("inf")
    ok = False
    for _ in range(4):
        if time.time() > deadline:
            break
        for ev in range(4):
            cand = build_corner_diag(n, hi, kvals, M, keep_count, sv, ev, rng)
            if cand is not None and is_overlap_free(cand, tol=1e-7):
                ok = True
                sd = layout_side(cand)
                if sd < best_side:
                    best = cand
                    best_side = sd
                break
        if ok:
            break
        hi = hi * 1.24 + 0.9
    if not ok:
        return None
    for _ in range(11):
        if time.time() > deadline:
            break
        mid = 0.5 * (lo + hi)
        found = None
        for ev in range(4):
            cand = build_corner_diag(n, mid, kvals, M, keep_count, sv, ev, rng)
            if cand is not None and is_overlap_free(cand, tol=1e-7):
                found = cand
                break
        if found is not None:
            sd = layout_side(found)
            if sd < best_side:
                best = found
                best_side = sd
            hi = mid
        else:
            lo = mid
    for ev in range(5):
        if time.time() > deadline:
            break
        cand = build_corner_diag(n, hi, kvals, M, keep_count, sv, ev, rng)
        if cand is not None and is_overlap_free(cand, tol=1e-7):
            sd = layout_side(cand)
            if sd < best_side:
                best = cand
                best_side = sd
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
        if time_left() < 0.04:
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
            disp[:, d] = np.bincount(
                f1, weights=0.5 * delta * v[:, d], minlength=len(a)
            ) - np.bincount(f2, weights=0.5 * delta * v[:, d], minlength=len(a))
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
    arr = None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception as error:
        record_exception("write_state_prepare", error)
    res = certify_candidate(nv, arr) if arr is not None else None
    if res is not None:
        arr, side, _ = res
        old = cache.get(key)
        old_res = certify_candidate(nv, old) if isinstance(old, list) else None
        if old_res is not None and old_res[1] <= side + 1e-12:
            out_val = old
        else:
            out_val = center_layout(arr).tolist()
            cache[key] = out_val
            changed = True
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
    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side = res[0], res[1]
        write_state(n, best_layout, cache)
        return

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            write_state(n, best_layout if best_layout is not None else grid_layout(n), cache)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        remaining = HARD_BUDGET - (time.time() - PROCESS_START)
        if remaining > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(remaining))
    except Exception as error:
        record_exception("set_alarm", error)

    def accept(cand):
        nonlocal best_layout, best_side
        st = phase_stats("accept")
        st["calls"] += 1
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return False
        if layout_side(arr) >= best_side - 1e-10:
            return False
        res = certify_candidate(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            st["accepted"] += 1
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            return True
        return False

    seeds = []
    diverse = []

    def ingest_seed(s, novel=True):
        try:
            arr = center_layout(wrap_angles(np.asarray(s, dtype=float)))
        except Exception:
            return None
        if arr.ndim != 2 or arr.shape != (n, 3) or not np.all(np.isfinite(arr)):
            return None
        if novel:
            st = phase_stats("novel_seed")
            st["calls"] += 1
            if is_overlap_free(arr, tol=1e-6):
                st["valid"] += 1
                STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
        if len(diverse) < 32:
            diverse.append(arr.copy())
        if is_overlap_free(arr, tol=1e-6) and layout_side(arr) < best_side - 1e-9:
            accept(arr)
        if len(seeds) < 160:
            seeds.append(arr.copy())
        return arr

    ingest_seed(best_layout, novel=False)
    ingest_seed(center_layout(grid_layout(n)), novel=False)

    novel_deadline = PROCESS_START + 0.42 * WALL_BUDGET
    specs = corner_seed_specs(n, rng)
    st_corner = phase_stats("corner_diag_build")
    for si, spec in enumerate(specs):
        if time.time() > novel_deadline or time_left() < 3.15:
            break
        local_deadline = min(novel_deadline, time.time() + 0.19)
        st_corner["calls"] += 1
        cand = find_corner_diag_seed(n, spec, rng, local_deadline)
        if cand is not None and is_overlap_free(cand, tol=1e-7):
            st_corner["valid"] += 1
            ingest_seed(cand, novel=True)
    try:
        nvar = 4 if n <= 150 else 3
        for v in range(nvar):
            ingest_seed(row_stagger_seed(n, rng, v))
        for v in range(nvar):
            ingest_seed(supergrid_seed(n, rng, v))
        for v in range(3 if n <= 130 else 2):
            ingest_seed(pinwheel_seed(n, rng, v))
    except Exception as error:
        record_exception("simple_seed_phase", error)

    try:
        seeds.sort(key=lambda s: layout_side(s))
    except Exception:
        pass
    for s in seeds[:10]:
        if time_left() < 3.0:
            break
        if is_overlap_free(s, tol=1e-6) and layout_side(s) < best_side - 1e-9:
            accept(s)

    try:
        max_local = 22 if n <= 90 else 18 if n <= 150 else 14
        attempt = 0
        while time_left() > 0.92 and attempt < max_local:
            attempt += 1
            if not seeds:
                break
            idx = min(len(seeds) - 1, (attempt - 1) % max(1, min(8, len(seeds))))
            base = seeds[idx].copy()
            if attempt % 4 == 0:
                base = perturb_layout(base, rng, 0.035 + 0.08 * rng.random())
            cur_side = layout_side(base)
            if cur_side <= 0.0:
                continue
            frac = 0.991 if attempt % 3 == 0 else 0.995 if attempt % 3 == 1 else 0.998
            target = max(math.sqrt(n) * 1.00001, cur_side * frac)
            if target >= best_side - 1e-10:
                target = max(math.sqrt(n) * 1.00001, best_side * 0.997)
            stop_at = time.time() + max(0.24, min(0.62, time_left() * 0.30))
            heat = 0.004 if attempt % 2 == 0 else 0.0
            cand = shrink_relax(
                base, target, rng, max_iter=(86 if n <= 110 else 62), heat=heat, stop_at=stop_at
            )
            if cand is not None and is_overlap_free(cand, tol=5e-7):
                accept(cand)
            if time_left() < 0.70:
                break
    except Exception as error:
        record_exception("local_search_phase", error)

    try:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    except Exception:
        pass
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
