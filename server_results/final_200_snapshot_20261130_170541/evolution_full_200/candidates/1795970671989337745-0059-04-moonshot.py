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
WALL_BUDGET = 6.90
HARD_BUDGET = 8.35


def time_left():
    return WALL_BUDGET - (time.time() - PROCESS_START)


def pstat(name):
    return STATS["phases"].setdefault(name, {"calls": 0, "valid": 0, "accepted": 0, "seconds": 0.0})


def record_exception(phase, error):
    if len(STATS["exceptions"]) < 60:
        STATS["exceptions"].append({"phase": phase, "type": type(error).__name__, "message": str(error)[:240]})


def tracked_phase(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            started = time.time()
            stat = pstat(name)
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


# ---------------------------------------------------------------- geometry
def geo_bounds(a):
    xy = a[:, :2]
    th = a[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
            float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)))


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
def best_global_rotation(layout, coarse=48, fine=14):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(10, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [i for i in range(cnum)
              if sides[i] <= sides[(i - 1) % cnum] + 1e-12 and sides[i] <= sides[(i + 1) % cnum] + 1e-12]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_val = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(lambda aa: rotated_side(arr, float(aa)), bounds=(a0 - span, a0 + span),
                                  method="bounded", options={"xatol": 1e-13, "maxiter": 40})
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception as error:
            record_exception("rotation_scalar", error)
            a_ref, s_ref = a0, float(sides[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(sides[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a_test in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_val - 1e-13:
            best_val, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


# ---------------------------------------------------------------- overlap engine
def neighbor_pairs(layout, radius=1.55, max_pairs=280000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(r=float(radius), output_type="ndarray")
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
        return (np.zeros((0, 4), dtype=float), np.zeros((0, 4, 2), dtype=float),
                np.zeros((0, 4), dtype=float), np.zeros((0, 4), dtype=float))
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
        first, second = neighbor_pairs(a, radius=1.78, max_pairs=300000)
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


# ---------------------------------------------------------------- seeds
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
    return center_layout(wrap_angles(np.array(pts, dtype=float)))


def diagonal_seed(n, rng, theta, spacing=1.0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    a = max(1, int(math.ceil(math.sqrt(n))))
    b = max(1, int(math.ceil(n / float(a))))
    while a * b < n:
        b += 1
    ct, st = math.cos(theta), math.sin(theta)
    pts = []
    for p in range(a):
        for q in range(b):
            pp = p - (a - 1) * 0.5
            qq = q - (b - 1) * 0.5
            x = (pp * ct - qq * st) * spacing
            y = (pp * st + qq * ct) * spacing
            pts.append([x, y, theta])
            if len(pts) >= n:
                break
        if len(pts) >= n:
            break
    return center_layout(wrap_angles(np.array(pts[:n], dtype=float)))


def random_seed(n, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    S = math.sqrt(n) * 1.30 + 1.0
    placed = []
    tries = 0
    lim = 40 * n + 800
    choices = (0.0, math.pi / 4.0, -math.pi / 4.0)
    while len(placed) < n and tries < lim:
        tries += 1
        r = rng.random()
        if r < 0.30:
            ang = float(choices[int(rng.integers(0, 3))])
        else:
            ang = float(rng.uniform(-0.55, 0.55))
        x = float(rng.uniform(-S / 2, S / 2))
        y = float(rng.uniform(-S / 2, S / 2))
        if placed:
            ch = np.asarray(placed, dtype=float)
            sep = _batch_sep(np.array([x]), np.array([y]), np.array([ang]), ch)
            if sep.size and float(np.min(sep)) < 4e-3:
                continue
        placed.append([x, y, ang])
    while len(placed) < n:
        placed.append([float(rng.uniform(-S / 2, S / 2)), float(rng.uniform(-S / 2, S / 2)), 0.0])
    return center_layout(wrap_angles(np.array(placed[:n], dtype=float)))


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


def generate_all_seeds(n, rng):
    out = []
    try:
        out.append(center_layout(grid_layout(n)))
    except Exception as error:
        record_exception("gen_grid", error)
    nv = 3 if n > 40 else 4
    for v in range(nv):
        try:
            out.append(row_stagger_seed(n, rng, v))
        except Exception as error:
            record_exception("gen_row", error)
    for v in range(nv):
        try:
            out.append(supergrid_seed(n, rng, v))
        except Exception as error:
            record_exception("gen_super", error)
    for v in range(3):
        try:
            out.append(pinwheel_seed(n, rng, v))
        except Exception as error:
            record_exception("gen_pin", error)
    for th in (math.pi / 4.0, -math.pi / 4.0, math.pi / 6.0, 0.30, 0.52):
        for sp in (1.0, 0.92):
            try:
                out.append(diagonal_seed(n, rng, th, sp))
            except Exception as error:
                record_exception("gen_diag", error)
    for _ in range(3):
        try:
            out.append(random_seed(n, rng))
        except Exception as error:
            record_exception("gen_rand", error)
    return out


# ---------------------------------------------------------------- compactor
@tracked_phase("compact_into")
def compact_into(arr, n, L, rng, max_iter=140, stop_time=None, tol=1e-7):
    try:
        a = center_layout(wrap_angles(np.asarray(arr, dtype=float))).copy()
    except Exception as error:
        record_exception("compact_prep", error)
        return None
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    half = 0.5 * float(L)
    if half <= 0.0:
        return None
    h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    if np.any(h > half + 1e-9):
        return None
    cur = layout_side(a)
    if cur > L and cur > 1e-12:
        a[:, :2] *= float(L) / cur
        a = center_layout(a)

    def boxed(aa):
        hh = 0.5 * (np.abs(np.cos(aa[:, 2])) + np.abs(np.sin(aa[:, 2])))
        return bool(np.all(np.abs(aa[:, 0]) + hh <= half + 1e-4) and
                    np.all(np.abs(aa[:, 1]) + hh <= half + 1e-4))

    def finished(aa):
        a2 = center_layout(wrap_angles(aa))
        if boxed(a2) and is_overlap_free(a2, tol=tol):
            return a2
        return None

    r = finished(a)
    if r is not None:
        return r
    iters = int(max_iter)
    jit_until = int(0.45 * iters)
    for it in range(iters):
        if time_left() < 0.04 or (stop_time is not None and time.time() > stop_time):
            break
        h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
        disp = np.zeros((n, 2), dtype=float)
        deg = np.zeros(n, dtype=float)
        f, s = neighbor_pairs(a, radius=2.10, max_pairs=400000)
        if len(f):
            sep, axes, dot, _ = pair_data(a, f, s)
            ka = np.argmax(sep, axis=1)
            msep = sep[np.arange(len(f)), ka]
            pen = np.maximum(0.0, -msep)
            act = pen > 1e-9
            if np.any(act):
                ff = f[act]
                ss = s[act]
                axv = axes[act, ka[act]]
                cb = dot[act, ka[act]]
                sg = np.where(cb >= 0.0, 1.0, -1.0)
                v = axv * sg[:, None]
                p = np.minimum(pen[act], 1.0)
                adv = 0.5 * p[:, None] * v
                disp[:, 0] += (np.bincount(ff, weights=adv[:, 0], minlength=n) -
                               np.bincount(ss, weights=adv[:, 0], minlength=n))
                disp[:, 1] += (np.bincount(ff, weights=adv[:, 1], minlength=n) -
                               np.bincount(ss, weights=adv[:, 1], minlength=n))
                deg += np.bincount(ff, minlength=n) + np.bincount(ss, minlength=n)
        for axis in (0, 1):
            for sgn in (1.0, -1.0):
                ext = sgn * a[:, axis] + h
                over = ext - half
                m = over > 1e-9
                if np.any(m):
                    disp[m, axis] -= sgn * np.minimum(over[m], 1.0)
                    deg[m] += 1.0
        if np.any(deg > 0):
            step = 0.78 if it < jit_until else 0.55
            upd = disp / np.maximum(deg, 1.0)[:, None]
            mag = np.sqrt(upd[:, 0] ** 2 + upd[:, 1] ** 2)
            capm = mag > 0.45
            if np.any(capm):
                upd[capm] *= (0.45 / mag[capm])[:, None]
            a[:, :2] += step * upd
        if it < jit_until and it % 6 == 5:
            k = max(1, n // 18)
            idx = rng.choice(n, size=int(min(k, n)), replace=False)
            a[idx, 2] += rng.normal(0.0, 0.016, size=len(idx))
            a[idx, 0] += rng.normal(0.0, 0.0035, size=len(idx))
            a[idx, 1] += rng.normal(0.0, 0.0035, size=len(idx))
            a = wrap_angles(a)
        chk = 6 if n <= 160 else 10
        if it % chk == chk - 1 or it == iters - 1:
            r = finished(a)
            if r is not None:
                return r
    a = center_layout(wrap_angles(a))
    r = finished(a)
    if r is not None:
        return r
    if stop_time is not None and time.time() > stop_time:
        return None
    try:
        ov = max_overlap_layout(a)
    except Exception:
        ov = 1.0
    if ov < 0.30:
        pol = penalty_polish(a, n, L, rng, stop_time)
        if pol is not None:
            return pol
    return None


# ---------------------------------------------------------------- penalty polish
def pair_list(a, n, radius=1.90, max_pairs=120000):
    if n <= 70:
        return np.triu_indices(n, 1)
    f, s = neighbor_pairs(a, radius=radius, max_pairs=max_pairs)
    return np.triu_indices(n, 1) if len(f) == 0 and n <= 160 else (f, s)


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
        gx = gx + np.bincount(first, weights=gxi, minlength=n) + np.bincount(second, weights=-gxi, minlength=n)
        gy = gy + np.bincount(first, weights=gyi, minlength=n) + np.bincount(second, weights=-gyi, minlength=n)
        gth = gth + np.bincount(first, weights=gthi, minlength=n) + np.bincount(second, weights=gthj, minlength=n)
    g = np.empty_like(z)
    g[0:3 * n:3] = gx
    g[1:3 * n:3] = gy
    g[2:3 * n:3] = gth
    return F, g


@tracked_phase("penalty_polish")
def penalty_polish(arr, n, L, rng, stop_time):
    a = center_layout(wrap_angles(np.asarray(arr, dtype=float))).copy()
    if a.shape != (n, 3):
        return None
    first, second = pair_list(a, n)
    if len(first) == 0 and n > 1:
        first, second = np.triu_indices(n, 1)
    z = np.empty(3 * n, dtype=float)
    z[0::3] = a[:, 0]
    z[1::3] = a[:, 1]
    z[2::3] = a[:, 2]
    lb = np.full(3 * n, -float(L) / 2.0)
    ub = np.full(3 * n, float(L) / 2.0)
    lb[2::3] = -math.pi / 4.0
    ub[2::3] = math.pi / 4.0
    bounds_list = list(zip(lb, ub))
    for rho in (200.0, 4000.0, 50000.0):
        if time_left() < 0.05 or (stop_time is not None and time.time() > stop_time):
            return None
        def fun(zv, rr=rho):
            return pack_penalty_grad(zv, n, first, second, 20.0 * rr, rr, float(L))
        try:
            res = minimize(fun, z, method="L-BFGS-B", jac=True, bounds=bounds_list,
                           options={"maxiter": 40, "maxfun": 220, "ftol": 1e-12, "gtol": 1e-7})
            z = res.x
        except Exception as error:
            record_exception("penalty_polish_lbfgs", error)
            return None
    new = np.empty((n, 3), dtype=float)
    new[:, 0] = z[0::3]
    new[:, 1] = z[1::3]
    new[:, 2] = z[2::3]
    new = center_layout(wrap_angles(new))
    if np.all(np.isfinite(new)) and layout_side(new) <= float(L) + 1e-4 and is_overlap_free(new, tol=1e-7):
        return new
    return None


# ---------------------------------------------------------------- LP compaction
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
    d_sel = dot_d[idx, k]
    sgn = np.where(d_sel >= 0.0, 1.0, -1.0)
    data = np.concatenate([-sgn * a_sel[:, 0], -sgn * a_sel[:, 1], sgn * a_sel[:, 0], sgn * a_sel[:, 1]])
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
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list, method="highs")
    except Exception as error:
        record_exception("lp_solve", error)
        return None
    if not res.success:
        return None
    new_arr = a.copy()
    new_arr[:, 0] = res.x[:n]
    new_arr[:, 1] = res.x[n:2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


@tracked_phase("lp_compact")
def lp_compact(arr, n, rng, randomize=0.0, max_outer=1):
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
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, layout_side(new)
        cur = new
        last = new
    return (last, layout_side(last)) if last is not None and is_overlap_free(last, tol=1e-6) else None


# ---------------------------------------------------------------- shrink chain
@tracked_phase("make_valid")
def make_valid(raw, n, rng, stop_time):
    try:
        a = center_layout(wrap_angles(np.asarray(raw, dtype=float)))
    except Exception:
        return None
    if a.ndim != 2 or a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    L0 = layout_side(a)
    if L0 <= 1e-9:
        return None
    for mult in (1.0, 1.04, 1.10, 1.20, 1.35):
        if time_left() < 0.18:
            return None
        target = L0 * mult if mult > 1.0 else max(L0, 1e-3)
        per = min(stop_time, time.time() + 0.45) if stop_time is not None else time.time() + 0.45
        if per <= time.time():
            return None
        res = compact_into(a, n, target, rng,
                           max_iter=100 if n <= 90 else 78 if n <= 150 else 58,
                           stop_time=per, tol=1e-6)
        if res is not None:
            return res
    return None


@tracked_phase("shrink_chain")
def shrink_chain(seed, n, rng, floor_side, stop_time):
    try:
        a = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    except Exception:
        return None
    if a.shape != (n, 3) or not np.all(np.isfinite(a)):
        return None
    if not is_overlap_free(a, tol=1e-6):
        return None
    cur = layout_side(a)
    best = a.copy()
    best_side = cur
    eps = 0.03
    steps = 0
    max_steps = 14 if n <= 80 else 9
    while steps < max_steps:
        steps += 1
        if time.time() > stop_time or time_left() < 0.30:
            break
        target = cur * (1.0 - eps)
        if target < floor_side:
            target = floor_side
        if target >= cur - 1e-9:
            break
        per = min(stop_time, time.time() + max(0.15, min(0.55, (stop_time - time.time()) * 0.55)))
        if per <= time.time():
            break
        itmax = 150 if n <= 60 else 100 if n <= 130 else 70
        res = compact_into(a, n, target, rng, max_iter=itmax, stop_time=per)
        if res is not None:
            s2 = layout_side(res)
            if s2 < cur - 1e-9:
                a = res
                cur = s2
                if s2 < best_side - 1e-9:
                    best = a.copy()
                    best_side = s2
                eps = min(0.06, eps * 1.4)
                continue
        eps *= 0.5
        if eps < 3e-3:
            break
    return best


# ---------------------------------------------------------------- IO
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
    STATS.update({"n": nv, "seed": int(os.environ.get("SEARCH_SEED", "0")),
                  "cold_start": os.environ.get("SEARCH_COLD_START") == "1",
                  "best_side": best, "final_best_side": best,
                  "valid_seeds": int(STATS.get("valid_seeds", 0)),
                  "accepted_improvements": int(STATS.get("accepted_improvements", 0)),
                  "elapsed": time.time() - PROCESS_START})
    _dump_json(STATS_PATH, STATS)


def _valid_layout_for_n(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim == 2 and arr.shape == (n, 3) and np.all(np.isfinite(arr)) and is_overlap_free(arr, tol=1e-6):
        return arr
    return None


# ---------------------------------------------------------------- driver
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
    alarm_set = False

    def _watchdog(signum, frame):
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        except Exception:
            pass
        try:
            arr = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
            if arr.ndim != 2 or len(arr) != n or not is_overlap_free(arr, tol=1e-6):
                arr = center_layout(grid_layout(n))
            val = arr.tolist()
            cache[key] = val
            _dump_json(INCUMBENTS, cache)
            _dump_json(RESULT, {key: val})
            STATS.update({"n": n, "elapsed": time.time() - PROCESS_START,
                          "best_side": layout_side(val) if val else None,
                          "final_best_side": layout_side(val) if val else None,
                          "valid_seeds": int(STATS.get("valid_seeds", 0)),
                          "accepted_improvements": int(STATS.get("accepted_improvements", 0))})
            _dump_json(STATS_PATH, STATS)
        except Exception as error:
            record_exception("watchdog", error)
        os._exit(0)

    try:
        signal.signal(signal.SIGALRM, _watchdog)
        rem = HARD_BUDGET - (time.time() - PROCESS_START)
        if rem > 0.05:
            signal.setitimer(signal.ITIMER_REAL, float(rem))
            alarm_set = True
    except Exception as error:
        record_exception("set_alarm", error)
        alarm_set = False

    def accept(cand):
        nonlocal best_layout, best_side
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
            STATS["accepted_improvements"] = int(STATS.get("accepted_improvements", 0)) + 1
            st = pstat("accept")
            st["accepted"] += 1
            return True
        return False

    try:
        if time_left() > 1.0:
            rot = best_global_rotation(best_layout, coarse=48 if n <= 160 else 30, fine=14 if n <= 160 else 8)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("init_rotation", error)

    floor = math.sqrt(n)
    novel_end = PROCESS_START + 0.58 * WALL_BUDGET

    # --- Phase A: novel primitives + compaction (reserved >= 35% budget)
    raw_seeds = []
    try:
        raw_seeds = generate_all_seeds(n, rng)
    except Exception as error:
        record_exception("gen_seeds", error)
    max_try = 8 if n > 120 else 12 if n > 60 else 18
    valid_list = []
    count = 0
    for raw in raw_seeds:
        if count >= max_try or time_left() < 1.2 or time.time() > novel_end:
            break
        count += 1
        sv = make_valid(raw, n, rng, novel_end)
        if sv is not None:
            STATS["valid_seeds"] = int(STATS.get("valid_seeds", 0)) + 1
            valid_list.append(sv)
            if layout_side(sv) < best_side - 1e-9:
                accept(sv)
    valid_list.sort(key=lambda a: layout_side(a))
    for sv in valid_list[:3]:
        if time_left() < 0.9 or time.time() > novel_end:
            break
        per = min(novel_end, time.time() + max(0.45, (novel_end - time.time()) * 0.7))
        got = shrink_chain(sv, n, rng, floor, per)
        if got is not None:
            accept(got)
    if time_left() > 0.9 and time.time() < novel_end:
        per = min(novel_end, time.time() + 0.85)
        got = shrink_chain(best_layout, n, rng, floor, per)
        if got is not None:
            accept(got)

    # --- Phase B: local perturb-compact / rotation / LP
    b_end = PROCESS_START + WALL_BUDGET - 0.35
    while time_left() > 0.55 and time.time() < b_end:
        r = rng.random()
        if r < 0.52:
            try:
                p = perturb_layout(best_layout, rng, 0.02 + 0.12 * rng.random())
            except Exception as error:
                record_exception("phaseB_perturb", error)
                continue
            target = max(floor, best_side * (0.90 + 0.08 * rng.random()))
            per = min(time.time() + 0.50, b_end)
            if per <= time.time():
                break
            res = compact_into(p, n, target, rng, max_iter=110 if n <= 90 else 75, stop_time=per)
            if res is not None:
                accept(res)
        elif r < 0.76:
            try:
                rot = best_global_rotation(best_layout, coarse=32, fine=8)
                if layout_side(rot) < best_side - 1e-12:
                    accept(rot)
            except Exception as error:
                record_exception("phaseB_rotation", error)
        else:
            if n <= 200 and time_left() > 1.0:
                try:
                    lpr = lp_compact(best_layout, n, rng, randomize=0.2, max_outer=1)
                except Exception as error:
                    record_exception("phaseB_lp", error)
                    lpr = None
                if lpr is not None:
                    accept(lpr[0])
            else:
                try:
                    p = perturb_layout(best_layout, rng, 0.05)
                except Exception:
                    p = None
                if p is not None:
                    per = min(time.time() + 0.40, b_end)
                    if per > time.time():
                        res = compact_into(p, n, max(floor, best_side * 0.97), rng,
                                           max_iter=80, stop_time=per)
                        if res is not None:
                            accept(res)

    try:
        if time_left() > 0.25:
            rot = best_global_rotation(best_layout, coarse=96 if n <= 180 else 48,
                                       fine=24 if n <= 180 else 10)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception as error:
        record_exception("final_rotation", error)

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
        gr = certify_candidate(n, g)
        final = center_layout(gr[0]) if gr is not None else g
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
