import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parents[1]
INCUMBENTS = Path(__file__).with_name("incumbents.json")
BLOCKS_FILE = Path(__file__).with_name("blocks.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 8.30
START_TIME = time.time()
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8
ADAPTIVE_N_MAX = 360
LARGE_LIGHT_N_MIN = 680
EXTRA_BLOCKS = {}


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(arr):
    xy = arr[:, :2]
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)), float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)), float(np.max(xy[:, 1] + h)),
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


def best_global_rotation(layout, coarse=84, fine=20):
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
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda a: rotated_side(arr, float(a)),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 44},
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


def staggered_grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.zeros((n, 3), dtype=float)
    for i in range(n):
        r = i // w
        c = i % w
        arr[i, 0] = c + 0.5 + (0.5 if (r % 2) else 0.0)
        arr[i, 1] = r + 0.5
    return center_layout(arr)


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=60000):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 22:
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


def is_overlap_free(layout, radius=CHECK_RADIUS, tol=1e-7):
    arr = np.asarray(layout, dtype=float)
    n = len(arr)
    if n <= 1:
        return True
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=100000)
    if len(f) == 0:
        return True
    return bool(max_overlap(arr, f, s) <= tol)


def perturb_layout(layout, rng, pos_sigma, ang_sigma, rotate_prob=0.0):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    arr[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    arr[:, 2] += rng.normal(0.0, ang_sigma, n)
    if rotate_prob > 0.0 and n:
        mask = rng.random(n) < rotate_prob
        if np.any(mask):
            arr[mask, 2] += rng.choice([-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0],
                                       size=int(np.sum(mask)))
    return wrap_angles(center_layout(arr))


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003):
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
        h_a = 0.5 * (np.sign(duj_i) * (apx * c_j + apy * s_j) +
                     np.sign(dvj_i) * (apx * (-s_j) + apy * c_j))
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
        h_i = 0.5 * (np.sign(du_i) * (apx * c_i + apy * s_i) +
                     np.sign(dv_i) * (apx * (-s_i) + apy * c_i))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(gth, first[jj], cf * 0.5 * (np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
    return energy


def energy_grad(flat, n, first, second, half_side):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    bx, by = np.abs(x) + h - half_side, np.abs(y) + h - half_side
    bx_pos, by_pos = np.maximum(bx, 0.0), np.maximum(by, 0.0)
    energy = float(np.sum(bx_pos ** 2) + np.sum(by_pos ** 2))
    gx = 2.0 * bx_pos * np.sign(x)
    gy = 2.0 * by_pos * np.sign(y)
    gth = 2.0 * (bx_pos + by_pos) * h_prime
    if n > 1 and len(first):
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, 1.0, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def relax_energy(layout, side, n, first, second, maxiter=90):
    layout = center_layout(np.asarray(layout, dtype=float))
    half = side / 2.0
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            energy_grad, x0, args=(n, first, second, half), method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10, "maxls": 35, "maxcor": 20},
        )
        return center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)), res
    except Exception:
        return layout, None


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


def direct_relax(layout, n, first, second, penalty=100.0, maxiter=120):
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
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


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


def random_layout_target(n, target, rng):
    arr = np.zeros((n, 3), dtype=float)
    if n <= 0:
        return arr
    half = 0.5 * float(max(target, 1.0))
    theta = rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0, np.pi / 2.0], size=n)
    theta = theta + rng.normal(0.0, 0.055, n)
    h = 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))
    lo = -half + h
    hi = half - h
    bad = lo > hi
    if np.any(bad):
        mid = 0.5 * (lo[bad] + hi[bad])
        lo[bad] = mid
        hi[bad] = mid
    arr[:, 0] = rng.uniform(lo, hi)
    arr[:, 1] = rng.uniform(lo, hi)
    arr[:, 2] = theta
    return wrap_angles(center_layout(arr))


def get_cached(m, layouts):
    key = str(m)
    for pool in (layouts, EXTRA_BLOCKS):
        if key not in pool:
            continue
        val = pool[key]
        if not isinstance(val, (list, tuple, np.ndarray)):
            continue
        try:
            arr = np.asarray(val, dtype=float)
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
            return center_layout(wrap_angles(arr))
    return None


def compose_grid_patch(n, m, blk, corner=0):
    try:
        blk = center_layout(np.asarray(blk, dtype=float))
    except Exception:
        return None
    if len(blk) != m or not np.all(np.isfinite(blk)):
        return None
    bs = layout_side(blk)
    if bs <= 1e-12:
        return None
    b = int(math.ceil(bs - 1e-9))
    if b < 1:
        return None
    k2 = n - m + b * b
    if k2 <= 0:
        return None
    K = math.isqrt(k2)
    if K * K != k2 or K < b:
        return None
    if K * K < n:
        return None
    minx, maxx, miny, maxy = bounds(blk)
    if maxx - minx > b + 1e-7 or maxy - miny > b + 1e-7:
        return None
    x0 = 0 if corner in (0, 2) else K - b
    y0 = 0 if corner in (0, 1) else K - b
    arr = blk.copy()
    arr[:, 0] += x0 - minx
    arr[:, 1] += y0 - miny
    rest = []
    for row in range(K):
        for col in range(K):
            if x0 <= col < x0 + b and y0 <= row < y0 + b:
                continue
            rest.append([col + 0.5, row + 0.5, 0.0])
    if len(arr) + len(rest) != n:
        return None
    if rest:
        arr = np.vstack([arr, np.asarray(rest, dtype=float)])
    return wrap_angles(center_layout(arr))


def build_constructive_seeds(n, layouts, rng, deadline, best_side, budget=40):
    seeds = []
    if n <= 2:
        return seeds

    key_set = set()
    for pool in (layouts, EXTRA_BLOCKS):
        for k in pool.keys():
            try:
                m = int(k)
            except Exception:
                continue
            if 1 <= m < n:
                key_set.add(m)

    k = math.isqrt(n)
    r = n - k * k
    if r > 0 and k >= 3:
        for b in range(k - 1, max(1, k - 7), -1):
            m = b * b + r
            if 1 <= m < n:
                key_set.add(m)
        for b in (2, 3, 4, 5, 6, 7, 8):
            if b < k:
                m = b * b + r
                if 1 <= m < n:
                    key_set.add(m)

    base = get_cached(n - 1, layouts) if n > 1 else None
    if base is not None and len(base) == n - 1 and time_left() > 1.0 and time.time() < deadline:
        arr0 = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr0)
        for kk in range(8):
            if len(seeds) >= budget or time_left() < 0.9 or time.time() > deadline:
                break
            if kk < 4:
                x = rng.uniform(minx - 0.3, maxx + 0.3)
                y = rng.uniform(miny - 0.3, maxy + 0.3)
            else:
                side_id = kk % 4
                off = 0.55
                if side_id == 0:
                    x, y = maxx + off, rng.uniform(miny, maxy)
                elif side_id == 1:
                    x, y = minx - off, rng.uniform(miny, maxy)
                elif side_id == 2:
                    x, y = rng.uniform(minx, maxx), maxy + off
                else:
                    x, y = rng.uniform(minx, maxx), miny - off
            theta = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0])) + rng.normal(0.0, 0.02)
            cand = np.vstack([arr0, [x, y, theta]])
            cand = wrap_angles(center_layout(cand))
            if len(cand) == n and np.all(np.isfinite(cand)) and is_overlap_free(cand):
                seeds.append(cand)

    for m in sorted(key_set):
        if len(seeds) >= budget or time_left() < 0.9 or time.time() > deadline:
            break
        blk = get_cached(m, layouts)
        if blk is None:
            continue
        try:
            blk_rot = best_global_rotation(blk, coarse=28, fine=8)
            if layout_side(blk_rot) < layout_side(blk) - 1e-10:
                blk = blk_rot
        except Exception:
            pass

        for mx, my in ((False, False), (True, False), (False, True), (True, True)):
            if len(seeds) >= budget or time_left() < 0.9 or time.time() > deadline:
                break
            var = blk.copy()
            if mx:
                var[:, 0] *= -1.0
                var[:, 2] *= -1.0
            if my:
                var[:, 1] *= -1.0
                var[:, 2] *= -1.0
            var = wrap_angles(center_layout(var))
            bs = layout_side(var)
            b = int(math.ceil(bs - 1e-9))
            if b < 1:
                continue
            k2 = n - m + b * b
            if k2 <= 0:
                continue
            K = math.isqrt(k2)
            if K * K != k2 or K < b or K * K < n:
                continue
            if K > best_side + 1.75 and K > math.sqrt(n) + 1.5:
                continue
            for corner in range(4):
                if len(seeds) >= budget or time_left() < 0.9 or time.time() > deadline:
                    break
                cand = compose_grid_patch(n, m, var, corner)
                if cand is None:
                    continue
                if len(cand) == n and np.all(np.isfinite(cand)) and is_overlap_free(cand):
                    seeds.append(cand)

    uniq = []
    seen = set()
    seeds.sort(key=layout_side)
    for cand in seeds:
        s = layout_side(cand)
        arr = np.asarray(cand, dtype=float)
        sig = tuple(np.round(arr[:min(len(arr), 5), :3].ravel(), 5))
        key = (round(s, 7), sig)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(cand)
        if len(uniq) >= budget:
            break
    return uniq


def crossover_layouts(n, a, b, rng):
    A = center_layout(wrap_angles(np.asarray(a, dtype=float))).copy()
    B = center_layout(wrap_angles(np.asarray(b, dtype=float))).copy()
    if len(A) != n or len(B) != n:
        return A if len(A) == n else grid_layout(n)
    ang = float(rng.choice([0.0, 0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
    if abs(ang) > 1e-15:
        B = rotate_layout(B, ang)
    else:
        B = center_layout(B)
    idx = np.arange(n, dtype=int)
    try:
        tree = cKDTree(np.ascontiguousarray(B[:, :2]))
        _, nn = tree.query(A[:, :2], k=1)
        nn = np.asarray(nn, dtype=int).reshape(-1)
        if len(nn) == n:
            idx = nn
    except Exception:
        pass
    child = A.copy()
    w = rng.uniform(0.20, 0.80, (n, 1))
    blend = w * A[:, :2] + (1.0 - w) * B[idx, :2]
    child[:, :2] = blend
    proj_ang = float(rng.uniform(0.0, math.pi))
    cx, cy = math.cos(proj_ang), math.sin(proj_ang)
    proj = A[:, 0] * cx + A[:, 1] * cy
    cut = float(np.median(proj)) + float(rng.normal(0.0, 0.1 * max(1e-6, layout_side(A))))
    take_b = proj > cut
    if rng.random() < 0.70 and np.any(take_b):
        child[take_b, :2] = B[idx[take_b], :2]
    use_a_ang = rng.random(n) < 0.5
    child[:, 2] = np.where(use_a_ang, A[:, 2], B[idx, 2])
    diff = np.abs(A[:, 2] - B[idx, 2])
    close = diff < math.pi / 8.0
    child[close, 2] = 0.5 * A[close, 2] + 0.5 * B[idx[close], 2]
    child[:, :2] += rng.normal(0.0, 0.005 + 0.020 / math.sqrt(n + 1.0), (n, 2))
    child[:, 2] += rng.normal(0.0, 0.025, n)
    return wrap_angles(center_layout(child))


def repair_to_target(n, cand, target, rng, deadline, quick=False):
    if target <= 1e-9:
        return None
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    f, s = neighbor_pairs(arr, radius=OPT_RADIUS + 0.8, max_pairs=90000)
    iters = 88 if quick else (150 if n <= 120 else 118 if n <= 420 else 78)
    rep = pbd_repair(arr, target, n, f, s, rng, iters=iters)
    if rep is not None:
        out = center_layout(rep[0])
        if len(out) == n and np.all(np.isfinite(out)) and is_overlap_free(out):
            return out
    if not quick and n <= 480 and time.time() < deadline and time_left() > 0.5:
        rel, _ = relax_energy(arr, target, n, f, s, maxiter=70 if n <= 260 else 45)
        f2, s2 = neighbor_pairs(rel, radius=OPT_RADIUS + 0.8, max_pairs=90000)
        rep = pbd_repair(rel, target, n, f2, s2, rng, iters=84 if n <= 420 else 60)
        if rep is not None:
            out = center_layout(rep[0])
            if len(out) == n and np.all(np.isfinite(out)) and is_overlap_free(out):
                return out
    if not quick and n <= 280 and time.time() < deadline and time_left() > 0.55:
        out, _, ov = direct_relax(arr, n, f, s, penalty=110.0, maxiter=60)
        if ov <= 1e-8 and len(out) == n and np.all(np.isfinite(out)) and is_overlap_free(out):
            return center_layout(out)
    return None


def population_search(n, best_layout, best_side, seeds, rng, deadline):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)
    lower = math.sqrt(float(n)) * 0.9998
    popsize = 14 if n <= 80 else 10 if n <= 260 else 7 if n <= 520 else 5
    pop = []

    def add_pop(side, arr):
        if len(arr) != n or not np.all(np.isfinite(arr)):
            return
        if not is_overlap_free(arr):
            return
        side = float(layout_side(arr))
        for old_side, _ in pop:
            if abs(old_side - side) < 1e-10:
                return
        pop.append((side, center_layout(np.asarray(arr, dtype=float)).copy()))

    add_pop(best_side, best_layout)
    for seed in seeds:
        if time.time() > deadline or time_left() < 0.55:
            break
        if len(pop) >= popsize * 2:
            break
        arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
        if len(arr) == n and np.all(np.isfinite(arr)) and is_overlap_free(arr):
            add_pop(layout_side(arr), arr)

    attempts = 0
    while len(pop) < popsize and attempts < 16 and time.time() < deadline and time_left() > 0.65:
        attempts += 1
        t = best_side * (1.0 + rng.uniform(0.0, 0.10))
        arr = random_layout_target(n, t, rng)
        out = repair_to_target(n, arr, t, rng, deadline, quick=True)
        if out is not None:
            add_pop(layout_side(out), out)
    if len(pop) < 2:
        g = grid_layout(n)
        if is_overlap_free(g):
            add_pop(layout_side(g), g)
    pop.sort(key=lambda t: t[0])
    if len(pop) > popsize:
        pop[:] = pop[:popsize]

    delta = 0.004
    fails = 0
    it = 0

    def pick_parent():
        if len(pop) == 1:
            return pop[0]
        a = int(rng.integers(0, len(pop)))
        b = int(rng.integers(0, len(pop)))
        return pop[a] if pop[a][0] < pop[b][0] else pop[b]

    while time_left() > 0.42 and time.time() < deadline:
        it += 1
        if not pop:
            add_pop(best_side, best_layout)
        if len(pop) == 0:
            break
        sideA, A = pick_parent()
        sideB, B = pick_parent()
        base = min(sideA, sideB, best_side)
        target = base * (1.0 - delta)
        if target < lower:
            target = lower * 1.0001
        if target >= base - 1e-10:
            target = max(lower * 1.0001, base - max(1e-5, base * 1e-4))
        child = crossover_layouts(n, A, B, rng)
        if rng.random() < 0.38:
            child = perturb_layout(
                child, rng,
                0.0025 + 0.013 / math.sqrt(n + 1.0),
                0.020 + 0.060 * rng.random(),
                rotate_prob=0.045,
            )
        out = repair_to_target(n, child, target, rng, deadline, quick=(it % 4 == 0))
        if out is not None:
            s = layout_side(out)
            improved = False
            if s < best_side - 1e-9:
                res = certify_candidate(n, out)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    improved = True
                    delta = min(0.032, delta * 1.20 + 0.0004)
                    fails = 0
                    add_pop(best_side, best_layout)
            if len(pop) < popsize:
                add_pop(s, out)
            elif s < pop[-1][0] - 1e-9 or rng.random() < 0.13:
                pop.append((s, center_layout(np.asarray(out, dtype=float)).copy()))
                pop.sort(key=lambda t: t[0])
                if len(pop) > popsize:
                    pop[:] = pop[:popsize]
            if not improved:
                if s < base - 1e-9:
                    delta = min(0.040, delta * 1.06)
                else:
                    fails += 1
                    delta *= 0.93
        else:
            fails += 1
            delta *= 0.90

        if it % 9 == 0 and time.time() < deadline and time_left() > 0.65:
            tgt = max(lower * 1.0001, best_side * (1.0 - max(0.0012, delta * 1.8)))
            start = perturb_layout(
                best_layout, rng,
                0.0035 + 0.014 / math.sqrt(n + 1.0),
                0.030 + 0.080 * rng.random(),
                rotate_prob=0.060,
            )
            out2 = repair_to_target(n, start, tgt, rng, deadline, quick=False)
            if out2 is not None:
                s2 = layout_side(out2)
                if s2 < best_side - 1e-9:
                    res = certify_candidate(n, out2)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                        delta = min(0.035, delta * 1.25 + 0.0005)
                        add_pop(best_side, best_layout)
                if len(pop) < popsize:
                    add_pop(s2, out2)

        if fails > popsize * 6:
            fails = 0
            if delta < 0.0010:
                delta = 0.0035 + 0.0045 * rng.random()
            for _ in range(2):
                if time.time() > deadline or time_left() < 0.60:
                    break
                t = best_side * (1.0 + rng.uniform(0.0, 0.12))
                arr = random_layout_target(n, t, rng)
                out3 = repair_to_target(n, arr, t, rng, deadline, quick=True)
                if out3 is not None:
                    add_pop(layout_side(out3), out3)
            pop.sort(key=lambda t: t[0])
            if len(pop) > popsize:
                pop[:] = pop[:popsize]
            if not pop:
                add_pop(best_side, best_layout)

        if delta < 1e-5:
            delta = 0.003 + 0.005 * rng.random()

    return best_layout, best_side


def local_squeeze(n, best_layout, best_side, rng, deadline, max_rounds=90):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)
    cur_layout = best_layout.copy()
    cur_side = best_side
    shrink = 0.010
    fails = 0
    rounds = 0
    lower = math.sqrt(float(n)) * 0.9998
    while rounds < max_rounds and time_left() > 0.42 and time.time() < deadline:
        rounds += 1
        target = cur_side * (1.0 - shrink)
        if target < lower:
            target = lower * 1.0001
        if target >= cur_side - 1e-10:
            shrink *= 0.72
            if shrink < 1.5e-5:
                break
            continue
        f, s = neighbor_pairs(cur_layout, radius=OPT_RADIUS + 0.7, max_pairs=80000)
        iters = 155 if n <= 120 else 120 if n <= 420 else 78
        rep = pbd_repair(cur_layout, target, n, f, s, rng, iters=iters)
        ok = False
        if rep is not None:
            cand = center_layout(rep[0])
            cs = layout_side(cand)
            if cs <= target + 1e-6 and is_overlap_free(cand):
                if cs < best_side - 1e-12:
                    res = certify_candidate(n, cand)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                cur_layout, cur_side = cand, cs
                shrink = min(0.050, shrink * 1.13)
                fails = 0
                ok = True
        if not ok:
            fails += 1
            shrink *= 0.74
            if fails >= 4:
                cur_layout = perturb_layout(
                    best_layout, rng,
                    0.0045 + 0.014 / math.sqrt(n + 1.0),
                    0.030 + 0.060 * rng.random(),
                    rotate_prob=0.055,
                )
                cur_side = layout_side(cur_layout)
                fails = 0
            if shrink < 1.5e-5:
                break
    return best_layout, best_side


def direct_polish(n, best_layout, best_side, rng, deadline):
    if n <= 1 or n > 320 or time_left() < 0.90 or time.time() > deadline:
        return best_layout, best_side
    try:
        f, s = neighbor_pairs(best_layout, radius=OPT_RADIUS + 0.8, max_pairs=80000)
        for penalty in (95.0, 145.0):
            if time.time() > deadline or time_left() < 0.55:
                break
            out, _, ov = direct_relax(best_layout, n, f, s, penalty=penalty, maxiter=95)
            if ov <= 1e-8 and len(out) == n and np.all(np.isfinite(out)) and is_overlap_free(out):
                res = certify_candidate(n, out)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    f, s = neighbor_pairs(best_layout, radius=OPT_RADIUS + 0.8, max_pairs=80000)
    except Exception:
        pass
    return best_layout, best_side


def adaptive_intensify(n, layout, side, rng, deadline, max_iters=60):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side

    def attempt(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    try:
        if time_left() > 0.8:
            rot = best_global_rotation(best_layout, coarse=72, fine=18)
            attempt(rot)
    except Exception:
        pass

    try:
        first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=80000)
    except Exception:
        return best_layout, best_side

    delta = 0.0035
    fails = 0
    it = 0
    lower = math.sqrt(float(n)) * 0.9998
    while it < max_iters and time_left() > 0.55 and time.time() < deadline:
        it += 1
        target = best_side * (1.0 - delta)
        if target < lower:
            target = lower * 1.0001
        if target >= best_side - 1e-10:
            target = max(lower * 1.0001, best_side - max(1e-5, best_side * 1e-4))
        move = int(rng.integers(0, 100))
        improved = False
        try:
            if move < 28:
                rep = pbd_repair(best_layout, target, n, first, second, rng,
                                 iters=120 if n <= 220 else 90)
                if rep is not None:
                    improved = attempt(rep[0])
            elif move < 52:
                out, _, ov = direct_relax(best_layout, n, first, second,
                                          penalty=110.0,
                                          maxiter=90 if n <= 200 else 65)
                if ov <= 1e-8:
                    improved = attempt(out)
                if not improved and time_left() > 0.8:
                    rep = pbd_repair(out, target, n, first, second, rng, iters=100)
                    if rep is not None:
                        improved = attempt(rep[0])
            elif move < 76:
                sigma = 0.003 + 0.012 / math.sqrt(n + 1.0)
                start = perturb_layout(
                    best_layout, rng,
                    sigma * (0.7 + 0.6 * rng.random()),
                    0.02 + 0.05 * rng.random(),
                    rotate_prob=0.04,
                )
                rel, _ = relax_energy(start, target, n, first, second,
                                      maxiter=80 if n <= 240 else 55)
                rep = pbd_repair(rel, target, n, first, second, rng, iters=105)
                if rep is not None:
                    improved = attempt(rep[0])
            elif move < 90:
                rel, _ = relax_energy(best_layout, target, n, first, second,
                                      maxiter=85 if n <= 240 else 55)
                rep = pbd_repair(rel, target, n, first, second, rng, iters=105)
                if rep is not None:
                    improved = attempt(rep[0])
            else:
                ang = float(rng.normal(0.0, 0.03))
                start = rotate_layout(best_layout, ang)
                rel, _ = relax_energy(start, target, n, first, second,
                                      maxiter=70 if n <= 240 else 50)
                rep = pbd_repair(rel, target, n, first, second, rng, iters=95)
                if rep is not None:
                    improved = attempt(rep[0])
        except Exception:
            improved = False

        if improved:
            fails = 0
            delta = min(0.045, delta * 1.45)
            try:
                first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS + 0.7, max_pairs=80000)
            except Exception:
                pass
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.0035
            if fails > max(8, max_iters // 3):
                break
    return best_layout, best_side


def large_light_squeeze(n, layout, side, rng, deadline, max_rounds=6):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side
    cur_layout = best_layout.copy()
    cur_side = best_side
    for _ in range(max_rounds):
        if time_left() < 0.75 or time.time() > deadline:
            break
        f, s = neighbor_pairs(cur_layout, radius=OPT_RADIUS, max_pairs=50000)
        target = cur_side * (0.997 if n < 1200 else 0.998)
        rep = pbd_repair(cur_layout, target, n, f, s, rng,
                         iters=50 if n < 1000 else 35)
        if rep is None:
            break
        res = certify_candidate(n, rep[0])
        if res is None or res[1] >= cur_side - 1e-12:
            break
        cur_layout, cur_side = res[0], res[1]
        if cur_side < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
    return best_layout, best_side


def main():
    puzzles = []
    try:
        loaded = json.loads((ROOT / "puzzles.json").read_text())
        if isinstance(loaded, list):
            puzzles = loaded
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

    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                for kk, val in extra.items():
                    if isinstance(val, list):
                        EXTRA_BLOCKS[kk] = val
        except Exception:
            pass

    layouts = {k: v for k, v in cached.items() if isinstance(v, list)}

    if requested is None:
        out = {}
        merged = dict(cached)
        keys = puzzles if puzzles else sorted(layouts.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
        for n in keys:
            key = str(n)
            try:
                n_val = int(n)
            except Exception:
                continue
            arr = None
            if key in layouts:
                try:
                    cand = center_layout(wrap_angles(np.asarray(layouts[key], dtype=float)))
                    if (cand.ndim == 2 and cand.shape[1] == 3 and len(cand) == n_val
                            and np.all(np.isfinite(cand)) and is_overlap_free(cand)):
                        arr = cand
                except Exception:
                    arr = None
            if arr is None:
                arr = center_layout(grid_layout(n_val))
            out[key] = arr.tolist()
            merged[key] = out[key]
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
    rng = np.random.default_rng()

    best_layout = None
    best_side = float("inf")
    best_result = None
    if key in layouts:
        res = certify_candidate(n, layouts[key])
        if res is not None:
            best_layout, best_side, best_result = res

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side, best_result = res
        else:
            best_layout, best_side = g, layout_side(g)

    def write_output(kk, layout):
        key_str = str(kk)
        n_val = int(key_str)
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        except Exception:
            arr = center_layout(grid_layout(n_val))
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n_val or not np.all(np.isfinite(arr)):
            arr = center_layout(grid_layout(n_val))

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
        old_ok = False
        old_side = float("inf")
        old = merged.get(key_str)
        if old is not None:
            try:
                old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                if (old_arr.ndim == 2 and old_arr.shape[1] == 3 and len(old_arr) == n_val
                        and np.all(np.isfinite(old_arr))):
                    old_ok = True
                    old_side = layout_side(old_arr)
            except Exception:
                old_ok = False

        if valid_new:
            if (not old_ok) or new_side <= old_side + 1e-9:
                merged[key_str] = arr.tolist()
        elif not old_ok:
            merged[key_str] = center_layout(grid_layout(n_val)).tolist()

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
        out[key_str] = merged.get(key_str, center_layout(grid_layout(n_val)).tolist())
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if n <= 1:
        write_output(key, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.62

    try:
        if time_left() > 0.8:
            rot = best_global_rotation(best_layout, coarse=96, fine=26)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
    except Exception:
        pass

    seeds = []
    try:
        seeds.append(best_layout)
        seeds.append(grid_layout(n))
        stag = staggered_grid_layout(n)
        seeds.append(stag)
        seeds.append(rotate_layout(stag, math.pi / 4.0))
    except Exception:
        pass

    try:
        if time_left() > 1.2 and time.time() < deadline:
            seeds.extend(build_constructive_seeds(n, layouts, rng, deadline, best_side, budget=40))
    except Exception:
        pass

    for seed in list(seeds):
        if time_left() < 0.75 or time.time() > deadline:
            break
        try:
            arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
        except Exception:
            continue
        if len(arr) != n or not np.all(np.isfinite(arr)):
            continue
        if not is_overlap_free(arr):
            continue
        s = layout_side(arr)
        if s < best_side - 1e-9:
            res = certify_candidate(n, arr)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side, best_result = res

    try:
        if n <= 680 and time_left() > 1.35 and time.time() < deadline:
            pop_deadline = min(deadline, time.time() + max(0.75, time_left() - 1.05))
            if pop_deadline > time.time() + 0.10:
                bl, bs = population_search(n, best_layout, best_side, seeds, rng, pop_deadline)
                if bs < best_side - 1e-12:
                    res = certify_candidate(n, bl)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
    except Exception:
        pass

    try:
        if n <= ADAPTIVE_N_MAX and time_left() > 1.6 and time.time() < deadline:
            ad_deadline = min(deadline, time.time() + max(0.45, time_left() - 1.05))
            if ad_deadline > time.time() + 0.08:
                bl, bs = adaptive_intensify(
                    n, best_layout, best_side, rng, ad_deadline,
                    max_iters=75 if n <= 180 else 50,
                )
                if bs < best_side - 1e-12:
                    res = certify_candidate(n, bl)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
    except Exception:
        pass

    try:
        if time_left() > 0.72 and time.time() < deadline:
            if n <= LARGE_LIGHT_N_MIN:
                sq_deadline = min(deadline, time.time() + max(0.35, time_left() - 0.45))
                if sq_deadline > time.time() + 0.08:
                    bl, bs = local_squeeze(n, best_layout, best_side, rng, sq_deadline)
                    if bs < best_side - 1e-12:
                        res = certify_candidate(n, bl)
                        if res is not None and res[1] < best_side - 1e-12:
                            best_layout, best_side, best_result = res
            else:
                bl, bs = large_light_squeeze(
                    n, best_layout, best_side, rng, deadline,
                    max_rounds=8 if n < 1400 else 5,
                )
                if bs < best_side - 1e-12:
                    res = certify_candidate(n, bl)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, best_result = res
    except Exception:
        pass

    try:
        if time_left() > 0.55 and time.time() < deadline:
            bl, bs = direct_polish(n, best_layout, best_side, rng, deadline)
            if bs < best_side - 1e-12:
                res = certify_candidate(n, bl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
    except Exception:
        pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.28:
            rot = best_global_rotation(final, coarse=140, fine=48)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
                    best_result = res[2]
    except Exception:
        pass

    ok = False
    try:
        er = evaluate_layout(n, final.tolist())
        ok = bool(getattr(er, "valid", False))
    except Exception:
        ok = False
    if not ok:
        if best_result is not None and getattr(best_result, "valid", False):
            final = center_layout(np.asarray(best_layout, dtype=float))
        else:
            final = center_layout(grid_layout(n))

    write_output(key, final)


if __name__ == "__main__":
    main()
