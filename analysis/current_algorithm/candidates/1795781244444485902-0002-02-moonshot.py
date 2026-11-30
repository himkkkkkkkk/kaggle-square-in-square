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

TIME_LIMIT = 8.1
START_TIME = time.time()
SMALL_CACHE = {}
BEST_BY_M = {}
LOADED_INC = {}
EXTRA_BLOCKS_ARR = {}
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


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
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) == 0:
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


def best_global_rotation(layout, coarse=72, fine=18):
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
                options={"xatol": 1e-13, "maxiter": 42},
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


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=50000):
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


def pairs_for(layout, radius=OPT_RADIUS):
    m = len(layout)
    if m <= 110:
        return np.triu_indices(m, 1)
    return neighbor_pairs(layout, radius=radius, max_pairs=50000)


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
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=90000)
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
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 32, "maxcor": 20},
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


def direct_relax(layout, n, first, second, penalty=90.0, maxiter=110):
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
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10, "maxls": 36, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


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


def compose_corner(n, b, block_layout, corner=0, mirror_x=False, mirror_y=False):
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0:
        return None
    m = b * b + r
    blk = center_layout(np.asarray(block_layout, dtype=float)).copy()
    if b < 1 or b >= k or len(blk) != m or not np.all(np.isfinite(blk)):
        return None
    if mirror_x:
        blk[:, 0] *= -1.0
        blk[:, 2] *= -1.0
    if mirror_y:
        blk[:, 1] *= -1.0
        blk[:, 2] *= -1.0
    try:
        blk = best_global_rotation(wrap_angles(center_layout(blk)), coarse=32, fine=8)
    except Exception:
        blk = wrap_angles(center_layout(blk))
    minx, maxx, miny, maxy = bounds(blk)
    x0 = 0 if corner in (0, 2) else k - b
    y0 = 0 if corner in (0, 1) else k - b
    if x0 == 0:
        blk[:, 0] += b - maxx
    else:
        blk[:, 0] += (k - b) - minx
    if y0 == 0:
        blk[:, 1] += b - maxy
    else:
        blk[:, 1] += (k - b) - miny
    rest = []
    for row in range(k):
        for col in range(k):
            if x0 <= col < x0 + b and y0 <= row < y0 + b:
                continue
            rest.append([col + 0.5, row + 0.5, 0.0])
    if rest:
        arr = np.vstack([blk, np.asarray(rest, dtype=float)])
    else:
        arr = blk
    return wrap_angles(center_layout(arr))


def get_best_layout(m):
    if m <= 0:
        return np.zeros((0, 3), dtype=float)
    for pool in (BEST_BY_M, SMALL_CACHE, LOADED_INC, EXTRA_BLOCKS_ARR):
        if m in pool:
            try:
                arr = np.asarray(pool[m], dtype=float)
            except Exception:
                continue
            if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                return center_layout(wrap_angles(arr))
    return center_layout(grid_layout(m))


def remember(m, layout):
    arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr):
        return None
    s = layout_side(arr)
    old = BEST_BY_M.get(m)
    if old is None or s < layout_side(old) - 1e-12:
        BEST_BY_M[m] = arr
        SMALL_CACHE[m] = arr
        return s
    return None


def certify(n, layout):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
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
    if not er.valid:
        return None
    return arr, float(er.side_length), er


def target_local(m, start, target, rng, deadline, max_rounds=12, strong=False):
    if m <= 0:
        return np.zeros((0, 3), dtype=float), 0.0
    arr = center_layout(wrap_angles(np.asarray(start, dtype=float)))
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
        arr = grid_layout(m)
    if not is_overlap_free(arr):
        arr = grid_layout(m)
    best = center_layout(arr)
    best_side = layout_side(best)
    if m <= 1:
        return best, best_side
    f, s = pairs_for(best)
    rounds = 0
    fails = 0
    pbd_iters = 130 if m <= 160 else 85 if m <= 500 else 48
    dir_iters = 105 if m <= 160 else 72 if m <= 500 else 44
    while time.time() < deadline and time_left() > 0.24:
        rounds += 1
        rep = pbd_repair(best, target, m, f, s, rng, iters=pbd_iters)
        if rep is not None:
            cand = center_layout(rep[0])
            if is_overlap_free(cand):
                cs = layout_side(cand)
                if cs < best_side - 1e-13:
                    best, best_side = cand, cs
                    remember(m, best)
                    f, s = pairs_for(best)
                    fails = 0
                    if best_side <= target + 1e-8:
                        break
                    continue
        out, sout, ov = direct_relax(best, m, f, s, penalty=120.0 if strong else 95.0, maxiter=dir_iters)
        if ov <= 1e-8 and is_overlap_free(out):
            cs = layout_side(out)
            if cs < best_side - 1e-13:
                best, best_side = center_layout(out), cs
                remember(m, best)
                f, s = pairs_for(best)
                fails = 0
                if best_side <= target + 1e-8:
                    break
                continue
        if rounds <= max_rounds or strong:
            mode = rounds % 6
            if mode == 0:
                seed = perturb_layout(best, rng, 0.004 + 0.012 / math.sqrt(m), 0.035)
            elif mode == 1:
                seed = random_layout_target(m, max(target, 0.5), rng)
            elif mode == 2:
                seed = rotate_layout(best, float(rng.normal(0.0, 0.045)))
            elif mode == 3:
                seed = perturb_layout(best, rng, 0.018, 0.095, rotate_prob=0.10)
            elif mode == 4:
                seed = perturb_layout(best, rng, 0.006, 0.055, rotate_prob=0.04)
            else:
                seed = random_layout_target(m, max(target * 1.02, 0.5), rng)
            fs, ss = pairs_for(seed)
            rel, _ = relax_energy(seed, max(target, 0.25), m, fs, ss, maxiter=dir_iters)
            rep = pbd_repair(rel, target, m, fs, ss, rng, iters=pbd_iters)
            if rep is not None:
                cand = center_layout(rep[0])
                if is_overlap_free(cand):
                    cs = layout_side(cand)
                    if cs < best_side - 1e-13:
                        best, best_side = cand, cs
                        remember(m, best)
                        f, s = pairs_for(best)
                        fails = 0
                        if best_side <= target + 1e-8:
                            break
                        continue
            out2, s2, ov2 = direct_relax(seed, m, fs, ss, penalty=85.0, maxiter=max(36, dir_iters - 20))
            if ov2 <= 1e-8 and is_overlap_free(out2):
                cs = layout_side(out2)
                if cs < best_side - 1e-13:
                    best, best_side = center_layout(out2), cs
                    remember(m, best)
                    f, s = pairs_for(best)
                    fails = 0
                    if best_side <= target + 1e-8:
                        break
                    continue
        fails += 1
        if not strong and rounds >= max_rounds:
            break
        if strong and rounds >= max(2 * max_rounds, 22):
            break
        if fails > max(8, max_rounds * 2) and time_left() < 1.0:
            break
    return best, best_side


def solve_recursive(m, target, rng, deadline, depth=0, max_depth=3):
    if m <= 0:
        return np.zeros((0, 3), dtype=float), 0.0
    if time.time() >= deadline or time_left() < 0.22:
        b = get_best_layout(m)
        return b, layout_side(b)
    best = get_best_layout(m)
    best_side = layout_side(best)
    if best_side <= target + 1e-8 and is_overlap_free(best):
        return best, best_side

    local_dead = min(deadline, time.time() + max(0.10, (deadline - time.time()) * (0.56 if depth == 0 else 0.68)))
    cand, cs = target_local(m, best, target, rng, local_dead,
                            max_rounds=10 if depth == 0 else 7,
                            strong=(depth == 0))
    if cs < best_side - 1e-13:
        best, best_side = center_layout(cand), cs
        remember(m, best)
    if best_side <= target + 1e-8:
        return best, best_side
    if time.time() >= deadline - 0.04 or depth >= max_depth or time_left() < 0.28:
        return best, best_side

    k = math.isqrt(m)
    r = m - k * k
    if r <= 0 or k < 3:
        return best, best_side

    candidates = []
    used = set()
    for b in range(k - 1, max(1, k - 9), -1):
        sub_m = b * b + r
        if not (1 < sub_m < m) or sub_m in used:
            continue
        sub_target = target - (k - b)
        lb = math.sqrt(sub_m)
        if sub_target > lb * 0.999999:
            candidates.append((sub_target - lb, sub_target, b, sub_m))
            used.add(sub_m)
    for b in (2, 3, 4, 5, 6, 7, 8):
        if b >= k:
            continue
        sub_m = b * b + r
        if not (1 < sub_m < m) or sub_m in used:
            continue
        sub_target = target - (k - b)
        lb = math.sqrt(sub_m)
        if sub_target > lb * 0.999999:
            candidates.append((sub_target - lb, sub_target, b, sub_m))
            used.add(sub_m)
    candidates.sort(reverse=True)
    candidates = candidates[:8]

    for ci, (_, sub_target, b, sub_m) in enumerate(candidates):
        if time.time() >= deadline - 0.03 or time_left() < 0.26:
            break
        rem = max(0.0, deadline - time.time())
        sub_dead = min(deadline, time.time() + max(0.08, rem / max(1.0, (len(candidates) - ci + 1.0)) * 1.25))
        sub_layout, sub_side = solve_recursive(sub_m, sub_target, rng, sub_dead, depth + 1, max_depth)
        if sub_layout is None or len(sub_layout) != sub_m or not np.all(np.isfinite(sub_layout)):
            continue
        variants = [sub_layout]
        if sub_m <= 180 and time.time() < deadline - 0.08:
            try:
                rot = best_global_rotation(sub_layout, coarse=24, fine=6)
                if layout_side(rot) < layout_side(sub_layout) - 1e-12:
                    variants.append(rot)
            except Exception:
                pass
        for var in variants[:2]:
            for mx in (False, True):
                for my in (False, True):
                    for corner in (0, 1, 2, 3):
                        if time.time() >= deadline - 0.02:
                            break
                        cand = compose_corner(m, b, var, corner=corner, mirror_x=mx, mirror_y=my)
                        if cand is None or len(cand) != m or not np.all(np.isfinite(cand)):
                            continue
                        if not is_overlap_free(cand):
                            continue
                        cs = layout_side(cand)
                        if cs < best_side - 1e-13:
                            best, best_side = center_layout(cand), cs
                            remember(m, best)
                            if best_side <= target + 1e-8:
                                return best, best_side
                        if cs <= target * 1.08 and time.time() < deadline - 0.055:
                            f2, s2 = pairs_for(cand)
                            rep = pbd_repair(cand, target, m, f2, s2, rng, iters=80 if m <= 240 else 48)
                            if rep is not None and is_overlap_free(rep[0]):
                                c2 = center_layout(rep[0])
                                s3 = layout_side(c2)
                                if s3 < best_side - 1e-13:
                                    best, best_side = c2, s3
                                    remember(m, best)
                                    if best_side <= target + 1e-8:
                                        return best, best_side
                    if time.time() >= deadline - 0.02:
                        break
                if time.time() >= deadline - 0.02:
                    break
            if time.time() >= deadline - 0.02:
                break

    if time.time() < deadline - 0.05 and time_left() > 0.30:
        cand, cs = target_local(m, best, target, rng, deadline, max_rounds=8, strong=False)
        if cs < best_side - 1e-13:
            best, best_side = center_layout(cand), cs
            remember(m, best)
    return best, best_side


def final_polish(n, layout, side, rng, deadline):
    best = center_layout(np.asarray(layout, dtype=float))
    best_side = float(side)
    if n <= 1:
        return best, best_side
    f, s = pairs_for(best)
    delta = 0.0015
    fails = 0
    it = 0
    while time.time() < deadline and time_left() > 0.32 and it < 180:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False
        try:
            rep = pbd_repair(best, target, n, f, s, rng, iters=130 if n <= 220 else 72 if n <= 700 else 42)
            if rep is not None:
                cand = center_layout(rep[0])
                if is_overlap_free(cand):
                    cs = layout_side(cand)
                    if cs < best_side - 1e-13:
                        best, best_side = cand, cs
                        remember(n, best)
                        f, s = pairs_for(best)
                        improved = True
        except Exception:
            pass
        if not improved:
            try:
                out, sout, ov = direct_relax(best, n, f, s, penalty=125.0,
                                             maxiter=105 if n <= 220 else 62 if n <= 700 else 38)
                if ov <= 1e-8 and is_overlap_free(out):
                    cs = layout_side(out)
                    if cs < best_side - 1e-13:
                        best, best_side = center_layout(out), cs
                        remember(n, best)
                        f, s = pairs_for(best)
                        improved = True
            except Exception:
                pass
        if not improved and it <= 120:
            try:
                mode = it % 4
                if mode == 0:
                    seed = perturb_layout(best, rng, 0.004 + 0.012 / math.sqrt(n), 0.035)
                elif mode == 1:
                    seed = rotate_layout(best, float(rng.normal(0.0, 0.04)))
                elif mode == 2:
                    seed = perturb_layout(best, rng, 0.012, 0.075, rotate_prob=0.08)
                else:
                    seed = random_layout_target(n, max(target, 0.5), rng)
                fs, ss = pairs_for(seed)
                rel, _ = relax_energy(seed, max(target, 0.25), n, fs, ss, maxiter=95)
                rep = pbd_repair(rel, target, n, fs, ss, rng, iters=115 if n <= 220 else 64 if n <= 700 else 38)
                if rep is not None:
                    cand = center_layout(rep[0])
                    if is_overlap_free(cand):
                        cs = layout_side(cand)
                        if cs < best_side - 1e-13:
                            best, best_side = cand, cs
                            remember(n, best)
                            f, s = pairs_for(best)
                            improved = True
            except Exception:
                pass
        if improved:
            fails = 0
            delta = min(0.045, delta * 1.45)
        else:
            fails += 1
            delta *= 0.82
            if delta < 2e-6:
                delta = 0.0015
            if fails > 34:
                break
    return best, best_side


def main():
    global LOADED_INC, EXTRA_BLOCKS_ARR

    puzzles = json.loads((ROOT / "puzzles.json").read_text())
    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None
    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}

    LOADED_INC = {}
    for kk, val in cached.items():
        try:
            m = int(kk)
            arr = center_layout(wrap_angles(np.asarray(val, dtype=float)))
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
            LOADED_INC[m] = arr

    EXTRA_BLOCKS_ARR = {}
    if BLOCKS_FILE.exists():
        try:
            extra = json.loads(BLOCKS_FILE.read_text())
            if isinstance(extra, dict):
                for kk, val in extra.items():
                    try:
                        m = int(kk)
                        arr = center_layout(wrap_angles(np.asarray(val, dtype=float)))
                    except Exception:
                        continue
                    if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
                        EXTRA_BLOCKS_ARR[m] = arr
        except Exception:
            pass

    rng = np.random.default_rng()

    def write_output(key, layout):
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        merged = dict(cached)
        merged[key] = arr.tolist()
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
        out[key] = merged[key]
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if requested is None:
        out = {}
        for n in puzzles:
            key = str(n)
            layout = cached.get(key)
            ok = False
            if layout is not None:
                try:
                    er = evaluate_layout(int(n), layout)
                    ok = bool(er.valid)
                except Exception:
                    ok = False
            if not ok:
                layout = grid_layout(int(n)).tolist()
            out[key] = center_layout(np.asarray(layout, dtype=float)).tolist()
        merged = dict(cached)
        merged.update(out)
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

    base_layout = None
    base_side = float("inf")
    base_result = None
    layout = cached.get(key)
    if layout is not None:
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
            if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
                er = evaluate_layout(n, arr.tolist())
                if er.valid:
                    base_layout, base_side, base_result = arr, float(er.side_length), er
        except Exception:
            base_layout = None
    if base_layout is None:
        g = center_layout(grid_layout(n))
        try:
            er = evaluate_layout(n, g.tolist())
            if er.valid:
                base_layout, base_side, base_result = g, float(er.side_length), er
            else:
                base_layout, base_side = g, layout_side(g)
        except Exception:
            base_layout, base_side = g, layout_side(g)

    if n <= 1:
        write_output(key, base_layout if len(base_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify(n, g)
        if res is not None and res[1] <= base_side + 1e-9:
            write_output(key, res[0])
            return
        write_output(key, base_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.62
    best_layout = center_layout(np.asarray(base_layout, dtype=float))
    best_side = float(base_side)
    best_result = base_result
    remember(n, best_layout)

    try:
        if time_left() > 1.3:
            rot = best_global_rotation(best_layout, coarse=96, fine=28)
            if layout_side(rot) < best_side - 1e-12:
                res = certify(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
                    remember(n, best_layout)
    except Exception:
        pass

    lower = math.sqrt(max(1.0, n))
    phase1_end = min(deadline - 1.15, START_TIME + 5.95)
    fractions = [0.012, 0.030, 0.060, 0.105, 0.170, 0.255, 0.360, 0.490, 0.630, 0.770, 0.900]
    attempts = 0
    while attempts < 16 and time.time() < phase1_end and time_left() > 1.45:
        span = max(1e-9, best_side - lower)
        f = fractions[min(attempts, len(fractions) - 1)]
        target = best_side - span * f
        target = max(lower * 1.0002, target)
        target = min(target, best_side * 0.99985)
        attempts += 1
        rem = max(0.0, phase1_end - time.time())
        sub_dead = min(phase1_end, time.time() + max(0.30, min(1.35, rem * 0.34)))
        try:
            cand, cs = solve_recursive(n, target, rng, sub_dead, 0, max_depth=3)
        except Exception:
            cand, cs = best_layout, best_side
        if cand is not None and cs < best_side - 1e-12:
            res = certify(n, cand)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side, best_result = res
                remember(n, best_layout)
                if best_side <= lower * 1.002:
                    break

    polish_end = min(deadline, START_TIME + TIME_LIMIT - 0.55)
    if time_left() > 0.62:
        try:
            cand, cs = final_polish(n, best_layout, best_side, rng, polish_end)
            if cand is not None and cs < best_side - 1e-12:
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
                    remember(n, best_layout)
        except Exception:
            pass

    try:
        if time_left() > 0.38:
            rot = best_global_rotation(best_layout, coarse=128, fine=40)
            if layout_side(rot) < best_side - 1e-12:
                res = certify(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, best_result = res
                    remember(n, best_layout)
    except Exception:
        pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    res = certify(n, final)
    if res is not None and res[1] <= best_side + 1e-9:
        final = res[0]
    else:
        if base_result is not None and getattr(base_result, "valid", False):
            final = center_layout(np.asarray(base_layout, dtype=float))
        else:
            final = center_layout(grid_layout(n))
    write_output(key, final)


if __name__ == "__main__":
    main()
