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

BEST_BY_M = {}
LOADED_INC = {}
EXTRA_BLOCKS_ARR = {}

CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8
MACRO_M = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 16, 17, 20, 25)


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(arr):
    xy, th = arr[:, :2], arr[:, 2]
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
        c, s = math.cos(angle), math.sin(angle)
        x, y = arr[:, 0].copy(), arr[:, 1].copy()
        arr[:, 0] = c * x - s * y
        arr[:, 1] = s * x + c * y
        arr[:, 2] += angle
    return wrap_angles(center_layout(arr))


def rotated_side(arr, angle):
    c, s = math.cos(angle), math.sin(angle)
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
    empty = (np.array([], dtype=int), np.array([], dtype=int))
    if n <= 1:
        return empty
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(arr[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        return empty
    if pairs is None or len(pairs) == 0:
        return empty
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = arr[pairs[:, 0], :2] - arr[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1])


def pairs_for(layout, radius=OPT_RADIUS):
    m = len(layout)
    return np.triu_indices(m, 1) if m <= 110 else neighbor_pairs(layout, radius=radius, max_pairs=50000)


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
            arr[mask, 2] += rng.choice(
                [-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0],
                size=int(np.sum(mask)),
            )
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
    arr = np.vstack([blk, np.asarray(rest, dtype=float)]) if rest else blk
    return wrap_angles(center_layout(arr))


def get_best_layout(m):
    if m <= 0:
        return np.zeros((0, 3), dtype=float)
    for pool in (BEST_BY_M, LOADED_INC, EXTRA_BLOCKS_ARR):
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
    best_old = None
    for pool in (BEST_BY_M, LOADED_INC, EXTRA_BLOCKS_ARR):
        old = pool.get(m)
        if old is None:
            continue
        try:
            oa = np.asarray(old, dtype=float)
        except Exception:
            continue
        if oa.ndim != 2 or oa.shape[1] != 3 or len(oa) != m or not np.all(np.isfinite(oa)):
            continue
        os_side = layout_side(oa)
        if best_old is None or os_side < best_old:
            best_old = os_side
    if best_old is None or s < best_old - 1e-12:
        BEST_BY_M[m] = arr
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


def structured_seed(n, target, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if n == 1:
        return center_layout(np.array([[0.0, 0.0, 0.0]], dtype=float))

    kind = int(rng.integers(0, 6))
    rows = max(1, int(math.ceil(math.sqrt(n))))
    rows = min(rows, n)
    base = n // rows
    rem = n % rows
    counts = [base] * rows
    order = sorted(range(rows), key=lambda r: abs(r - (rows - 1) / 2.0))
    for r in order[:rem]:
        counts[r] += 1

    maxc = max(counts) if counts else 1
    sx = float(max(target, 0.1)) / max(1, maxc)
    sy = float(max(target, 0.1)) / max(1, rows)
    pts = []
    for r, c in enumerate(counts):
        y = -0.5 * target + (r + 0.5) * sy
        row_off = rng.normal(0.0, 0.012 * max(1.0, target) / max(1.0, rows))
        for j in range(c):
            x = (j - (c - 1) / 2.0) * sx + row_off
            x += rng.normal(0.0, 0.008 * max(1.0, target))
            yy = y + rng.normal(0.0, 0.008 * max(1.0, target))
            pts.append([x, yy, 0.0])
    arr = np.asarray(pts, dtype=float)
    if len(arr) != n:
        return center_layout(grid_layout(n))

    if kind == 0:
        th = np.zeros(n)
    elif kind == 1:
        th = np.where((np.arange(n) % 2) == 0, np.pi / 4.0, 0.0)
    elif kind == 2:
        th = rng.choice([0.0, 0.0, 0.0, np.pi / 4.0, -np.pi / 4.0], size=n)
        th += rng.normal(0.0, 0.025, n)
    elif kind == 3:
        r2 = arr[:, 0] ** 2 + arr[:, 1] ** 2
        med = float(np.median(r2)) if n else 1.0
        th = np.where(r2 < med * 0.72, np.pi / 4.0, 0.0)
    elif kind == 4:
        th = np.where((np.arange(n) % 3) == 0, np.pi / 4.0, 0.0)
    else:
        th = rng.normal(0.0, 0.12, n)

    arr[:, 2] = th
    if rng.random() < 0.35:
        aa = float(rng.normal(0.0, 0.045))
        c, s = math.cos(aa), math.sin(aa)
        x, y = arr[:, 0].copy(), arr[:, 1].copy()
        arr[:, 0] = c * x - s * y
        arr[:, 1] = s * x + c * y
        arr[:, 2] += aa
    return wrap_angles(center_layout(arr))


def _seed_block(m, rng):
    if m <= 0:
        return np.zeros((0, 3), dtype=float)
    blk = get_best_layout(m)
    if len(blk) != m or not np.all(np.isfinite(blk)):
        blk = grid_layout(m)
    return center_layout(wrap_angles(np.asarray(blk, dtype=float)))


def near_square_seed(n, target, rng):
    if n <= 1:
        return center_layout(grid_layout(n))
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or r > 12 or k <= 0:
        return None
    c0 = -0.5 * k + 0.5
    coords = c0 + np.arange(k, dtype=float)
    X, Y = np.meshgrid(coords, coords)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(k * k, dtype=float)])

    sx = -1.0 if rng.random() < 0.5 else 1.0
    sy = -1.0 if rng.random() < 0.5 else 1.0
    corner_x = sx * (0.5 * k - 0.5)
    corner_y = sy * (0.5 * k - 0.5)
    cols = max(1, int(math.ceil(math.sqrt(r))))
    extra = np.zeros((r, 3), dtype=float)
    for j in range(r):
        rr = j // cols
        cc = j % cols
        extra[j, 0] = corner_x + sx * (0.55 + 0.62 * cc) + rng.normal(0.0, 0.045)
        extra[j, 1] = corner_y + sy * (0.55 + 0.62 * rr) + rng.normal(0.0, 0.045)
        extra[j, 2] = 0.0

    arr = np.vstack([pts, extra])
    cx = corner_x + sx * 0.5
    cy = corner_y + sy * 0.5
    d2 = (arr[:, 0] - cx) ** 2 + (arr[:, 1] - cy) ** 2
    cnt = max(2, min(n, r + 5))
    idx = np.argsort(d2)[:cnt]
    choices = np.array([0.0, 0.0, np.pi / 4.0, -np.pi / 4.0, np.pi / 2.0, -np.pi / 2.0])
    arr[idx, 2] = rng.choice(choices, size=len(idx))
    arr[idx, 2] += rng.normal(0.0, 0.055, len(idx))
    arr[:, :2] += rng.normal(0.0, 0.012, (n, 2))
    return wrap_angles(center_layout(arr))


def macro_grid_seed(n, target, rng):
    if n <= 2:
        return structured_seed(n, target, rng)

    choices = [m for m in MACRO_M if 1 <= m < n]
    m = int(choices[int(rng.integers(len(choices)))]) if choices else max(1, n // 3)
    if n > 28 and rng.random() < 0.26:
        lo = max(1, n // 8)
        hi = max(2, n // 2)
        if hi > lo:
            m = int(rng.integers(lo, hi + 1))
    m = max(1, min(m, n - 1))
    blk0 = _seed_block(m, rng)
    if len(blk0) != m:
        return structured_seed(n, target, rng)

    place = int(rng.integers(0, 5))
    need = n - m
    if need <= 0:
        return blk0

    L = max(float(target), math.sqrt(max(1.0, n)) * 1.02, layout_side(blk0) + 0.80)

    for _ in range(6):
        blk = blk0.copy()
        minx, maxx, miny, maxy = bounds(blk)
        if place == 1:
            shift_x, shift_y = -L / 2.0 - minx, -L / 2.0 - miny
        elif place == 2:
            shift_x, shift_y = L / 2.0 - maxx, -L / 2.0 - miny
        elif place == 3:
            shift_x, shift_y = -L / 2.0 - minx, L / 2.0 - maxy
        elif place == 4:
            shift_x, shift_y = L / 2.0 - maxx, L / 2.0 - maxy
        else:
            shift_x, shift_y = -0.5 * (minx + maxx), -0.5 * (miny + maxy)
        blk[:, 0] += shift_x
        blk[:, 1] += shift_y

        bminx, bmaxx, bminy, bmaxy = bounds(blk)
        offx = float(rng.uniform(-0.35, 0.35))
        offy = float(rng.uniform(-0.35, 0.35))
        xs = np.arange(-L / 2.0 + 0.5 + offx, L / 2.0 - 0.5 + 1e-9, 1.0)
        ys = np.arange(-L / 2.0 + 0.5 + offy, L / 2.0 - 0.5 + 1e-9, 1.0)
        avail = []
        for yy in ys:
            for xx in xs:
                if (bminx - 0.5 <= xx <= bmaxx + 0.5 and
                        bminy - 0.5 <= yy <= bmaxy + 0.5):
                    continue
                avail.append((float(xx), float(yy)))

        if len(avail) >= need:
            bcx = 0.5 * (bminx + bmaxx)
            bcy = 0.5 * (bminy + bmaxy)
            d = [((x - bcx) ** 2 + (y - bcy) ** 2, i) for i, (x, y) in enumerate(avail)]
            d.sort()
            take = [avail[i] for _, i in d[:need]]
            fill = np.asarray([[x, y, 0.0] for x, y in take], dtype=float)
            return wrap_angles(center_layout(np.vstack([blk, fill])))

        place = (place + 1) % 5
        L *= 1.075

    return structured_seed(n, target, rng)


def repack_seed(best, rng):
    arr = center_layout(np.asarray(best, dtype=float)).copy()
    n = len(arr)
    if n <= 4:
        return perturb_layout(arr, rng, 0.012, 0.06, rotate_prob=0.05)

    sx = -1.0 if rng.random() < 0.5 else 1.0
    sy = -1.0 if rng.random() < 0.5 else 1.0
    score = sx * arr[:, 0] + sy * arr[:, 1]
    frac = 0.05 + 0.30 * float(rng.random())
    kr = max(1, min(n - 1, int(round(n * frac))))
    idx = np.argsort(score)[-kr:]
    old = arr[idx].copy()
    keep = np.delete(arr, idx, axis=0)

    rb = bounds(old)
    w = max(1.0, rb[1] - rb[0] + 0.6)
    h = max(1.0, rb[3] - rb[2] + 0.6)
    cx = 0.5 * (rb[0] + rb[1])
    cy = 0.5 * (rb[2] + rb[3])

    new = np.zeros((kr, 3), dtype=float)
    new[:, 0] = rng.uniform(cx - 0.65 * w, cx + 0.65 * w, kr)
    new[:, 1] = rng.uniform(cy - 0.65 * h, cy + 0.65 * h, kr)
    if rng.random() < 0.55:
        new[:, 2] = rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0], size=kr)
        new[:, 2] += rng.normal(0.0, 0.06, kr)
    else:
        new[:, 2] = old[:, 2] + rng.normal(0.0, 0.18, kr)
    return wrap_angles(center_layout(np.vstack([keep, new])))


def quick_improve_layout(m, layout, rng, deadline, rounds=5, maxiter=80):
    if m <= 0:
        return np.zeros((0, 3), dtype=float), 0.0
    if m == 1:
        return center_layout(np.array([[0.0, 0.0, 0.0]], dtype=float)), 1.0

    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = None
    if arr is None or arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
        arr = get_best_layout(m)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
        arr = grid_layout(m)
    if not is_overlap_free(arr):
        arr = get_best_layout(m)
    if not is_overlap_free(arr):
        arr = grid_layout(m)

    best = center_layout(wrap_angles(arr))
    best_side = layout_side(best)
    remember(m, best)

    lower = math.sqrt(m)
    for _ in range(max(1, int(rounds))):
        if time.time() >= deadline or time_left() < 0.38:
            break
        shrink = 10.0 ** float(rng.uniform(-3.3, -1.15))
        target = max(lower * 1.0002, best_side * (1.0 - shrink))
        mode = float(rng.random())
        if mode < 0.40:
            scale = max(0.30, target / max(1.0, math.sqrt(m)))
            seed = perturb_layout(
                best, rng,
                0.0015 + 0.026 * float(rng.random()) * scale,
                0.018 + 0.095 * float(rng.random()),
                rotate_prob=(0.06 if rng.random() < 0.30 else 0.0),
            )
        elif mode < 0.70:
            seed = structured_seed(m, target * 1.005, rng)
        elif mode < 0.88 and m > 3:
            seed = macro_grid_seed(m, target * 1.005, rng)
        else:
            seed = random_layout_target(m, target * 1.010, rng)

        if seed is None or len(seed) != m or not np.all(np.isfinite(seed)):
            continue
        fs, ss = pairs_for(seed)
        rel, _ = relax_energy(seed, target, m, fs, ss, maxiter=max(28, int(maxiter * 0.80)))

        cands = []
        try:
            out, sout, ov = direct_relax(rel, m, fs, ss, penalty=125.0, maxiter=maxiter)
            if ov <= 1e-8:
                cands.append(out)
        except Exception:
            pass
        try:
            rep = pbd_repair(rel, target, m, fs, ss, rng, iters=max(35, int(maxiter)))
            if rep is not None:
                cands.append(rep[0])
        except Exception:
            pass

        for cand in cands:
            if cand is None:
                continue
            try:
                arr2 = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
            except Exception:
                continue
            if arr2.ndim != 2 or arr2.shape[1] != 3 or len(arr2) != m or not np.all(np.isfinite(arr2)):
                continue
            if not is_overlap_free(arr2):
                continue
            cs = layout_side(arr2)
            if cs < best_side - 1e-12:
                best, best_side = arr2, cs
                remember(m, best)

    if time.time() < deadline and time_left() > 0.36:
        try:
            rot = best_global_rotation(best, coarse=32, fine=8)
            if is_overlap_free(rot):
                rs = layout_side(rot)
                if rs < best_side - 1e-12:
                    best, best_side = center_layout(rot), rs
                    remember(m, best)
        except Exception:
            pass
    return best, best_side


def polish_seed_quick(n, seed, rng, deadline, rounds=2, maxiter=70):
    if n <= 1:
        arr = center_layout(np.asarray(seed, dtype=float))
        return arr, layout_side(arr)
    arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    best = arr
    best_side = layout_side(best)
    for rd in range(max(1, int(rounds))):
        if time.time() >= deadline or time_left() < 0.45:
            break
        f, s = pairs_for(best)
        improved = False
        for shrink in (0.006, 0.018, 0.045):
            if time.time() >= deadline or time_left() < 0.45:
                break
            target = max(math.sqrt(max(1, n)) * 1.00002, best_side * (1.0 - shrink))
            if target >= best_side - 1e-12:
                continue
            try:
                iters = max(55, int(maxiter * (1.4 - 0.3 * rd))) if shrink < 0.02 else max(70, maxiter)
                rep = pbd_repair(best, target, n, f, s, rng, iters=iters)
            except Exception:
                rep = None
            if rep is not None:
                cand = center_layout(rep[0])
                if is_overlap_free(cand):
                    cs = layout_side(cand)
                    if cs < best_side - 1e-13:
                        best, best_side = cand, cs
                        remember(n, best)
                        f, s = pairs_for(best)
                        improved = True
                        break
        if not improved and time.time() < deadline:
            try:
                out, sout, ov = direct_relax(best, n, f, s, penalty=145.0, maxiter=maxiter)
                if ov <= 1e-8 and out is not None and is_overlap_free(out):
                    cs = layout_side(out)
                    if cs < best_side - 1e-13:
                        best, best_side = center_layout(out), cs
                        remember(n, best)
                        f, s = pairs_for(best)
                        improved = True
            except Exception:
                pass
        if not improved and time.time() < deadline:
            try:
                pos = 0.002 + 0.020 * float(rng.random())
                ang = 0.03 + 0.16 * float(rng.random())
                seed2 = perturb_layout(best, rng, pos, ang, rotate_prob=(0.10 if rng.random() < 0.5 else 0.0))
                f2, s2 = pairs_for(seed2)
                target2 = max(math.sqrt(max(1, n)) * 1.00002,
                              best_side * (1.0 - float(rng.uniform(0.008, 0.060))))
                rep2 = pbd_repair(seed2, target2, n, f2, s2, rng, iters=max(80, maxiter))
                if rep2 is not None:
                    cand = center_layout(rep2[0])
                    if is_overlap_free(cand):
                        cs = layout_side(cand)
                        if cs < best_side - 1e-13:
                            best, best_side = cand, cs
                            remember(n, best)
            except Exception:
                pass
    return best, best_side


def chain_build(n, r, rng, deadline, max_steps=18):
    k_t = math.isqrt(n)
    if r <= 0 or r > 8 or k_t < 2:
        return None
    k_start = max(1, k_t - max_steps + 1)
    m0 = k_start * k_start + r
    best = get_best_layout(m0)
    if len(best) != m0 or not np.all(np.isfinite(best)):
        best = grid_layout(m0)
    best = center_layout(wrap_angles(np.asarray(best, dtype=float)))
    best_side = layout_side(best)
    if time_left() > 0.55 and time.time() < deadline:
        pol = polish_seed_quick(m0, best, rng, min(deadline, time.time() + 0.20), rounds=1, maxiter=52)
        if pol is not None and pol[1] < best_side - 1e-12:
            best, best_side = pol[0], pol[1]
            remember(m0, best)

    for k in range(k_start + 1, k_t + 1):
        if time.time() >= deadline or time_left() < 0.46:
            break
        m = k * k + r
        if m > n:
            break
        existing = get_best_layout(m)
        if len(existing) != m or not np.all(np.isfinite(existing)):
            existing = grid_layout(m)
        existing = center_layout(wrap_angles(np.asarray(existing, dtype=float)))
        best_m = existing
        best_m_side = layout_side(best_m)

        comp_best = None
        comp_side = float("inf")
        for corner in range(4):
            if time.time() >= deadline or time_left() < 0.44:
                break
            cand = compose_corner(m, k - 1, best, corner=corner, mirror_x=False, mirror_y=False)
            if cand is None or len(cand) != m or not np.all(np.isfinite(cand)):
                continue
            if not is_overlap_free(cand):
                continue
            cs = layout_side(cand)
            if cs < comp_side - 1e-12:
                comp_best, comp_side = cand, cs

        if comp_best is not None:
            if time.time() < deadline and time_left() > 0.52:
                pol = polish_seed_quick(
                    m, comp_best, rng,
                    min(deadline, time.time() + 0.18),
                    rounds=2, maxiter=(58 if m <= 260 else 44),
                )
                if pol is not None:
                    pcand, pside = pol
                    if pside < comp_side - 1e-12 and is_overlap_free(pcand):
                        comp_best, comp_side = pcand, pside
            if comp_side < best_m_side - 1e-12:
                best_m, best_m_side = comp_best, comp_side

        if best_m is not None:
            remember(m, best_m)
        best, best_side = best_m, best_m_side

    if k_t == math.isqrt(n) and len(best) == n:
        cur = get_best_layout(n)
        if layout_side(best) < layout_side(cur) - 1e-12:
            return center_layout(best), layout_side(best)
    return None


def tower_search(n, current_layout, current_side, rng, deadline, depth=0):
    try:
        best = center_layout(wrap_angles(np.asarray(current_layout, dtype=float)))
        best_side = float(current_side)
    except Exception:
        best = get_best_layout(n)
        best_side = layout_side(best)
    if best.ndim != 2 or best.shape[1] != 3 or len(best) != n or not np.all(np.isfinite(best)):
        best = get_best_layout(n)
        best_side = layout_side(best)
    if not is_overlap_free(best):
        best = get_best_layout(n)
        best_side = layout_side(best)
    remember(n, best)

    k = math.isqrt(n)
    r = n - k * k
    if k <= 1 or r <= 0:
        return best, best_side

    candidates = []
    for a in range(1, k):
        m = a * a + r
        if m <= 0 or m >= n:
            continue
        sub = get_best_layout(m)
        if sub.ndim != 2 or sub.shape[1] != 3 or len(sub) != m or not np.all(np.isfinite(sub)):
            continue
        if not is_overlap_free(sub):
            continue
        s = layout_side(sub)
        if not np.isfinite(s) or s <= 0.0:
            continue
        candidates.append([s - a, a, m, sub, s])

    if not candidates:
        return best, best_side
    candidates.sort(key=lambda z: z[0])

    refine_count = 3 if depth == 0 else 2
    if depth >= 2:
        refine_count = 0
    for idx in range(min(len(candidates), refine_count + 1)):
        if time.time() >= deadline - 0.08 or time_left() < 0.62:
            break
        item = candidates[idx]
        a, m, sub, s = item[1], item[2], item[3], item[4]
        remain = max(0.0, deadline - time.time())
        if remain <= 0.12:
            break
        slice_end = min(deadline - 0.04, time.time() + max(0.12, min(0.72, remain * 0.40)))
        sub2, s2 = sub, s

        if depth < 2 and m <= max(70, min(560, n // 2 + 24)) and time_left() > 0.75:
            try:
                c2, cs2 = tower_search(m, sub2, s2, rng, slice_end, depth + 1)
                if c2 is not None and len(c2) == m and cs2 < s2 - 1e-12 and is_overlap_free(c2):
                    sub2, s2 = center_layout(wrap_angles(c2)), float(cs2)
            except Exception:
                pass

        if time.time() < slice_end - 0.03 and time_left() > 0.56:
            try:
                c3, cs3 = quick_improve_layout(
                    m, sub2, rng, slice_end,
                    rounds=(5 if depth == 0 else 3),
                    maxiter=(78 if m <= 260 else 58),
                )
                if c3 is not None and len(c3) == m and cs3 < s2 - 1e-12 and is_overlap_free(c3):
                    sub2, s2 = center_layout(wrap_angles(c3)), float(cs3)
            except Exception:
                pass

        if s2 < s - 1e-12:
            item[0] = s2 - a
            item[3] = sub2
            item[4] = s2
            remember(m, sub2)

    candidates.sort(key=lambda z: z[0])

    max_try = 5 if depth == 0 else 3
    for idx, item in enumerate(candidates):
        if time.time() >= deadline - 0.06 or time_left() < 0.40:
            break
        if idx >= max_try and idx >= 3:
            break
        a, m, sub, s = item[1], item[2], item[3], item[4]
        pred = k + (s - a)
        if pred >= best_side - 1e-10 and idx >= 1:
            continue

        corners = (0, 1, 2, 3) if pred < best_side - 1e-9 else (0,)
        mirrors = [(False, False)]
        if time_left() > 0.82:
            mirrors = [(False, False), (True, False), (False, True), (True, True)]

        for corner in corners:
            if time.time() >= deadline - 0.05 or time_left() < 0.42:
                break
            for mx, my in mirrors:
                if time.time() >= deadline - 0.05 or time_left() < 0.42:
                    break
                cand = compose_corner(n, a, sub, corner=corner, mirror_x=mx, mirror_y=my)
                if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
                    continue
                if not is_overlap_free(cand):
                    continue
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best, best_side = res[0], res[1]
                    remember(n, best)

    if r <= 16 or (depth > 0 and r <= max(4, k)):
        for item in candidates[:3]:
            if time.time() >= deadline - 0.06 or time_left() < 0.46:
                break
            a, m, sub, s = item[1], item[2], item[3], item[4]
            if math.isqrt(m) != a:
                continue
            layout = center_layout(wrap_angles(np.asarray(sub, dtype=float).copy()))
            ok = True
            for i in range(a + 1, k + 1):
                if time.time() >= deadline - 0.04 or time_left() < 0.44:
                    ok = False
                    break
                N = i * i + r
                if math.isqrt(N) != i:
                    ok = False
                    break
                cand = compose_corner(N, i - 1, layout, corner=0)
                if cand is None or len(cand) != N or not np.all(np.isfinite(cand)):
                    ok = False
                    break
                if not is_overlap_free(cand):
                    ok = False
                    break
                cached = get_best_layout(N)
                if (cached.ndim == 2 and len(cached) == N and is_overlap_free(cached)
                        and layout_side(cached) < layout_side(cand) - 1e-12):
                    cand = center_layout(cached)
                layout = center_layout(cand)

            if ok and len(layout) == n:
                if not is_overlap_free(layout):
                    continue
                res = certify(n, layout)
                if res is not None and res[1] < best_side - 1e-12:
                    best, best_side = res[0], res[1]
                    remember(n, best)

    return best, best_side


def try_corner_compositions(n, best, best_side, rng, deadline):
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 2:
        return best, best_side
    if time.time() >= deadline or time_left() < 0.50:
        return best, best_side

    best = center_layout(np.asarray(best, dtype=float))
    best_side = float(best_side)

    bs = set()
    for b in range(max(2, k - 8), k):
        bs.add(b)
    for b in range(2, min(11, k)):
        bs.add(b)

    for b in sorted(bs, reverse=True):
        if time.time() >= deadline or time_left() < 0.45:
            break
        sub_m = b * b + r
        if not (1 < sub_m < n):
            continue
        sub = get_best_layout(sub_m)
        if len(sub) != sub_m or not np.all(np.isfinite(sub)):
            continue

        if sub_m <= 90 and time_left() > 1.25:
            lb = math.sqrt(sub_m)
            if layout_side(sub) > lb * 1.075:
                sub_dead = min(deadline, time.time() + 0.24)
                for _ in range(2):
                    if time.time() >= sub_dead or time_left() < 0.75:
                        break
                    seed = structured_seed(sub_m, max(layout_side(sub), lb), rng)
                    f, s = pairs_for(seed)
                    out, sout, ov = direct_relax(seed, sub_m, f, s, penalty=125.0, maxiter=60)
                    if ov <= 1e-8 and is_overlap_free(out) and layout_side(out) < layout_side(sub) - 1e-10:
                        sub = center_layout(out)

        variants = [sub]
        if sub_m <= 180 and time_left() > 1.0:
            try:
                rot = best_global_rotation(sub, coarse=24, fine=6)
                if layout_side(rot) < layout_side(sub) - 1e-12:
                    variants.append(rot)
            except Exception:
                pass

        for var in variants:
            for mx in (False, True):
                for my in (False, True):
                    for corner in (0, 1, 2, 3):
                        if time.time() >= deadline or time_left() < 0.45:
                            break
                        cand = compose_corner(n, b, var, corner=corner, mirror_x=mx, mirror_y=my)
                        if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
                            continue
                        if not is_overlap_free(cand):
                            continue
                        cs = layout_side(cand)
                        if cs < best_side - 1e-12:
                            res = certify(n, cand)
                            if res is not None and res[1] < best_side - 1e-12:
                                best, best_side = res[0], res[1]
                                remember(n, best)
                    if time.time() >= deadline or time_left() < 0.45:
                        break
                if time.time() >= deadline or time_left() < 0.45:
                    break
            if time.time() >= deadline or time_left() < 0.45:
                break
    return best, best_side


def global_basin_search(n, best_layout, best_side, rng, deadline):
    lower = math.sqrt(max(1.0, n))
    best = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    best_side = float(best_side)
    if len(best) != n or not np.all(np.isfinite(best)):
        best = center_layout(grid_layout(n))
        best_side = layout_side(best)

    pool = [best.copy()]
    fails = 0
    if n <= 180:
        miter, piter = 95, 125
    elif n <= 600:
        miter, piter = 62, 78
    else:
        miter, piter = 38, 46

    while time.time() < deadline and time_left() > 0.42:
        rem = max(0.0, deadline - time.time())

        if rng.random() < 0.28:
            gap_now = max(0.0005, best_side / lower - 1.0)
            extra = min(0.085, gap_now + 0.035)
            target = lower * (1.0 + float(rng.uniform(0.0005, max(0.0006, extra))))
        else:
            shrink = 10.0 ** float(rng.uniform(-4.0, -1.25))
            target = best_side * (1.0 - shrink)
        target = max(lower * 1.00001, min(target, best_side * 0.99985))

        mode = float(rng.random())
        near_seed = None
        kk = math.isqrt(n)
        rr = n - kk * kk
        if 0 < rr <= 8 and n <= 520 and rng.random() < 0.24:
            near_seed = near_square_seed(n, max(target, math.sqrt(n)) * 1.003, rng)

        if near_seed is not None:
            seed = near_seed
        elif pool and mode < 0.33:
            src = pool[int(rng.integers(len(pool)))]
            scale = max(0.35, target / max(1.0, math.sqrt(n)))
            seed = perturb_layout(
                src, rng,
                0.002 + 0.028 * float(rng.random()) * scale,
                0.020 + 0.110 * float(rng.random()),
                rotate_prob=(0.075 if rng.random() < 0.35 else 0.0),
            )
        elif mode < 0.63:
            seed = macro_grid_seed(n, target * 1.005, rng)
        elif mode < 0.82:
            seed = structured_seed(n, target * 1.010, rng)
        else:
            seed = repack_seed(best, rng)

        if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
            continue

        f, s = pairs_for(seed)
        rel, _ = relax_energy(seed, target, n, f, s, maxiter=miter)

        cand_list = []
        try:
            rep = pbd_repair(rel, target, n, f, s, rng, iters=piter)
            if rep is not None:
                cand_list.append(rep[0])
        except Exception:
            pass

        try:
            pen = 125.0 if rng.random() < 0.55 else 160.0
            out, sout, ov = direct_relax(rel, n, f, s, penalty=pen, maxiter=miter)
            if ov <= 1e-8 and out is not None:
                cand_list.append(out)
            if out is not None and n <= 700 and time.time() < deadline:
                f2, s2 = pairs_for(out)
                rep2 = pbd_repair(out, target, n, f2, s2, rng, iters=max(28, piter - 24))
                if rep2 is not None:
                    cand_list.append(rep2[0])
        except Exception:
            pass

        improved_this = False
        for cand in cand_list:
            if cand is None:
                continue
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
            if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
                continue
            if not is_overlap_free(arr):
                continue
            cs = layout_side(arr)

            if cs < best_side - 1e-12:
                res = certify(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best, best_side = res[0], res[1]
                    remember(n, best)
                    pool.append(best.copy())
                    improved_this = True

            if cs < best_side * 1.10:
                pool.append(center_layout(arr))

        if len(pool) > 12:
            pool.sort(key=lambda a: layout_side(a))
            pool = pool[:12]

        if improved_this:
            fails = 0
            if n <= 380 and time.time() < deadline - 0.04:
                try:
                    rot = best_global_rotation(best, coarse=44, fine=11)
                    if layout_side(rot) < best_side - 1e-12:
                        res = certify(n, rot)
                        if res is not None and res[1] < best_side - 1e-12:
                            best, best_side = res[0], res[1]
                            remember(n, best)
                            pool.append(best.copy())
                except Exception:
                    pass
        else:
            fails += 1

        if fails > 75 and rem < 0.55:
            break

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
    while time.time() < deadline and time_left() > 0.32 and it < 220:
        it += 1
        target = best_side * (1.0 - delta)
        aggressive = (it % 9 == 4) or (fails >= 7)
        if aggressive and time.time() < deadline - 0.02:
            try:
                trial = best_side * (1.0 - float(rng.uniform(0.008, 0.085)))
                lower = math.sqrt(max(1.0, n)) * 1.00001
                if trial > lower:
                    target = max(lower, trial)
            except Exception:
                pass
        if target <= 1e-9:
            break
        improved = False

        try:
            rep = pbd_repair(best, target, n, f, s, rng,
                             iters=125 if n <= 220 else 72 if n <= 700 else 42)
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
                                             maxiter=100 if n <= 220 else 60 if n <= 700 else 36)
                if ov <= 1e-8 and is_overlap_free(out):
                    cs = layout_side(out)
                    if cs < best_side - 1e-13:
                        best, best_side = center_layout(out), cs
                        remember(n, best)
                        f, s = pairs_for(best)
                        improved = True
            except Exception:
                pass

        if not improved and it <= 180:
            try:
                mode = it % 5
                kk = math.isqrt(n)
                rr = n - kk * kk
                seed = None
                if 0 < rr <= 8 and rng.random() < 0.32:
                    seed = near_square_seed(n, max(target, math.sqrt(n)) * 1.005, rng)
                if seed is None:
                    if mode == 0:
                        seed = perturb_layout(best, rng, 0.004 + 0.012 / math.sqrt(n), 0.035)
                    elif mode == 1:
                        seed = rotate_layout(best, float(rng.normal(0.0, 0.04)))
                    elif mode == 2:
                        seed = perturb_layout(best, rng, 0.012, 0.075, rotate_prob=0.08)
                    elif mode == 3:
                        seed = macro_grid_seed(n, max(target, 0.5), rng)
                    else:
                        seed = random_layout_target(n, max(target, 0.5), rng)

                fs, ss = pairs_for(seed)
                rel, _ = relax_energy(seed, max(target, 0.25), n, fs, ss, maxiter=95)
                rep = pbd_repair(rel, target, n, fs, ss, rng,
                                 iters=112 if n <= 220 else 62 if n <= 700 else 38)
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
            if fails > 38:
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
            public = set()
            for val in puzzles:
                try:
                    public.add(int(val))
                except Exception:
                    pass
        except Exception:
            public = set()

        for mm, marr in list(BEST_BY_M.items()):
            kk = str(mm)
            if kk == key:
                continue
            if public and mm not in public and kk not in merged:
                continue
            try:
                a2 = center_layout(wrap_angles(np.asarray(marr, dtype=float)))
            except Exception:
                continue
            if a2.ndim != 2 or a2.shape[1] != 3 or len(a2) != mm or not np.all(np.isfinite(a2)):
                continue
            if not is_overlap_free(a2):
                continue
            s2 = layout_side(a2)
            old = merged.get(kk)
            keep_old = False
            if old is not None:
                try:
                    oa = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                    if oa.ndim == 2 and oa.shape[1] == 3 and len(oa) == mm and np.all(np.isfinite(oa)):
                        if layout_side(oa) <= s2 + 1e-12:
                            keep_old = True
                except Exception:
                    pass
            if not keep_old:
                merged[kk] = a2.tolist()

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
                    ok = bool(evaluate_layout(int(n), layout).valid)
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

    deadline = START_TIME + TIME_LIMIT - 0.55
    best_layout = center_layout(np.asarray(base_layout, dtype=float))
    best_side = float(base_side)
    remember(n, best_layout)

    try:
        if time_left() > 1.20:
            rot = best_global_rotation(best_layout, coarse=96, fine=28)
            if layout_side(rot) < best_side - 1e-12:
                res = certify(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    remember(n, best_layout)
    except Exception:
        pass

    r_small = n - root * root
    if r_small and r_small <= 6 and n <= 360 and time_left() > 1.10:
        try:
            cand, cs = chain_build(
                n, r_small, rng,
                min(deadline, START_TIME + 1.90),
                max_steps=18,
            )
            if cand is not None and cs < best_side - 1e-12:
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    remember(n, best_layout)
        except Exception:
            pass

    tower_deadline = min(deadline, START_TIME + 3.05)
    if time_left() > 1.00:
        try:
            cand, cs = tower_search(n, best_layout, best_side, rng, tower_deadline, depth=0)
            if cand is not None and cs < best_side - 1e-12:
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    remember(n, best_layout)
        except Exception:
            pass

    corner_deadline = min(deadline, START_TIME + 3.70)
    if time_left() > 0.85:
        try:
            cand, cs = try_corner_compositions(n, best_layout, best_side, rng, corner_deadline)
            if cand is not None and cs < best_side - 1e-12:
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    remember(n, best_layout)
        except Exception:
            pass

    basin_deadline = min(deadline - 0.30, START_TIME + 6.80)
    if time_left() > 0.90:
        try:
            cand, cs = global_basin_search(n, best_layout, best_side, rng, basin_deadline)
            if cand is not None and cs < best_side - 1e-12:
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    remember(n, best_layout)
        except Exception:
            pass

    polish_end = min(deadline, START_TIME + TIME_LIMIT - 0.52)
    if time_left() > 0.58:
        try:
            cand, cs = final_polish(n, best_layout, best_side, rng, polish_end)
            if cand is not None and cs < best_side - 1e-12:
                res = certify(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    remember(n, best_layout)
        except Exception:
            pass

    try:
        if time_left() > 0.34:
            rot = best_global_rotation(best_layout, coarse=128, fine=40)
            if layout_side(rot) < best_side - 1e-12:
                res = certify(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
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
            res = certify(n, final)
            if res is not None:
                final = res[0]

    if base_result is not None and getattr(base_result, "valid", False):
        if layout_side(final) > base_side + 1e-9:
            final = center_layout(np.asarray(base_layout, dtype=float))

    write_output(key, final)


if __name__ == "__main__":
    main()
