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

TIME_LIMIT = 7.55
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


def compose_corner_raw(n, b, block_layout, corner=0, mirror_x=False, mirror_y=False):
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
    old = BEST_BY_M.get(m)
    if old is None or s < layout_side(old) - 1e-12:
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


def _core_candidates(n, rng=None):
    k = math.isqrt(max(1, int(n)))
    raw = [k * k, int(n) - 1, int(n) - 2, int(n) - 3]
    out, seen = [], set()
    for m in raw:
        if 1 <= m < n and m not in seen:
            seen.add(m)
            out.append(int(m))
    return out


def _square_half(theta):
    return 0.5 * (abs(math.cos(theta)) + abs(math.sin(theta)))


def _insert_one(arr, rng):
    n = len(arr)
    if n == 0:
        return np.array([[0.0, 0.0, 0.0]], dtype=float)
    minx, maxx, miny, maxy = bounds(arr)
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    cands = []

    for _ in range(6):
        i = int(rng.integers(n))
        th = float(arr[i, 2])
        c, s = math.cos(th), math.sin(th)
        dirs = ((c, s), (-c, -s), (-s, c), (s, -c))
        dx, dy = dirs[int(rng.integers(4))]
        base_th = th + float(rng.choice([0.0, 0.5 * math.pi, math.pi / 4.0, -math.pi / 4.0]))
        cands.append((arr[i, 0] + 1.02 * dx,
                      arr[i, 1] + 1.02 * dy,
                      base_th + float(rng.normal(0.0, 0.04))))

    for _ in range(6):
        side = int(rng.integers(4))
        th = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
        h = _square_half(th)
        if side == 0:
            x = float(rng.uniform(minx, maxx))
            y = miny - h - 1.0
        elif side == 1:
            x = float(rng.uniform(minx, maxx))
            y = maxy + h + 1.0
        elif side == 2:
            x = minx - h - 1.0
            y = float(rng.uniform(miny, maxy))
        else:
            x = maxx + h + 1.0
            y = float(rng.uniform(miny, maxy))
        cands.append((x, y, th + float(rng.normal(0.0, 0.05))))

    for _ in range(8):
        x = float(rng.uniform(minx - 0.8, maxx + 0.8))
        y = float(rng.uniform(miny - 0.8, maxy + 0.8))
        th = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
        cands.append((x, y, th + float(rng.normal(0.0, 0.12))))

    best = None
    best_score = -1e90
    for x, y, th in cands:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(th)):
            continue
        d2 = (arr[:, 0] - x) ** 2 + (arr[:, 1] - y) ** 2
        gap = float(np.min(d2)) if n else 4.0
        h = _square_half(th)
        nxmin, nxmax = min(minx, x - h), max(maxx, x + h)
        nymin, nymax = min(miny, y - h), max(maxy, y + h)
        newside = max(nxmax - nxmin, nymax - nymin)
        score = gap - 0.06 * newside
        if score > best_score:
            best_score = score
            best = (x, y, th)
    if best is None:
        best = (cx, cy, 0.0)
    return np.array([[best[0], best[1], best[2]]], dtype=float)


def growth_seed(n, target, rng, core_m=None):
    """Nucleation/growth construction: start from a smaller valid core and
    sequentially insert squares at contact-face and gap candidates.  This is a
    reusable primitive used by the local, macro, and global searches."""
    if n <= 1:
        return center_layout(grid_layout(n))
    if core_m is None:
        k = math.isqrt(n)
        if k * k < n and rng.random() < 0.45:
            core_m = k * k
        elif n > 2 and rng.random() < 0.55:
            core_m = n - 1
        else:
            c = _core_candidates(n, rng)
            core_m = int(c[int(rng.integers(len(c)))]) if c else max(1, n - 1)
    core_m = max(1, min(int(n) - 1, int(core_m)))
    core = get_best_layout(core_m)
    if core is None or len(core) != core_m or not np.all(np.isfinite(core)):
        core = grid_layout(core_m)
    arr = center_layout(wrap_angles(np.asarray(core, dtype=float))).copy()
    for _ in range(n - core_m):
        new = _insert_one(arr, rng)
        arr = np.vstack([arr, new])
        arr = center_layout(wrap_angles(arr))
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return structured_seed(n, target, rng)
    return wrap_angles(center_layout(arr))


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
        shrink = 10.0 ** float(rng.uniform(-3.3, -0.95))
        target = max(lower * 1.0002, best_side * (1.0 - shrink))
        mode = float(rng.random())
        if mode < 0.34:
            scale = max(0.30, target / max(1.0, math.sqrt(m)))
            seed = perturb_layout(
                best, rng,
                0.0015 + 0.026 * float(rng.random()) * scale,
                0.018 + 0.095 * float(rng.random()),
                rotate_prob=(0.06 if rng.random() < 0.30 else 0.0),
            )
        elif mode < 0.58:
            seed = structured_seed(m, target * 1.005, rng)
        elif mode < 0.74 and m > 3:
            seed = macro_grid_seed(m, target * 1.005, rng)
        elif mode < 0.88 and m > 4:
            seed = growth_seed(m, target * 1.005, rng)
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


def optimize_small_block(n, layout, rng, deadline):
    if n <= 1:
        return center_layout(np.array([[0.0, 0.0, 0.0]], dtype=float)), 1.0
    try:
        best = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        best = get_best_layout(n)
    if best.ndim != 2 or best.shape[1] != 3 or len(best) != n or not np.all(np.isfinite(best)):
        best = get_best_layout(n)
    if best.ndim != 2 or best.shape[1] != 3 or len(best) != n or not np.all(np.isfinite(best)):
        best = center_layout(grid_layout(n))
    if not is_overlap_free(best):
        best = get_best_layout(n)
    if not is_overlap_free(best):
        best = center_layout(grid_layout(n))

    best_side = layout_side(best)
    remember(n, best)
    lower = math.sqrt(n)
    f, s = np.triu_indices(n, 1)
    it = 0

    while time.time() < deadline and time_left() > 0.42 and it < 110:
        it += 1
        gap = max(0.0, best_side / lower - 1.0)
        if gap > 0.035 or (it % 3) == 0:
            extra = min(0.20, max(0.008, 0.65 * gap + 0.015))
            target = lower * (1.0 + float(rng.uniform(0.0005, extra)))
        else:
            shrink = 10.0 ** float(rng.uniform(-3.0, -0.85))
            target = best_side * (1.0 - shrink)
        target = max(lower * 1.00001, target)

        kind = int(rng.integers(0, 5))
        if kind == 0:
            seed = structured_seed(n, target * 1.005, rng)
        elif kind == 1:
            seed = random_layout_target(n, target * 1.005, rng)
        elif kind == 2:
            seed = perturb_layout(
                best, rng,
                0.004 + 0.020 * float(rng.random()),
                0.030 + 0.110 * float(rng.random()),
                rotate_prob=0.09,
            )
        elif kind == 3 and n > 4:
            seed = growth_seed(n, target * 1.005, rng)
        else:
            seed = structured_seed(n, target * 1.020, rng)

        if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
            continue

        rel, _ = relax_energy(seed, target, n, f, s, maxiter=90)
        cands = []
        try:
            rep = pbd_repair(rel, target, n, f, s, rng, iters=120)
            if rep is not None:
                cands.append(rep[0])
        except Exception:
            pass
        try:
            out, sout, ov = direct_relax(rel, n, f, s, penalty=125.0, maxiter=100)
            if ov <= 1e-8:
                cands.append(out)
        except Exception:
            pass

        for cand in cands:
            if cand is None:
                continue
            try:
                arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
                continue
            if not is_overlap_free(arr):
                continue
            cs = layout_side(arr)
            if cs < best_side - 1e-12:
                if n <= 12 and time.time() < deadline - 0.02:
                    try:
                        rot = best_global_rotation(arr, coarse=24, fine=6)
                        if is_overlap_free(rot):
                            rs = layout_side(rot)
                            if rs < cs - 1e-12:
                                arr, cs = center_layout(rot), rs
                    except Exception:
                        pass
                best, best_side = arr, cs
                remember(n, best)

    if time.time() < deadline and time_left() > 0.36:
        try:
            rot = best_global_rotation(best, coarse=32, fine=8)
            if is_overlap_free(rot):
                rs = layout_side(rot)
                if rs < best_side - 1e-12:
                    best, best_side = center_layout(rot), rs
                    remember(n, best)
        except Exception:
            pass
    return best, best_side


def near_square_chain(n, rng, deadline):
    k = math.isqrt(n)
    if k < 3:
        return None
    r = n - k * k
    if r <= 0 or r > 4:
        return None

    k0 = 2
    n0 = k0 * k0 + r
    if n0 >= n:
        return None

    base = get_best_layout(n0)
    if base.ndim != 2 or base.shape[1] != 3 or len(base) != n0 or not np.all(np.isfinite(base)):
        base = center_layout(grid_layout(n0))
    base_side = layout_side(base)
    grid_side = layout_side(grid_layout(n0))
    base_lb = math.sqrt(max(1.0, n0))

    need_base = ((not is_overlap_free(base)) or base_side >= grid_side - 1e-9
                 or base_side > base_lb * 1.085)
    if need_base:
        if time_left() > 0.52:
            base_budget = 0.72 if base_side > base_lb * 1.10 else 0.56
            base_deadline = min(deadline, time.time() + base_budget)
            if base_deadline > time.time() + 0.03:
                base, base_side = optimize_small_block(n0, base, rng, base_deadline)

    remember(n0, base)
    prev = center_layout(wrap_angles(base))
    prev_side = layout_side(prev)

    for kk in range(k0 + 1, k + 1):
        n_sub = kk * kk + r
        variants = [prev]

        if n_sub <= 420 and time.time() < deadline - 0.055 and time_left() > 0.58:
            try:
                rot = best_global_rotation(prev, coarse=24, fine=6)
                if is_overlap_free(rot) and layout_side(rot) < prev_side - 1e-12:
                    variants.append(center_layout(rot))
            except Exception:
                pass

        best_cand = None
        best_cs = float("inf")
        for var in variants:
            cand = compose_corner_raw(n_sub, kk - 1, var, corner=0)
            if cand is None or len(cand) != n_sub or not np.all(np.isfinite(cand)):
                continue
            if not is_overlap_free(cand):
                continue
            cs = layout_side(cand)
            if cs < best_cs:
                best_cand, best_cs = center_layout(cand), cs

        ex = get_best_layout(n_sub)
        if (ex.ndim == 2 and ex.shape[1] == 3 and len(ex) == n_sub
                and np.all(np.isfinite(ex)) and is_overlap_free(ex)):
            cs = layout_side(ex)
            if cs < best_cs:
                best_cand, best_cs = center_layout(wrap_angles(ex)), cs

        if best_cand is None:
            best_cand = center_layout(grid_layout(n_sub))
            best_cs = layout_side(best_cand)

        if n_sub <= 420 and time.time() < deadline - 0.025 and time_left() > 0.56:
            try:
                rot = best_global_rotation(best_cand, coarse=28, fine=7)
                if is_overlap_free(rot):
                    rs = layout_side(rot)
                    if rs < best_cs - 1e-12:
                        best_cand, best_cs = center_layout(rot), rs
            except Exception:
                pass

        if (n_sub < n and n_sub <= 320 and time_left() > 0.95
                and time.time() < deadline - 0.08):
            lb_sub = math.sqrt(max(1.0, n_sub))
            gap_sub = best_cs / lb_sub - 1.0
            gap_cut = 0.055 if n_sub <= 20 else (0.045 if n_sub <= 45 else 0.032)
            if gap_sub > gap_cut:
                rem_sub = deadline - time.time()
                if rem_sub > 0.08:
                    steps_left = max(1, k - kk + 1)
                    budget = min(0.28, max(0.055, rem_sub / steps_left * 0.55))
                    sub_end = min(deadline - 0.04, time.time() + budget)
                    if sub_end > time.time() + 0.03:
                        try:
                            csub, ssub = quick_improve_layout(
                                n_sub, best_cand, rng, sub_end,
                                rounds=(3 if budget > 0.14 else 2),
                                maxiter=(66 if n_sub <= 160 else 52),
                            )
                            if (csub is not None and len(csub) == n_sub
                                    and ssub < best_cs - 1e-12
                                    and is_overlap_free(csub)):
                                best_cand = center_layout(wrap_angles(csub))
                                best_cs = float(ssub)
                        except Exception:
                            pass

        if n_sub == n and time.time() < deadline - 0.06 and time_left() > 0.58:
            try:
                c2, s2 = quick_improve_layout(
                    n_sub, best_cand, rng,
                    min(deadline, time.time() + 0.55),
                    rounds=3, maxiter=72,
                )
                if (c2 is not None and len(c2) == n_sub and s2 < best_cs - 1e-12
                        and is_overlap_free(c2)):
                    best_cand = center_layout(wrap_angles(c2))
                    best_cs = s2
            except Exception:
                pass

        remember(n_sub, best_cand)
        prev, prev_side = best_cand, best_cs

    return prev if len(prev) == n else None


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
    candidates.sort(key=lambda z: (round(z[0], 12), -z[1]))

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

    candidates.sort(key=lambda z: (round(z[0], 12), -z[1]))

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


def growth_probe(n, best_layout, best_side, rng, deadline, attempts=8):
    try:
        best = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
        best_side = float(best_side)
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

    lower = math.sqrt(max(1.0, n))
    for it in range(int(attempts)):
        if time.time() >= deadline or time_left() < 0.40:
            break
        c = _core_candidates(n, rng)
        k = math.isqrt(n)
        if it % 3 == 0 and k * k < n:
            cm = k * k
        elif it % 3 == 1 and n > 2:
            cm = n - 1
        else:
            cm = int(c[int(rng.integers(len(c)))]) if c else max(1, n - 1)

        seed = growth_seed(n, best_side * 1.01, rng, core_m=cm)
        if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
            continue

        if it % 4 == 3:
            target = max(lower * 1.0001, best_side * 1.015)
        else:
            shrink = 10.0 ** float(rng.uniform(-3.6, -1.25))
            target = max(lower * 1.0001, best_side * (1.0 - shrink))

        fs, ss = pairs_for(seed)
        rel, _ = relax_energy(seed, target, n, fs, ss, maxiter=110 if n <= 220 else 60)

        cands = []
        try:
            rep = pbd_repair(rel, target, n, fs, ss, rng, iters=150 if n <= 220 else 80)
            if rep is not None:
                cands.append(rep[0])
        except Exception:
            pass
        try:
            out, sout, ov = direct_relax(rel, n, fs, ss, penalty=150.0, maxiter=110 if n <= 220 else 64)
            if ov <= 1e-8 and out is not None:
                cands.append(out)
        except Exception:
            pass

        for cand in cands:
            if cand is None:
                continue
            try:
                arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
                continue
            if not is_overlap_free(arr):
                continue
            res = certify(n, arr)
            if res is not None and res[1] < best_side - 1e-12:
                best, best_side = res[0], res[1]
                remember(n, best)

    if time.time() < deadline and time_left() > 0.35:
        try:
            rot = best_global_rotation(best, coarse=40, fine=10)
            if is_overlap_free(rot):
                res = certify(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best, best_side = res[0], res[1]
                    remember(n, best)
        except Exception:
            pass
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
        if pool and mode < 0.28:
            src = pool[int(rng.integers(len(pool)))]
            scale = max(0.35, target / max(1.0, math.sqrt(n)))
            seed = perturb_layout(
                src, rng,
                0.002 + 0.028 * float(rng.random()) * scale,
                0.020 + 0.110 * float(rng.random()),
                rotate_prob=(0.075 if rng.random() < 0.35 else 0.0),
            )
        elif mode < 0.52:
            seed = macro_grid_seed(n, target * 1.005, rng)
        elif mode < 0.68:
            seed = structured_seed(n, target * 1.010, rng)
        elif mode < 0.82:
            seed = repack_seed(best, rng)
        else:
            seed = growth_seed(n, target * 1.005, rng)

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
    while time.time() < deadline and time_left() > 0.32 and it < 170:
        it += 1
        target = best_side * (1.0 - delta)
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

        if not improved and it <= 120:
            try:
                mode = it % 5
                if mode == 0:
                    seed = perturb_layout(best, rng, 0.004 + 0.012 / math.sqrt(n), 0.035)
                elif mode == 1:
                    seed = rotate_layout(best, float(rng.normal(0.0, 0.04)))
                elif mode == 2:
                    seed = perturb_layout(best, rng, 0.012, 0.075, rotate_prob=0.08)
                elif mode == 3:
                    if n <= 700:
                        seed = growth_seed(n, max(target, 0.5), rng)
                    else:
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
            if fails > 32:
                break
    return best, best_side


def main():
    global LOADED_INC, EXTRA_BLOCKS_ARR

    puzzles = json.loads((ROOT / "puzzles.json").read_text())
    puzzle_keys = {str(int(v)) for v in puzzles}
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

    def _layout_ok(arr, m):
        return (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == int(m)
                and np.all(np.isfinite(arr)) and is_overlap_free(arr))

    def merge_best(target, allow=None):
        for mm, val in list(BEST_BY_M.items()):
            try:
                a = center_layout(wrap_angles(np.asarray(val, dtype=float)))
            except Exception:
                continue
            if not _layout_ok(a, mm):
                continue
            kk = str(int(mm))
            if allow is not None and kk not in allow:
                continue
            old = target.get(kk)
            old_side = None
            old_ok = False
            if old is not None:
                try:
                    oa = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                    if (oa.ndim == 2 and oa.shape[1] == 3 and len(oa) == int(mm)
                            and np.all(np.isfinite(oa))):
                        old_ok = is_overlap_free(oa)
                        if old_ok:
                            old_side = layout_side(oa)
                except Exception:
                    old_ok = False
            if (old is None or not old_ok or old_side is None
                    or layout_side(a) < old_side - 1e-12):
                target[kk] = a.tolist()

    def write_output(key, layout):
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        merged = dict(cached)
        merged[key] = arr.tolist()
        merge_best(merged)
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
        out[key] = arr.tolist()
        merge_best(out, allow=puzzle_keys)
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass
        for kk, vv in merged.items():
            cached[kk] = vv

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
                layout = center_layout(grid_layout(int(n))).tolist()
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
    best_result = base_result
    remember(n, best_layout)

    def consider(cand):
        nonlocal best_layout, best_side, best_result
        if cand is None:
            return False
        try:
            arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
            return False
        res = certify(n, arr)
        if res is None:
            return False
        if res[1] < best_side - 1e-12:
            best_layout, best_side, best_result = res[0], res[1], res[2]
            remember(n, best_layout)
            return True
        return False

    try:
        if time_left() > 1.20:
            consider(best_global_rotation(best_layout, coarse=96, fine=28))
    except Exception:
        pass

    growth_ran = False
    root0 = math.isqrt(n)
    rem0 = n - root0 * root0
    if 0 < rem0 <= 3 and time_left() > 1.10:
        gd = min(deadline, START_TIME + 1.70)
        if gd > time.time() + 0.05:
            growth_ran = True
            try:
                cand, cs = growth_probe(
                    n, best_layout, best_side, rng, gd,
                    attempts=(10 if n <= 220 else 6),
                )
                consider(cand)
            except Exception:
                pass

    near_deadline = min(deadline, START_TIME + (2.34 if growth_ran else 2.00))
    if time_left() > 1.05:
        try:
            cand = near_square_chain(n, rng, near_deadline)
            consider(cand)
        except Exception:
            pass

    tower_deadline = min(deadline, START_TIME + (3.38 if growth_ran else 3.05))
    if time_left() > 1.00:
        try:
            cand, cs = tower_search(n, best_layout, best_side, rng, tower_deadline, depth=0)
            consider(cand)
        except Exception:
            pass

    corner_deadline = min(deadline, START_TIME + (4.03 if growth_ran else 3.70))
    if time_left() > 0.85:
        try:
            cand, cs = try_corner_compositions(n, best_layout, best_side, rng, corner_deadline)
            consider(cand)
        except Exception:
            pass

    basin_deadline = min(deadline - 0.30, START_TIME + (7.13 if growth_ran else 6.80))
    if time_left() > 0.90:
        try:
            cand, cs = global_basin_search(n, best_layout, best_side, rng, basin_deadline)
            consider(cand)
        except Exception:
            pass

    polish_end = min(deadline, START_TIME + TIME_LIMIT - 0.52)
    if time_left() > 0.58:
        try:
            cand, cs = final_polish(n, best_layout, best_side, rng, polish_end)
            consider(cand)
        except Exception:
            pass

    try:
        if time_left() > 0.34:
            consider(best_global_rotation(best_layout, coarse=128, fine=40))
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

    final_res = certify(n, final)
    if final_res is not None:
        final = final_res[0]

    write_output(key, final)


if __name__ == "__main__":
    main()
