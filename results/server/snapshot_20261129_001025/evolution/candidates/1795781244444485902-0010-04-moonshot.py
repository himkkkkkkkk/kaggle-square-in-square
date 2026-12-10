import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

try:
    from evaluator import evaluate_layout
except Exception:
    evaluate_layout = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INCUMBENTS = HERE / "incumbents.json"
RESULT = HERE / "result.json"
BLOCKS_FILE = HERE / "blocks.json"

TIME_LIMIT = 7.4
START_TIME = time.time()
EXTRA_BLOCKS = {}

CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------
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
    a, b, c, d = bounds(arr)
    return float(max(b - a, d - c))


def center_layout(layout):
    arr = np.asarray(layout, dtype=float).copy()
    if arr.ndim != 2 or len(arr) == 0:
        return arr
    a, b, c, d = bounds(arr)
    arr[:, 0] -= 0.5 * (a + b)
    arr[:, 1] -= 0.5 * (c + d)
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


def best_global_rotation(layout, coarse=96, fine=24):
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
                options={"xatol": 1e-13, "maxiter": 48},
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


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=40000):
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


# ---------------------------------------------------------------------------
# Physical repair / energy minimisation
# ---------------------------------------------------------------------------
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
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
            arr[:, 0], arr[:, 1], c, s, first, second)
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


def direct_relax(layout, n, first, second, penalty=80.0, maxiter=140):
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


# ---------------------------------------------------------------------------
# Composition helpers (block mosaics)
# ---------------------------------------------------------------------------
def get_cached(m, layouts):
    key = str(m)
    for pool in (layouts, EXTRA_BLOCKS):
        if key in pool and isinstance(pool[key], (list, np.ndarray)) and len(pool[key]) == m:
            try:
                arr = np.asarray(pool[key], dtype=float)
            except Exception:
                continue
            if arr.ndim == 2 and arr.shape[1] == 3 and np.all(np.isfinite(arr)):
                return center_layout(wrap_angles(arr))
    return None


def _vertex_coords(layout):
    arr = np.asarray(layout, dtype=float)
    if len(arr) == 0:
        return np.array([]), np.array([])
    c = np.cos(arr[:, 2])
    s = np.sin(arr[:, 2])
    xs, ys = [], []
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            xs.append(arr[:, 0] + 0.5 * (a * c - b * s))
            ys.append(arr[:, 1] + 0.5 * (a * s + b * c))
    return np.concatenate(xs), np.concatenate(ys)


def l1_min_radius(layout):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) == 0:
        return 0.0
    X, Y = _vertex_coords(arr)
    U, V = X + Y, X - Y
    return float(0.5 * max(U.max() - U.min(), V.max() - V.min()))


def center_l1(layout):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) == 0:
        return arr, 0.0
    X, Y = _vertex_coords(arr)
    U, V = X + Y, X - Y
    uc = 0.5 * (U.min() + U.max())
    vc = 0.5 * (V.min() + V.max())
    cx = 0.5 * (uc + vc)
    cy = 0.5 * (uc - vc)
    arr[:, 0] -= cx
    arr[:, 1] -= cy
    return arr, float(0.5 * max(U.max() - U.min(), V.max() - V.min()))


def best_l1_rotation(layout, coarse=48, fine=16):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        if len(arr) == 1:
            return rotate_layout(arr, math.pi / 4.0)
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    vals = np.array([l1_min_radius(rotate_layout(arr, float(a))) for a in angles])
    order = np.argsort(vals)
    minima = []
    for idx in range(cnum):
        if vals[idx] <= vals[(idx - 1) % cnum] + 1e-12 and vals[idx] <= vals[(idx + 1) % cnum] + 1e-12:
            minima.append(idx)
    minima = sorted(minima or [int(order[0])], key=lambda i: vals[i])
    span = math.pi / (2.0 * cnum)
    best_angle = float(angles[int(order[0])])
    best_val = float(vals[int(order[0])])
    for idx in minima[:min(len(minima), 6)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda a: l1_min_radius(rotate_layout(arr, float(a))),
                bounds=(a0 - span, a0 + span),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 40},
            )
            a_ref, s_ref = float(res.x), float(res.fun)
        except Exception:
            a_ref, s_ref = a0, float(vals[idx])
        for a_test, s_test in ((a_ref, s_ref), (a0, float(vals[idx]))):
            if s_test < best_val - 1e-13:
                best_val, best_angle = s_test, a_test
    for a in np.linspace(best_angle - span, best_angle + span, max(4, int(fine)), endpoint=True):
        s = l1_min_radius(rotate_layout(arr, float(a)))
        if s < best_val - 1e-13:
            best_val, best_angle = s, float(a)
    return rotate_layout(arr, best_angle)


def compose_central(n, b, block_layout):
    m = n - 4 * b * b
    if b < 1 or m <= 0 or m >= n:
        return None
    blk = center_layout(np.asarray(block_layout, dtype=float))
    if len(blk) != m or not np.all(np.isfinite(blk)):
        return None
    try:
        blk = best_l1_rotation(blk, coarse=48, fine=16)
    except Exception:
        pass
    blk, c = center_l1(blk)
    X, Y = _vertex_coords(blk)
    max_abs_x = float(np.max(np.abs(X)))
    max_abs_y = float(np.max(np.abs(Y)))
    S = max(2.0 * b + c, 2.0 * max_abs_x, 2.0 * max_abs_y) + 1e-9
    if S <= 1e-9:
        return None
    blk[:, 0] += S / 2.0
    blk[:, 1] += S / 2.0
    parts = [blk]
    for sx in (0, 1):
        x0 = 0.0 if sx == 0 else S - b
        for sy in (0, 1):
            y0 = 0.0 if sy == 0 else S - b
            xs = x0 + np.arange(b) + 0.5
            ys = y0 + np.arange(b) + 0.5
            xx, yy = np.meshgrid(xs, ys)
            parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]))
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_central_seeds(n, layouts, rng, deadline, budget=1):
    seeds = []
    if n < 5:
        return seeds
    b = int(round(math.sqrt((n - 1) / 4.0)))
    if b < 1 or 4 * b * b + 1 != n:
        return seeds
    blk = get_cached(1, layouts)
    if blk is None or len(blk) != 1:
        blk = grid_layout(1)
    try:
        cand = compose_central(n, b, blk)
    except Exception:
        cand = None
    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
        seeds.append(cand)
    return seeds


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
        blk = best_global_rotation(wrap_angles(center_layout(blk)), coarse=40, fine=12)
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


def build_composition_seeds(n, layouts, rng, deadline, budget=56):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = []
    for b in range(k - 1, max(1, k - 7), -1):
        b_candidates.append(b)
    for b in (2, 3, 4, 5, 6, 7, 8):
        if b < k:
            b_candidates.append(b)
    seen_b = set()
    for b in b_candidates:
        if b in seen_b or b < 2 or b >= k:
            continue
        seen_b.add(b)
        m = b * b + r
        if m <= 0 or m >= n:
            continue
        blk = get_cached(m, layouts)
        if blk is None or len(blk) != m:
            continue
        for mx in (False, True):
            for my in (False, True):
                for corner in range(4):
                    if budget <= 0:
                        return seeds
                    if time_left() < 1.2 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner, mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(cand)
                        budget -= 1
    return seeds


# ---------------------------------------------------------------------------
# Local perturbation / scaling operations
# ---------------------------------------------------------------------------
def random_start_layout(n, target, rng):
    if n <= 1:
        return grid_layout(n)
    if rng.random() < 0.6:
        arr = grid_layout(n).copy()
        w = math.isqrt(n - 1) + 1
        scale = max(1e-6, float(target) / float(w))
        arr[:, :2] *= scale
        arr[:, :2] += rng.normal(0.0, 0.02 * target / math.sqrt(n + 1.0), (n, 2))
    else:
        arr = np.zeros((n, 3), dtype=float)
        rad = max(0.5, 0.46 * target)
        arr[:, 0] = rng.uniform(-rad, rad, n)
        arr[:, 1] = rng.uniform(-rad, rad, n)
    u = rng.random(n)
    arr[:, 2] = np.where(u < 0.5, 0.0, np.where(u < 0.8, math.pi / 4.0, -math.pi / 4.0))
    arr[:, 2] += rng.normal(0.0, 0.05, n)
    return wrap_angles(center_layout(arr))


def scale_for_target(layout, target, mode, rng=None):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) == 0 or target <= 1e-12:
        return arr
    minx, maxx, miny, maxy = bounds(arr)
    w = max(0.0, maxx - minx)
    h = max(0.0, maxy - miny)
    if w <= 1e-12 and h <= 1e-12:
        return arr

    def cl(f):
        return float(np.clip(f, 0.45, 1.65))

    if mode == 0:
        span = max(w, h)
        f = cl(target / span) if span > 1e-12 else 1.0
        arr[:, 0] *= f
        arr[:, 1] *= f
    elif mode == 1:
        if w >= h and w > 1e-12:
            arr[:, 0] *= cl(target / w)
        elif h > 1e-12:
            arr[:, 1] *= cl(target / h)
    elif mode == 2:
        if w > 1e-12:
            arr[:, 0] *= cl(target / w)
        if h > 1e-12:
            arr[:, 1] *= cl(target / h)
    else:
        span = max(w, h)
        f = cl(target / span) if span > 1e-12 else 1.0
        arr[:, 0] *= f
        arr[:, 1] *= f
        if rng is not None:
            arr[:, 0] += float(rng.normal(0.0, 0.006)) * arr[:, 1]
    arr = center_layout(arr)
    if rng is not None and mode == 2:
        mask = rng.random(len(arr)) < 0.15
        if np.any(mask):
            arr[mask, 2] += rng.normal(0.0, 0.006, int(np.sum(mask)))
    return wrap_angles(arr)


def anisotropic(layout, rng, strength=1.0):
    out = np.asarray(layout, dtype=float).copy()
    n = len(out)
    if n == 0:
        return out
    if rng.random() < 0.55:
        psi = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0]))
        psi += float(rng.normal(0.0, 0.06))
    else:
        psi = float(rng.uniform(0.0, math.pi))
    a = np.array([math.cos(psi), math.sin(psi)])
    f = 1.0 - float(rng.uniform(0.02, 0.18)) * float(strength)
    proj = out[:, :2] @ a
    out[:, :2] -= np.outer(proj * (1.0 - f), a)
    if rng.random() < 0.4:
        b = np.array([-a[1], a[0]])
        shear = float(rng.normal(0.0, 0.07))
        out[:, :2] += np.outer(out[:, :2] @ a, b) * shear
    return wrap_angles(center_layout(out))


def cluster_perturb(layout, rng, strength=1.0):
    out = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(out)
    if n <= 1:
        return out
    k = int(rng.integers(max(1, n // 6), max(2, n // 2) + 1))
    k = min(n, k)
    idx = rng.choice(n, size=k, replace=False)
    cx = float(np.mean(out[idx, 0]))
    cy = float(np.mean(out[idx, 1]))
    op = rng.random()
    if op < 0.5:
        ang = float(rng.choice([-math.pi / 2.0, -math.pi / 4.0, math.pi / 4.0, math.pi / 2.0]))
        ang += float(rng.normal(0.0, 0.05))
        c = math.cos(ang)
        s = math.sin(ang)
        dx = out[idx, 0] - cx
        dy = out[idx, 1] - cy
        out[idx, 0] = cx + c * dx - s * dy
        out[idx, 1] = cy + s * dx + c * dy
        out[idx, 2] += ang
    else:
        out[idx, :2] += rng.normal(0.0, 0.12 * strength, (k, 2))
        out[idx, 2] += rng.normal(0.0, 0.08, k)
    return wrap_angles(center_layout(out))


def scaled_shrink_candidates(n, layout, side, rng, deadline, count=10):
    if n <= 1 or side <= 1e-9:
        return []
    base = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(base) != n or not np.all(np.isfinite(base)):
        return []
    lower = math.sqrt(max(1.0, float(n)))
    deltas = [0.004, 0.008, 0.014, 0.022, 0.032, 0.045, 0.06, 0.08, 0.10, 0.13]
    modes = [0, 2, 1, 0, 2, 2, 1, 0, 2, 1]
    attempts = max(4, int(count))
    if n > 300:
        attempts = min(attempts, 6)
    elif n > 150:
        attempts = min(attempts, 9)
    iters = 230 if n <= 80 else (170 if n <= 180 else (120 if n <= 300 else 85))
    results = []
    for a in range(attempts):
        if time_left() <= 0.30 or time.time() > deadline:
            break
        delta = deltas[a % len(deltas)]
        target = side * (1.0 - delta)
        if target < lower * 1.0005:
            target = lower * 1.0005
        if target >= side * (1.0 - 1e-7):
            target = side * (1.0 - 0.003)
        mode = modes[a % len(modes)]
        start = scale_for_target(base, target, mode, rng)
        if a % 4 == 3:
            start = rotate_layout(start, float(rng.normal(0.0, 0.009)))
            start = scale_for_target(start, target, mode, rng)
        f, s = neighbor_pairs(start, radius=OPT_RADIUS + 0.9, max_pairs=60000)
        if len(f) == 0 and n > 1:
            f, s = np.triu_indices(n, 1)
        out = pbd_repair(start, target, n, f, s, rng, iters=iters, damp=0.74, shake=0.004)
        if out is not None:
            results.append(out[0])
    uniq = []
    for cand in sorted(results, key=layout_side):
        if cand is None or len(cand) != n or not np.all(np.isfinite(cand)):
            continue
        sd = layout_side(cand)
        if all(abs(sd - layout_side(u)) > 1e-9 for u in uniq):
            uniq.append(cand)
    return uniq


# ---------------------------------------------------------------------------
# Certification
# ---------------------------------------------------------------------------
def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr):
        return None
    side = layout_side(arr)
    if evaluate_layout is not None:
        try:
            er = evaluate_layout(n, arr.tolist())
        except Exception:
            return None
        if not getattr(er, "valid", False):
            return None
        try:
            side = float(er.side_length)
        except Exception:
            side = layout_side(arr)
    return arr, side


# ---------------------------------------------------------------------------
# New search core: portfolio basin-hopping with anisotropic & continuation moves
# ---------------------------------------------------------------------------
def portfolio_search(n, start_arr, start_side, seeds, rng, deadline, state):
    pool = []

    def pool_add(a):
        try:
            a = center_layout(wrap_angles(np.asarray(a, dtype=float)))
        except Exception:
            return
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return
        if len(pool) < 10:
            pool.append(a)
            return
        sides = [layout_side(p) for p in pool]
        w = int(np.argmax(sides))
        if layout_side(a) < sides[w] - 1e-9:
            pool[w] = a

    pool_add(start_arr)
    for s in seeds:
        if time_left() < 0.9:
            break
        pool_add(s)

    cur = center_layout(np.asarray(start_arr, dtype=float)).copy()
    cur_side = float(layout_side(cur))
    fails = 0
    it = 0

    def try_improve(arr, force=False):
        try:
            a = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
        except Exception:
            return False
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return False
        s = layout_side(a)
        if s < state["side"] - 1e-12:
            if not force and time_left() < 0.16:
                return False
            res = certify_candidate(n, a)
            if res is not None and res[1] < state["side"] - 1e-12:
                state["arr"] = res[0]
                state["side"] = res[1]
                pool_add(res[0])
                return True
        return False

    while time_left() > 0.55 and time.time() < deadline:
        it += 1
        if (fails > 6 and pool) or (rng.random() < 0.25):
            base = center_layout(np.asarray(pool[int(rng.integers(len(pool)))], dtype=float).copy())
        else:
            base = cur.copy()
        base_side = layout_side(base)
        if base_side <= 1e-9:
            base = grid_layout(n)
            base_side = layout_side(base)
        delta = float(rng.uniform(0.004, 0.09))
        target = base_side * (1.0 - delta)
        lb = math.sqrt(n) * 1.0005
        if target < lb:
            target = lb
        if target >= base_side:
            target = base_side * 0.996
        f0, s0 = neighbor_pairs(base, radius=OPT_RADIUS + 1.0, max_pairs=60000)
        if len(f0) == 0 and n > 1:
            f0, s0 = np.triu_indices(n, 1, dtype=int)

        move = int(rng.integers(0, 100))
        st = None
        try:
            if move < 20:
                st = scale_for_target(base, target, int(rng.integers(0, 3)), rng)
            elif move < 36:
                st = anisotropic(base, rng, 1.0)
                st = scale_for_target(st, target, 0, rng)
            elif move < 50:
                st = cluster_perturb(base, rng, 1.0)
            elif move < 62:
                st = rotate_layout(base, float(rng.normal(0.0, 0.06)))
                st = scale_for_target(st, target, int(rng.integers(0, 3)), rng)
            elif move < 74:
                if n <= 400:
                    try:
                        rel, _ = relax_energy(base, target, n, f0, s0,
                                              maxiter=70 if n <= 120 else 45)
                    except Exception:
                        rel = None
                    st = rel
            elif move < 86:
                st = random_start_layout(n, max(target, lb), rng)
            else:
                if n <= 260:
                    try:
                        pen = float(rng.choice([15.0, 50.0, 150.0, 400.0]))
                        rel, rside, ov = direct_relax(base, n, f0, s0, penalty=pen,
                                                      maxiter=80 if n <= 120 else 55)
                        st = rel
                    except Exception:
                        st = None
        except Exception:
            st = None

        if st is not None:
            try:
                st = center_layout(wrap_angles(np.asarray(st, dtype=float)))
            except Exception:
                st = None
        if (st is not None and st.ndim == 2 and st.shape[1] == 3 and len(st) == n
                and np.all(np.isfinite(st))):
            f1, s1 = neighbor_pairs(st, radius=OPT_RADIUS + 1.0, max_pairs=60000)
            if len(f1) == 0 and n > 1:
                f1, s1 = np.triu_indices(n, 1, dtype=int)
            iters = 180 if n <= 120 else (120 if n <= 260 else 85)
            res = pbd_repair(st, target, n, f1, s1, rng, iters=iters, damp=0.74, shake=0.004)
            if res is not None:
                arr = res[0]
                if try_improve(arr):
                    fails = 0
                    cur = state["arr"].copy()
                    cur_side = state["side"]
                else:
                    s_new = layout_side(arr)
                    if s_new < cur_side - 1e-9:
                        cur = arr
                        cur_side = s_new
                        fails = max(0, fails - 1)
                    elif s_new <= cur_side * (1.0 + 0.004) and rng.random() < 0.5:
                        cur = arr
                        cur_side = s_new
                        fails += 1
                    else:
                        fails += 1
            else:
                fails += 1
        else:
            fails += 1

        if it % 20 == 0 and time_left() > 0.9 and cur_side > 1e-9:
            try:
                rot = best_global_rotation(cur, coarse=36, fine=10)
                try_improve(rot)
                if layout_side(rot) < cur_side - 1e-9:
                    cur = center_layout(rot)
                    cur_side = layout_side(cur)
            except Exception:
                pass

        if fails > 30:
            fails = 0
            if pool and rng.random() < 0.5:
                cur = center_layout(np.asarray(pool[int(rng.integers(len(pool)))], dtype=float).copy())
            else:
                cur = random_start_layout(n, max(math.sqrt(n) * 1.0, state["side"] * 0.97), rng)
            cur_side = layout_side(cur)
        if time_left() < 0.5:
            break
    return state


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    puzzles = []
    try:
        loaded_puzzles = json.loads((ROOT / "puzzles.json").read_text())
        if isinstance(loaded_puzzles, list):
            puzzles = loaded_puzzles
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

    layouts = {kk: val for kk, val in cached.items() if isinstance(val, list)}
    rng = np.random.default_rng()

    def write_output(key, layout):
        n_val = int(key)
        try:
            arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        except Exception:
            arr = center_layout(grid_layout(n_val))
        if len(arr) != n_val or not np.all(np.isfinite(arr)) or not is_overlap_free(arr):
            arr = center_layout(grid_layout(n_val))

        merged = dict(cached)
        new_side = layout_side(arr)
        old = merged.get(key)
        do_update = old is None
        if old is not None:
            try:
                old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                if (len(old_arr) != n_val or not np.all(np.isfinite(old_arr))
                        or not is_overlap_free(old_arr)):
                    do_update = True
                else:
                    do_update = new_side < layout_side(old_arr) - 1e-9
            except Exception:
                do_update = True
        if do_update:
            merged[key] = arr.tolist()

        try:
            INCUMBENTS.write_text(json.dumps(merged))
        except Exception:
            pass

        selected = merged.get(key, arr.tolist())
        try:
            sel = center_layout(wrap_angles(np.asarray(selected, dtype=float)))
            if len(sel) != n_val or not is_overlap_free(sel):
                sel = center_layout(grid_layout(n_val))
            selected = sel.tolist()
        except Exception:
            selected = center_layout(grid_layout(n_val)).tolist()

        out = {}
        try:
            if RESULT.exists():
                prev = json.loads(RESULT.read_text())
                if isinstance(prev, dict):
                    out = prev
        except Exception:
            out = {}
        out[key] = selected
        try:
            RESULT.write_text(json.dumps(out))
        except Exception:
            pass

    if requested is None:
        out = {}
        merged = dict(cached)
        keys = puzzles if puzzles else sorted(
            layouts.keys(),
            key=lambda x: int(x) if str(x).isdigit() else 0,
        )
        for nn in keys:
            key_str = str(nn)
            nv = int(nn)
            arr = None
            if key_str in layouts:
                res = certify_candidate(nv, layouts[key_str])
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(nv))
            out[key_str] = arr.tolist()
            if key_str not in merged:
                merged[key_str] = out[key_str]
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

    best_layout = None
    best_side = float("inf")
    if key in layouts:
        res = certify_candidate(n, layouts[key])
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
        write_output(key, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
        write_output(key, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.6
    state = {"arr": center_layout(np.asarray(best_layout, dtype=float)), "side": float(best_side)}

    def try_improve_top(cand, force=False):
        try:
            a = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return False
        s = layout_side(a)
        if s < state["side"] - 1e-12:
            if not force and time_left() < 0.16:
                return False
            res = certify_candidate(n, a)
            if res is not None and res[1] < state["side"] - 1e-12:
                state["arr"] = res[0]
                state["side"] = res[1]
                return True
        return False

    # Phase A: rotate incumbent to its best bounding orientation.
    try:
        if time_left() > 1.2:
            rot = best_global_rotation(state["arr"], coarse=72, fine=22)
            try_improve_top(rot)
    except Exception:
        pass

    # Phase B: constructive seeds (scaled shrink + block compositions).
    seeds = []
    if time_left() > 1.0:
        try:
            budget = min(0.9, max(0.28, time_left() * 0.12))
            dl = min(deadline, time.time() + budget)
            sc = scaled_shrink_candidates(n, state["arr"], state["side"], rng, dl,
                                          count=11 if n <= 300 else 8)
            for c in sc:
                seeds.append(c)
                try_improve_top(c)
        except Exception:
            pass

    if n >= 5 and time_left() > 1.2:
        try:
            dl = min(deadline, time.time() + min(0.9, max(0.3, time_left() * 0.12)))
            comp = []
            try:
                comp.extend(build_central_seeds(n, layouts, rng, dl))
            except Exception:
                pass
            try:
                comp.extend(build_composition_seeds(n, layouts, rng, dl))
            except Exception:
                pass
            clean = []
            for c in comp:
                try:
                    arr = np.asarray(c, dtype=float)
                except Exception:
                    continue
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
                    clean.append(center_layout(arr))
            clean.sort(key=layout_side)
            for c in clean[:20]:
                seeds.append(c)
                try_improve_top(c)
            seeds.extend(clean[:16])
        except Exception:
            pass

    # Phase C: portfolio basin-hopping.
    if time_left() > 0.8:
        try:
            portfolio_search(n, state["arr"].copy(), state["side"], seeds, rng, deadline, state)
        except Exception:
            pass

    # Phase D: final rotation polish.
    try:
        if time_left() > 0.28:
            rot = best_global_rotation(state["arr"], coarse=120, fine=36)
            try_improve_top(rot)
    except Exception:
        pass

    write_output(key, state["arr"])


if __name__ == "__main__":
    main()
