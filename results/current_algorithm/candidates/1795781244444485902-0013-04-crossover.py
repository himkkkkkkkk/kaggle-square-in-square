import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

ROOT = Path(__file__).resolve().parents[1]
INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")
BLOCKS_FILE = Path(__file__).with_name("blocks.json")

TIME_LIMIT = 8.10
START_TIME = time.time()
EXTRA_BLOCKS = {}
LOCAL_N_MAX = 420
CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(arr):
    arr = np.asarray(arr, dtype=float)
    xy = arr[:, :2]
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    return (
        float(np.min(xy[:, 0] - h)),
        float(np.max(xy[:, 0] + h)),
        float(np.min(xy[:, 1] - h)),
        float(np.max(xy[:, 1] + h)),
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
        pairs = pairs[np.argsort(dd)[:max_pairs]]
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
    if len(arr) <= 1:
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
    for _ in range(int(iters)):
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
            arr[:, 0], arr[:, 1], c, s, first, second
        )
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


def pbd_soft(layout, target_side, n, first, second, rng=None,
             iters=70, damp=0.72, shake=0.004):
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
    for _ in range(int(iters)):
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        mid = 0.5 * (lo + hi)
        wid = np.maximum(0.5 * (hi - lo), 0.0)
        arr[:, 0] = np.clip(arr[:, 0], mid - wid, mid + wid)
        arr[:, 1] = np.clip(arr[:, 1], mid - wid, mid + wid)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
            arr[:, 0], arr[:, 1], c, s, first, second
        )
        min_sep = np.min(sep, axis=1)
        cur_max = float(np.max(min_sep))
        if cur_max <= tol:
            break
        if cur_max > prev_max - 1e-7:
            stuck += 1
        else:
            stuck, prev_max = 0, cur_max
        if stuck > 12 and rng is not None:
            arr[:, :2] += rng.normal(0.0, shake, (n, 2))
            arr[:, 2] += rng.normal(0.0, 0.02, n)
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
    return wrap_angles(center_layout(arr))


def pick_cluster(arr, rng, mode=None):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n <= 2:
        return np.arange(n, dtype=int)
    if mode is None:
        mode = int(rng.integers(0, 5))
    if mode == 0:
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        proj = arr[:, 0] * math.cos(theta) + arr[:, 1] * math.sin(theta)
        cut = float(np.quantile(proj, rng.uniform(0.28, 0.72)))
        idx = np.where(proj >= cut)[0]
    elif mode == 1:
        minx, maxx, miny, maxy = bounds(arr)
        cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        sx, sy = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
        idx = np.where(((arr[:, 0] >= cx) == sx) & ((arr[:, 1] >= cy) == sy))[0]
    elif mode == 2:
        seed = int(rng.integers(0, n))
        d = (arr[:, 0] - arr[seed, 0]) ** 2 + (arr[:, 1] - arr[seed, 1]) ** 2
        k = max(2, int(round(n * rng.uniform(0.15, 0.5))))
        idx = np.argsort(d)[:min(k, n)]
    elif mode == 3:
        minx, maxx, miny, maxy = bounds(arr)
        edge = np.minimum.reduce([
            arr[:, 0] - minx, maxx - arr[:, 0],
            arr[:, 1] - miny, maxy - arr[:, 1],
        ])
        k = max(2, int(round(n * rng.uniform(0.2, 0.5))))
        idx = np.argsort(edge)[:min(k, n)]
    else:
        order = np.argsort(arr[:, 1])
        k = min(max(2, int(round(n * rng.uniform(0.2, 0.6)))), n)
        start = int(rng.integers(0, max(1, n - k + 1)))
        idx = order[start:start + k]
    return np.asarray(idx, dtype=int)


def rigid_transform(layout, idx, angle, shift=(0.0, 0.0)):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    idx = np.asarray(idx, dtype=int)
    if len(idx) == 0 or len(idx) > len(arr):
        return wrap_angles(arr)
    sub = arr[idx].copy()
    piv = sub[:, :2].mean(axis=0)
    c, s = math.cos(angle), math.sin(angle)
    x = sub[:, 0] - piv[0]
    y = sub[:, 1] - piv[1]
    sub[:, 0] = c * x - s * y + piv[0] + float(shift[0])
    sub[:, 1] = s * x + c * y + piv[1] + float(shift[1])
    sub[:, 2] += angle
    arr[idx] = sub
    return wrap_angles(center_layout(arr))


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(
        x, y, cos, sin, first, second
    )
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
        h_a = 0.5 * (
            np.sign(duj_i) * (apx * c_j + apy * s_j)
            + np.sign(dvj_i) * (apx * (-s_j) + apy * c_j)
        )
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
        h_i = 0.5 * (
            np.sign(du_i) * (apx * c_i + apy * s_i)
            + np.sign(dv_i) * (apx * (-s_i) + apy * c_i)
        )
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
            options={
                "maxiter": int(maxiter),
                "ftol": 1e-15,
                "gtol": 1e-10,
                "maxls": 35,
                "maxcor": 20,
            },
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
            options={
                "maxiter": int(maxiter),
                "ftol": 1e-15,
                "gtol": 1e-10,
                "maxls": 40,
                "maxcor": 20,
            },
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def cluster_move(layout, target_side, n, rng, iters=140):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or n < 3 or target_side <= 1e-9:
        return None
    idx = pick_cluster(arr, rng)
    tries = 0
    while (len(idx) < 2 or len(idx) > n - 1) and tries < 3:
        idx = pick_cluster(arr, rng, mode=int(rng.integers(0, 5)))
        tries += 1
    if len(idx) < 2 or len(idx) > n - 1:
        return None
    pool = [
        -math.pi / 4.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 2.0,
        -math.pi / 2.0, math.pi / 2.0, 0.0, 0.0,
    ]
    ang = float(rng.choice(pool))
    if abs(ang) < 1e-12:
        ang = float(rng.normal(0.0, 0.06))
    moved = rigid_transform(
        arr, idx, ang,
        (float(rng.normal(0.0, 0.03)), float(rng.normal(0.0, 0.03))),
    )
    f, s = neighbor_pairs(moved, radius=OPT_RADIUS)
    if len(f) == 0:
        return None
    cand = pbd_repair(moved, target_side, n, f, s, rng, iters=iters)
    if cand is not None:
        return cand
    if time_left() < 1.2:
        return None
    soft = pbd_soft(moved, target_side, n, f, s, rng, iters=max(40, iters // 2))
    if soft is None:
        return None
    rel, _ = relax_energy(soft, target_side, n, f, s, maxiter=90)
    return pbd_repair(rel, target_side, n, f, s, rng, iters=iters)


def _vacancy_candidates(idx, arr, half, rng, count=120):
    theta0 = float(arr[idx, 2])
    angles = np.array([theta0, 0.0, math.pi / 4.0, -math.pi / 4.0], dtype=float)
    g = 8 if count < 220 else 10
    parts = []
    for a in angles:
        h = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        lo_x, hi_x = -half + h, half - h
        lo_y, hi_y = -half + h, half - h
        if lo_x > hi_x + 1e-12 or lo_y > hi_y + 1e-12:
            continue
        xx, yy = np.meshgrid(np.linspace(lo_x, hi_x, g), np.linspace(lo_y, hi_y, g))
        parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, a)]))
    rcount = max(20, int(count) // 2)
    a_rand = rng.normal(theta0, 0.18, rcount)
    mix = max(4, rcount // 3)
    a_rand[:mix] = rng.choice(angles, size=mix)
    parts.append(np.column_stack([
        rng.uniform(-half, half, rcount),
        rng.uniform(-half, half, rcount),
        a_rand,
    ]))
    cand = np.vstack(parts)
    th = cand[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    ok = (
        (np.abs(cand[:, 0]) + h <= half + 1e-9)
        & (np.abs(cand[:, 1]) + h <= half + 1e-9)
        & np.all(np.isfinite(cand), axis=1)
    )
    return cand[ok]


def _candidate_overlap(cands, existing, arr):
    c_count, m_count = len(cands), len(existing)
    if c_count == 0:
        return np.array([], dtype=float)
    if m_count == 0:
        return np.full(c_count, -1.0)
    allsq = np.vstack([cands, arr[np.asarray(existing, dtype=int)]])
    th = allsq[:, 2]
    first = np.repeat(np.arange(c_count), m_count)
    second = np.tile(np.arange(c_count, c_count + m_count), c_count)
    sep = _pair_terms(
        allsq[:, 0], allsq[:, 1], np.cos(th), np.sin(th), first, second
    )[-1]
    return np.max(np.min(sep, axis=1).reshape(c_count, m_count), axis=1)


def vacancy_reinsert(layout, target_side, n, rng, iters=110, max_candidates=120):
    if n <= 1 or target_side <= 1e-9:
        return None
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target_side)
    if half <= 0.0:
        return None
    max_k = min(6, n - 1)
    k = n if max_k < 2 else int(rng.integers(2, max_k + 1))
    minx, maxx, miny, maxy = bounds(arr)
    edge = np.minimum.reduce([
        arr[:, 0] - minx, maxx - arr[:, 0],
        arr[:, 1] - miny, maxy - arr[:, 1],
    ])
    if rng.random() < 0.70:
        pool = np.where(edge <= np.percentile(edge, 45.0))[0]
        seed = int(rng.choice(pool)) if len(pool) else int(rng.integers(n))
    else:
        seed = int(rng.integers(n))
    d = (arr[:, 0] - arr[seed, 0]) ** 2 + (arr[:, 1] - arr[seed, 1]) ** 2
    d[seed] = -1.0
    removed = [seed] + [int(i) for i in np.argsort(d)[:max(0, k - 1)]]
    if rng.random() < 0.25:
        removed = list(rng.choice(n, size=k, replace=False))
    removed = np.asarray(removed, dtype=int)
    keep = np.ones(n, dtype=bool)
    keep[removed] = False
    existing = [int(i) for i in np.where(keep)[0]]
    out = arr.copy()
    order = removed.tolist()
    rng.shuffle(order)
    for idx in order:
        cands = _vacancy_candidates(int(idx), out, half, rng, count=max_candidates)
        if len(cands) == 0:
            return None
        out[idx] = cands[int(np.argmin(_candidate_overlap(cands, existing, out)))]
        existing.append(int(idx))
    out = center_layout(wrap_angles(out))
    f, s = neighbor_pairs(out, radius=OPT_RADIUS)
    if len(f) == 0 or max_overlap(out, f, s) <= 1e-7:
        side = layout_side(out)
        if side <= target_side + 1e-6:
            return out, side
    cand = pbd_repair(out, target_side, n, f, s, rng, iters=iters)
    return cand if cand is not None else None


def compression_move(layout, target_side, n, rng, iters=130):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) != n or n < 2 or target_side <= 1e-9:
        return None
    cur = layout_side(arr)
    if cur <= 1e-9:
        return None
    base = max(0.88, min(0.998, float(target_side) / cur))
    scales = (base, max(0.86, base - 0.015), min(0.999, base + 0.008))
    for si, scale in enumerate(scales):
        if time_left() < 0.75:
            break
        try:
            b = arr.copy()
            b[:, 0] *= float(scale)
            b[:, 1] *= float(scale)
            b[:, 2] += rng.normal(0.0, 0.015 + 0.008 * si, n)
            if si > 0:
                b = rotate_layout(b, float(rng.normal(0.0, 0.012)))
            b = wrap_angles(center_layout(b))
            f, s = neighbor_pairs(b, radius=3.2, max_pairs=60000)
            if len(f) == 0:
                continue
            rel, _ = relax_energy(b, target_side, n, f, s, maxiter=110)
            cand = pbd_repair(rel, target_side, n, f, s, rng, iters=iters)
            if cand is not None and layout_side(cand[0]) < cur - 1e-12:
                return cand[0]
            out, sd, ov = direct_relax(b, n, f, s, penalty=170.0, maxiter=130)
            if ov <= 1e-7 and layout_side(out) < cur - 1e-12:
                return out
            c2 = pbd_repair(out, target_side, n, f, s, rng, iters=max(60, iters // 2))
            if c2 is not None and layout_side(c2[0]) < cur - 1e-12:
                return c2[0]
        except Exception:
            continue
    return None


def _vertex_coords(layout):
    arr = np.asarray(layout, dtype=float)
    if len(arr) == 0:
        return np.array([]), np.array([])
    c, s = np.cos(arr[:, 2]), np.sin(arr[:, 2])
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
    x, y = _vertex_coords(arr)
    u, v = x + y, x - y
    return float(0.5 * max(u.max() - u.min(), v.max() - v.min()))


def center_l1(layout):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) == 0:
        return arr, 0.0
    x, y = _vertex_coords(arr)
    u, v = x + y, x - y
    uc = 0.5 * (u.min() + u.max())
    vc = 0.5 * (v.min() + v.max())
    arr[:, 0] -= 0.5 * (uc + vc)
    arr[:, 1] -= 0.5 * (uc - vc)
    return arr, float(0.5 * max(u.max() - u.min(), v.max() - v.min()))


def best_l1_rotation(layout, coarse=48, fine=16):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return rotate_layout(arr, math.pi / 4.0) if len(arr) == 1 else arr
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
    x, y = _vertex_coords(blk)
    s = max(2.0 * b + c, 2.0 * float(np.max(np.abs(x))), 2.0 * float(np.max(np.abs(y)))) + 1e-9
    if s <= 1e-9:
        return None
    blk[:, 0] += s / 2.0
    blk[:, 1] += s / 2.0
    parts = [blk]
    for sx in (0, 1):
        for sy in (0, 1):
            xs = (0.0 if sx == 0 else s - b) + np.arange(b) + 0.5
            ys = (0.0 if sy == 0 else s - b) + np.arange(b) + 0.5
            xx, yy = np.meshgrid(xs, ys)
            parts.append(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]))
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return center_layout(wrap_angles(arr))


def build_central_seeds(n, layouts):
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
    blk[:, 0] += (b - maxx) if x0 == 0 else ((k - b) - minx)
    blk[:, 1] += (b - maxy) if y0 == 0 else ((k - b) - miny)
    rest = [
        [col + 0.5, row + 0.5, 0.0]
        for row in range(k)
        for col in range(k)
        if not (x0 <= col < x0 + b and y0 <= row < y0 + b)
    ]
    arr = np.vstack([blk, np.asarray(rest, dtype=float)]) if rest else blk
    return wrap_angles(center_layout(arr))


def build_composition_seeds(n, layouts, rng, deadline, budget=56):
    seeds = []
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or k < 3 or n > 1800:
        return seeds
    b_candidates = list(range(k - 1, max(1, k - 7), -1))
    b_candidates += [b for b in (2, 3, 4, 5, 6, 7, 8) if b < k]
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
                    if time_left() < 2.0 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner, mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(cand)
                        budget -= 1
    base = get_cached(n - 1, layouts) if n > 1 else None
    if base is not None and len(base) == n - 1 and budget > 0:
        arr = center_layout(base)
        minx, maxx, miny, maxy = bounds(arr)
        for kk in range(8):
            if time_left() < 2.0:
                break
            if kk < 4:
                x = rng.uniform(minx - 0.3, maxx + 0.3)
                y = rng.uniform(miny - 0.3, maxy + 0.3)
            else:
                side_id, u, off = kk % 4, rng.uniform(miny, maxy), 0.55
                if side_id == 0:
                    x, y = maxx + off, u
                elif side_id == 1:
                    x, y = minx - off, u
                elif side_id == 2:
                    x, y = rng.uniform(minx, maxx), maxy + off
                else:
                    x, y = rng.uniform(minx, maxx), miny - off
            theta = float(rng.choice([0.0, np.pi / 4.0, -np.pi / 4.0])) + rng.normal(0.0, 0.02)
            seeds.append(wrap_angles(center_layout(np.vstack([arr, [x, y, theta]]))))
    return seeds


def build_block_seeds(n, layouts, rng, deadline, budget=3):
    seeds = []
    if n < 6:
        return seeds
    base = get_cached(n, layouts)
    if base is None:
        base = center_layout(grid_layout(n))
    bside = layout_side(base)
    if bside <= 1e-9:
        return seeds
    for _ in range(int(budget)):
        if time_left() < 1.8 or time.time() > deadline:
            break
        try:
            idx = pick_cluster(base, rng)
            if len(idx) < 2 or len(idx) >= n:
                continue
            ang = float(rng.choice([-math.pi / 4.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 2.0, 0.0]))
            if abs(ang) < 1e-12:
                ang = float(rng.normal(0.0, 0.05))
            moved = rigid_transform(base, idx, ang, (0.0, 0.0))
            f, s = neighbor_pairs(moved, radius=OPT_RADIUS)
            if len(f) == 0:
                continue
            goal = bside * 0.9995
            got = pbd_repair(moved, goal, n, f, s, rng, iters=130)
            if got is None:
                soft = pbd_soft(moved, goal, n, f, s, rng, iters=60)
                if soft is None:
                    continue
                rel, _ = relax_energy(soft, goal, n, f, s, maxiter=80)
                got = pbd_repair(rel, goal, n, f, s, rng, iters=110)
            if got is not None and len(got[0]) == n and np.all(np.isfinite(got[0])):
                seeds.append(np.asarray(got[0], dtype=float))
        except Exception:
            continue
    return seeds


def build_center_block_seeds(n, layouts, rng, deadline, target_side, budget=6):
    seeds = []
    if n < 10 or target_side <= 1e-9:
        return seeds
    k = math.isqrt(n)
    r = n - k * k
    if r <= 0 or r > 9 or k < 3:
        return seeds
    opts = []
    seen_m = set()
    max_b = min(8, k - 1)
    for b in range(2, max_b + 1):
        m = b * b + r
        if m <= 0 or m >= n or m in seen_m:
            continue
        blk = get_cached(m, layouts)
        if blk is None or len(blk) != m:
            continue
        seen_m.add(m)
        try:
            blk = best_global_rotation(center_layout(wrap_angles(blk)), coarse=36, fine=10)
        except Exception:
            blk = center_layout(wrap_angles(blk))
        side_b = layout_side(blk)
        opts.append((side_b - b, b, m, blk))
    opts.sort(key=lambda z: z[0])
    if not opts:
        return seeds
    for _, b, m, blk in opts[:4]:
        if budget <= 0 or time_left() < 1.8 or time.time() > deadline:
            break
        minx, maxx, miny, maxy = bounds(blk)
        cx0, cy0 = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        xs = sorted(set([(k - b) // 2, (k - b + 1) // 2]))
        ys = sorted(set([(k - b) // 2, (k - b + 1) // 2]))
        for x0 in xs:
            if x0 < 0 or x0 > k - b:
                continue
            for y0 in ys:
                if budget <= 0 or time_left() < 1.6 or time.time() > deadline:
                    return seeds
                rest = []
                for row in range(k):
                    if y0 <= row < y0 + b:
                        for col in range(x0):
                            rest.append([col + 0.5, row + 0.5, 0.0])
                        for col in range(x0 + b, k):
                            rest.append([col + 0.5, row + 0.5, 0.0])
                    else:
                        for col in range(k):
                            rest.append([col + 0.5, row + 0.5, 0.0])
                if not rest:
                    continue
                blk2 = blk.copy()
                tx = x0 + 0.5 * b
                ty = y0 + 0.5 * b
                blk2[:, 0] += tx - cx0
                blk2[:, 1] += ty - cy0
                arr = center_layout(wrap_angles(np.vstack([np.asarray(rest, dtype=float), blk2])))
                if len(arr) != n or not np.all(np.isfinite(arr)):
                    continue
                got = None
                try:
                    f, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=60000)
                    if len(f):
                        out, sd, ov = direct_relax(arr, n, f, s2, penalty=170.0, maxiter=150)
                        if ov <= 1e-8:
                            got = out
                        else:
                            rel, _ = relax_energy(out, target_side, n, f, s2, maxiter=110)
                            cand = pbd_repair(rel, target_side, n, f, s2, rng, iters=140)
                            if cand is not None:
                                got = cand[0]
                            else:
                                cand = pbd_repair(arr, target_side, n, f, s2, rng, iters=140)
                                if cand is not None:
                                    got = cand[0]
                    else:
                        got = arr
                except Exception:
                    got = None
                if got is not None and len(got) == n and np.all(np.isfinite(got)):
                    seeds.append(center_layout(wrap_angles(got)))
                budget -= 1
    return seeds


def base_layout_for_growth(m, layouts):
    if m <= 0:
        return None
    arr = get_cached(m, layouts)
    if arr is not None and len(arr) == m:
        return center_layout(wrap_angles(arr))
    r = math.isqrt(m)
    if r * r == m or m <= 4:
        return center_layout(wrap_angles(grid_layout(m)))
    return None


def grow_by_vacancy(n, layouts, add_count, target_side, rng, iters=120, max_candidates=140):
    if n <= add_count or target_side <= 1e-9:
        return None
    m = n - add_count
    base = base_layout_for_growth(m, layouts)
    if base is None or len(base) != m or not np.all(np.isfinite(base)):
        return None
    arr = center_layout(base)
    if layout_side(arr) <= 1e-9:
        return None
    box = max(float(target_side), float(layout_side(arr)))
    half = 0.5 * box
    if half <= 0.0:
        return None
    for _ in range(int(add_count)):
        if time_left() < 0.55:
            return None
        theta0 = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0]))
        tmp = np.vstack([arr, np.array([[0.0, 0.0, theta0]], dtype=float)])
        cands = _vacancy_candidates(len(arr), tmp, half, rng, count=max(48, int(max_candidates)))
        if len(cands) == 0:
            half *= 1.04
            cands = _vacancy_candidates(len(arr), tmp, half, rng, count=max(48, int(max_candidates)))
        if len(cands) == 0:
            return None
        ov = _candidate_overlap(cands, np.arange(len(arr), dtype=int), arr)
        order = np.argsort(ov)
        if rng.random() < 0.82:
            pick = int(order[0])
        else:
            top = min(4, len(order))
            pick = int(order[int(rng.integers(0, top))])
        arr = np.vstack([arr, cands[pick]])
    arr = center_layout(wrap_angles(arr))
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    cur = layout_side(arr)
    if is_overlap_free(arr) and cur <= target_side + 1e-6:
        return arr, cur
    f, s = neighbor_pairs(arr, radius=OPT_RADIUS, max_pairs=60000)
    if len(f):
        try:
            cand = pbd_repair(arr, target_side, n, f, s, rng, iters=iters)
        except Exception:
            cand = None
        if cand is not None:
            return cand
    if time_left() < 0.75:
        return None
    try:
        if len(f):
            rel, _ = relax_energy(arr, target_side, n, f, s, maxiter=max(50, int(iters) // 2))
            cand = pbd_repair(rel, target_side, n, f, s, rng, iters=iters)
            if cand is not None:
                return cand
        f2, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=60000)
        out, sd, ov = direct_relax(arr, n, f2, s2, penalty=130.0, maxiter=120)
        if is_overlap_free(out):
            if sd > target_side + 1e-9 and time_left() > 0.65:
                f3, s3 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=60000)
                if len(f3):
                    cand = pbd_repair(out, target_side, n, f3, s3, rng, iters=max(60, int(iters) // 2))
                    if cand is not None:
                        return cand
            return center_layout(out), float(sd)
    except Exception:
        return None
    return None


def build_growth_seeds(n, layouts, rng, deadline, target_side, budget=6):
    seeds = []
    if n <= 1 or target_side <= 1e-9:
        return seeds
    adds = [1, 2, 3]
    if n > 400:
        adds = [1, 2]
    for add in adds:
        if add >= n:
            continue
        if base_layout_for_growth(n - add, layouts) is None:
            continue
        reps = 2 if add == 1 else 1
        for _ in range(reps):
            if budget <= 0 or time_left() < 1.25 or time.time() > deadline:
                return seeds
            got = grow_by_vacancy(
                n, layouts, add, target_side, rng,
                iters=130 if add == 1 else 100,
                max_candidates=150 if add == 1 else 100,
            )
            budget -= 1
            if got is None:
                continue
            arr = center_layout(wrap_angles(np.asarray(got[0], dtype=float)))
            if len(arr) != n or not np.all(np.isfinite(arr)):
                continue
            if not is_overlap_free(arr):
                continue
            sd = layout_side(arr)
            if sd < target_side * 1.05:
                seeds.append(arr)
    return seeds


def random_start_layout(n, target, rng):
    if n <= 1:
        return grid_layout(n)
    if rng.random() < 0.55:
        arr = grid_layout(n).copy()
        w = math.isqrt(n - 1) + 1
        scale = max(1e-6, float(target) / float(w))
        arr[:, :2] *= scale
        arr[:, :2] += rng.normal(0.0, 0.025 * target / math.sqrt(n + 1.0), (n, 2))
    else:
        arr = np.zeros((n, 3), dtype=float)
        rad = max(0.5, 0.45 * target)
        arr[:, 0] = rng.uniform(-rad, rad, n)
        arr[:, 1] = rng.uniform(-rad, rad, n)
    mask = rng.random(n) < 0.45
    if np.any(mask):
        k = int(np.sum(mask))
        arr[mask, 2] = rng.choice(
            [0.0, math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0],
            size=k,
        )
        arr[mask, 2] += rng.normal(0.0, 0.03, k)
    rest = ~mask
    if np.any(rest):
        arr[rest, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0, int(np.sum(rest)))
    return wrap_angles(center_layout(arr))


def collect_block_specs(n, layouts, limit=36):
    specs = []
    for source_name, source in (("c", layouts), ("x", EXTRA_BLOCKS)):
        for key, val in source.items():
            try:
                m = int(key)
            except Exception:
                continue
            if m < 1 or m >= n or not isinstance(val, list):
                continue
            try:
                arr = np.asarray(val, dtype=float)
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or not np.all(np.isfinite(arr)):
                continue
            arr = center_layout(wrap_angles(arr))
            s = layout_side(arr)
            if s <= 1e-9:
                continue
            specs.append((m, arr, s, source_name + str(key)))
    for m in range(1, min(40, n)):
        arr = grid_layout(m)
        s = layout_side(arr)
        specs.append((m, arr, s, "g" + str(m)))
    best = {}
    for item in specs:
        m = item[0]
        if m not in best or item[2] < best[m][2] - 1e-9:
            best[m] = item
    specs = list(best.values())
    specs.sort(key=lambda it: (-(it[0] / max(it[2] * it[2], 1e-9)), -it[0]))
    if len(specs) > limit:
        top = specs[:limit]
        ids = set(it[3] for it in top)
        extra = sorted(specs, key=lambda it: -it[0])[:min(10, len(specs))]
        for it in extra:
            if it[3] not in ids:
                top.append(it)
                ids.add(it[3])
        specs = top
    return [{"m": m, "arr": arr, "side": s, "id": sid} for m, arr, s, sid in specs]


def place_items(items, s_container):
    out = []
    for sp, corner in items:
        s = sp["side"]
        if corner == 0:
            x0, y0 = 0.0, 0.0
        elif corner == 1:
            x0, y0 = s_container - s, 0.0
        elif corner == 2:
            x0, y0 = 0.0, s_container - s
        else:
            x0, y0 = s_container - s, s_container - s
        out.append((sp, corner, float(x0), float(y0), float(x0 + s), float(y0 + s)))
    return out


def free_cells_for(k, placed, need=None, collect=False):
    count = 0
    free = []
    for i in range(k):
        cx0, cx1 = float(i), float(i + 1)
        for j in range(k):
            cy0, cy1 = float(j), float(j + 1)
            blocked = False
            for _, _, x0, y0, x1, y1 in placed:
                if x0 < cx1 - 1e-12 and x1 > cx0 + 1e-12 and y0 < cy1 - 1e-12 and y1 > cy0 + 1e-12:
                    blocked = True
                    break
            if not blocked:
                count += 1
                if collect:
                    free.append((i, j))
                if need is not None and count >= need and not collect:
                    return count, free
    return count, free


def pack_set_s(n, items, max_k=None):
    if not items:
        return None
    sum_m = sum(sp["m"] for sp, corner in items)
    gap = n - sum_m
    if gap < 0:
        return None
    max_s = max(sp["side"] for sp, corner in items)
    base_k = int(math.ceil(math.sqrt(max(1, n)))) + 8
    if max_k is None:
        max_k = max(base_k, int(math.ceil(max_s)) + 2)
    for k in range(0, max_k + 1):
        s_container = max(float(k), max_s)
        placed = place_items(items, s_container)
        ok = True
        for a in range(len(placed)):
            _, _, ax0, ay0, ax1, ay1 = placed[a]
            for b in range(a + 1, len(placed)):
                _, _, bx0, by0, bx1, by1 = placed[b]
                if min(ax1, bx1) - max(ax0, bx0) > 1e-9 and min(ay1, by1) - max(ay0, by0) > 1e-9:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if gap == 0:
            return s_container, k, placed
        count, _ = free_cells_for(k, placed, need=gap, collect=False)
        if count >= gap:
            return s_container, k, placed
    return None


def build_mosaic(n, items, rng=None):
    res = pack_set_s(n, items)
    if res is None:
        return None
    s_container, k, placed = res
    sum_m = sum(sp["m"] for sp, corner in items)
    gap = n - sum_m
    if gap < 0:
        return None
    free = []
    if gap > 0:
        _, free = free_cells_for(k, placed, collect=True)
        if len(free) < gap:
            return None
        cx = cy = 0.5 * k
        free.sort(key=lambda ij: ((ij[0] + 0.5 - cx) ** 2 + (ij[1] + 0.5 - cy) ** 2))
        free = free[:gap]
    parts = []
    for sp, corner, x0, y0, x1, y1 in placed:
        arr = np.asarray(sp["arr"], dtype=float).copy()
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x0 - minx
        arr[:, 1] += y0 - miny
        parts.append(arr)
    if gap > 0:
        grid = np.array([[i + 0.5, j + 0.5, 0.0] for i, j in free], dtype=float)
        parts.append(grid)
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n:
        return None
    return wrap_angles(center_layout(arr))


def mosaic_candidates(n, layouts, rng, deadline, max_candidates=20, beam=6):
    specs = collect_block_specs(n, layouts, limit=32)
    if not specs:
        return []
    corners = [0, 1, 2, 3]
    states = [((), 0)]
    results = []
    built = set()
    cache = {}
    for layer in range(4):
        if time.time() > deadline:
            break
        new_states = list(states)
        for items, sum_m in states:
            used = set(sp["id"] for sp, _ in items)
            for sp in specs:
                if sp["id"] in used:
                    continue
                nm = sum_m + sp["m"]
                if nm > n:
                    continue
                new_states.append((items + ((sp, corners[layer]),), nm))
        seen = set()
        evals = []
        for items, sum_m in new_states:
            key = tuple((sp["id"], c) for sp, c in items)
            if key in seen:
                continue
            seen.add(key)
            if key in cache:
                s_val = cache[key]
            else:
                if not items:
                    s_val = float(math.ceil(math.sqrt(n)))
                else:
                    res = pack_set_s(n, items)
                    s_val = float(res[0]) if res is not None else float("inf")
                cache[key] = s_val
            if s_val < float("inf"):
                evals.append((s_val, -float(sum_m), items, sum_m))
        if not evals:
            break
        evals.sort(key=lambda t: (t[0], t[1]))
        for s_val, neg, items, sum_m in evals[:6]:
            if not items:
                continue
            key = tuple((sp["id"], c) for sp, c in items)
            if key in built:
                continue
            built.add(key)
            arr = build_mosaic(n, items, rng)
            if arr is not None and len(arr) == n and np.all(np.isfinite(arr)):
                results.append(arr)
        states = [(items, sum_m) for s_val, neg, items, sum_m in evals[:beam]]
        if time.time() > deadline:
            break
    uniq = []
    seen_sides = []
    for arr in sorted(results, key=layout_side):
        side = layout_side(arr)
        if all(abs(side - s) > 1e-8 for s in seen_sides):
            seen_sides.append(side)
            uniq.append(arr)
            if len(uniq) >= max_candidates:
                break
    return uniq


def quick_valid(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if not is_overlap_free(arr):
        return None
    return arr


def certify_candidate(n, cand):
    arr = quick_valid(n, cand)
    if arr is None:
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return center_layout(arr), float(er.side_length), er


def improve_local(n, layout, side, rng, deadline, layouts=None, seeds=None):
    if n <= 1:
        return center_layout(np.asarray(layout, dtype=float)), float(side)
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    seed_pool = []
    if seeds:
        for s in seeds:
            try:
                arr = center_layout(np.asarray(s, dtype=float))
            except Exception:
                continue
            if len(arr) == n and np.all(np.isfinite(arr)):
                seed_pool.append(arr)
        seed_pool.sort(key=layout_side)
        seed_pool = seed_pool[:8]

    def attempt(cand):
        nonlocal best_layout, best_side
        try:
            cand = center_layout(np.asarray(cand, dtype=float))
        except Exception:
            return False
        if len(cand) != n or not np.all(np.isfinite(cand)):
            return False
        if layout_side(cand) >= best_side - 1e-12 or not is_overlap_free(cand):
            return False
        try:
            er = evaluate_layout(n, cand.tolist())
        except Exception:
            return False
        if not er.valid or float(er.side_length) >= best_side - 1e-12:
            return False
        best_layout, best_side = cand, float(er.side_length)
        return True

    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    try:
        rot = best_global_rotation(best_layout, coarse=96, fine=30)
        if attempt(rot):
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
    except Exception:
        pass

    if n <= 200 and time_left() > 2.0:
        try:
            for frac in (0.006, 0.015):
                if time_left() < 1.8:
                    break
                cand = vacancy_reinsert(best_layout, best_side * (1.0 - frac), n, rng, iters=100)
                if cand is not None and attempt(cand[0]):
                    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
                    break
        except Exception:
            pass

    if n >= 4 and time_left() > 1.9:
        try:
            for frac in (0.004, 0.012):
                if time_left() < 1.6:
                    break
                cand = cluster_move(best_layout, best_side * (1.0 - frac), n, rng, iters=130)
                if cand is not None and attempt(cand[0]):
                    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
                    break
        except Exception:
            pass

    kk = math.isqrt(n)
    if kk * kk == n - 1 and n >= 5 and time_left() > 1.8:
        try:
            base = grid_layout(n - 1)
            specs = [
                (0.0, 0.0, math.pi / 4.0),
                (0.35, 0.35, -math.pi / 4.0),
                (-0.35, 0.35, math.pi / 4.0),
            ]
            for dx, dy, th in specs:
                if time_left() < 1.4:
                    break
                arr = center_layout(wrap_angles(np.vstack([base, [dx, dy, th]])))
                f2, s2 = neighbor_pairs(arr, radius=3.2, max_pairs=60000)
                if len(f2) == 0:
                    continue
                out, sd, ov = direct_relax(arr, n, f2, s2, penalty=170.0, maxiter=130)
                if ov <= 1e-8 and attempt(out):
                    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
                    break
                goal = best_side * (1.0 - 0.006)
                rel, _ = relax_energy(out, goal, n, f2, s2, maxiter=100)
                cand = pbd_repair(rel, goal, n, f2, s2, rng, iters=120)
                if cand is not None and attempt(cand[0]):
                    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
                    break
        except Exception:
            pass

    base_sigma = 0.003 + 0.012 / math.sqrt(n)
    delta, fails, it = 0.003, 0, 0
    boost = 1.0
    while time.time() < deadline and time_left() > 0.6 and it < 400:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False
        move = int(rng.integers(0, 100))
        sig = base_sigma * boost
        asig = 0.006 + 0.012 * math.sqrt(max(0.0, boost - 1.0))
        if asig > 0.06:
            asig = 0.06
        try:
            if move < 20:
                start = perturb_layout(best_layout, rng, sig, asig, rotate_prob=0.03)
                cand = pbd_repair(start, target, n, first, second, rng, iters=150)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 40:
                start = perturb_layout(best_layout, rng, 0.6 * sig, 0.6 * asig)
                out, s, ov = direct_relax(start, n, first, second, penalty=110.0, maxiter=110)
                if ov <= 1e-8:
                    improved = attempt(out)
                    if not improved and s < best_side - 1e-9 and time_left() > 0.9:
                        cand = pbd_repair(out, min(s, target), n, first, second, rng, iters=120)
                        if cand is not None:
                            improved = attempt(cand[0])
            elif move < 58:
                start = perturb_layout(
                    best_layout, rng,
                    sig * (1.0 + rng.random()),
                    asig * (1.0 + rng.random()),
                    rotate_prob=0.05,
                )
                rel, _ = relax_energy(start, target, n, first, second, maxiter=110)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=130)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 66:
                cand = compression_move(best_layout, target, n, rng, iters=130)
                if cand is not None:
                    improved = attempt(cand)
            elif move < 74:
                start = perturb_layout(best_layout, rng, 0.5 * sig, 0.5 * asig)
                rel, _ = relax_energy(start, target, n, first, second, maxiter=120)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=130)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 82:
                cand = vacancy_reinsert(best_layout, target, n, rng, iters=120)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 92:
                cand = cluster_move(best_layout, target, n, rng, iters=140)
                if cand is not None:
                    improved = attempt(cand[0])
            elif move < 96:
                start = rotate_layout(best_layout, float(rng.normal(0.0, 0.03 * boost)))
                rel, _ = relax_energy(start, target, n, first, second, maxiter=100)
                cand = pbd_repair(rel, target, n, first, second, rng, iters=120)
                if cand is not None:
                    improved = attempt(cand[0])
            else:
                if rng.random() < 0.50:
                    cand = grow_by_vacancy(
                        n, layouts or {}, 1, target, rng,
                        iters=90, max_candidates=90,
                    )
                    if cand is not None:
                        improved = attempt(cand[0])
                else:
                    if seed_pool and rng.random() < 0.65:
                        start = seed_pool[int(rng.integers(0, len(seed_pool)))].copy()
                    else:
                        start = random_start_layout(n, max(target, best_side * 0.995), rng)
                    f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS)
                    if n <= 520 and time_left() > 0.8:
                        rel, _ = relax_energy(start, target, n, f2, s2, maxiter=70)
                        start = rel
                    cand = pbd_repair(start, target, n, f2, s2, rng, iters=100)
                    if cand is not None:
                        improved = attempt(cand[0])
        except Exception:
            improved = False
        if improved:
            fails, delta, boost = 0, min(0.05, delta * 1.5), 1.0
            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
        else:
            fails += 1
            delta *= 0.72
            if delta < 2e-6:
                delta = 0.003
            boost = min(5.0, boost * 1.1)
            if fails > 100:
                if time_left() > 0.8 and seed_pool:
                    try:
                        start = seed_pool[int(rng.integers(0, len(seed_pool)))].copy()
                        f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS)
                        cand = pbd_repair(start, best_side * (1.0 - 0.004), n, f2, s2, rng, iters=90)
                        if cand is not None:
                            attempt(cand[0])
                            first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS)
                    except Exception:
                        pass
                fails = 0
                delta = 0.012
                boost = 1.0
    return best_layout, best_side


def search_large(n, best_layout, best_side, seeds, rng, deadline, layouts):
    best_layout = center_layout(np.asarray(best_layout, dtype=float)).copy()
    best_side = float(best_side)
    current_layout = best_layout.copy()
    current_side = best_side
    first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
    seed_pool = []
    for s in (seeds or []):
        try:
            arr = center_layout(np.asarray(s, dtype=float))
        except Exception:
            continue
        if len(arr) == n and np.all(np.isfinite(arr)):
            seed_pool.append(arr)
    seed_pool.sort(key=layout_side)
    seed_pool = seed_pool[:10]

    delta = 0.004
    fails = 0
    it = 0
    while time_left() > 0.58 and time.time() < deadline and it < 320:
        it += 1
        if best_side < current_side - 1e-9 or fails > 14:
            current_layout = best_layout.copy()
            current_side = best_side
            first, second = neighbor_pairs(current_layout, radius=OPT_RADIUS, max_pairs=40000)
        target = current_side * (1.0 - delta)
        if target < 1e-9:
            break
        move = int(rng.integers(0, 100))
        cand_arr = None
        try:
            if move < 28:
                out = pbd_repair(
                    current_layout, target, n, first, second, rng,
                    iters=130 if n < 500 else 75,
                )
                if out is not None:
                    cand_arr = out[0]
            elif move < 42:
                if n <= 850:
                    out, sd, ov = direct_relax(
                        current_layout, n, first, second,
                        penalty=115.0, maxiter=95,
                    )
                    if ov <= 1e-8:
                        cand_arr = out
            elif move < 58:
                sigma = 0.003 + 0.012 / math.sqrt(n + 1.0)
                start = perturb_layout(
                    current_layout, rng,
                    sigma * (1.0 + rng.random()),
                    0.018 + 0.045 * rng.random(),
                    rotate_prob=0.04,
                )
                if n <= 620:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=70)
                    start = rel
                out = pbd_repair(
                    start, target, n, first, second, rng,
                    iters=110 if n < 500 else 65,
                )
                if out is not None:
                    cand_arr = out[0]
            elif move < 72:
                if seed_pool and rng.random() < 0.55:
                    start = seed_pool[int(rng.integers(0, len(seed_pool)))].copy()
                else:
                    start = random_start_layout(n, target * 1.03, rng)
                f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS, max_pairs=40000)
                if n <= 620 and time_left() > 0.8:
                    rel, _ = relax_energy(start, target, n, f2, s2, maxiter=65)
                    start = rel
                    f2, s2 = neighbor_pairs(start, radius=OPT_RADIUS, max_pairs=40000)
                out = pbd_repair(
                    start, target, n, f2, s2, rng,
                    iters=110 if n < 500 else 65,
                )
                if out is not None:
                    cand_arr = out[0]
            elif move < 82:
                if n <= 1000:
                    out = vacancy_reinsert(
                        current_layout, target, n, rng,
                        iters=75, max_candidates=72,
                    )
                    if out is not None:
                        cand_arr = out[0]
            elif move < 92:
                if n <= 1300:
                    out = cluster_move(current_layout, target, n, rng, iters=85)
                    if out is not None:
                        cand_arr = out[0]
            else:
                ang = float(rng.normal(0.0, 0.025))
                start = rotate_layout(current_layout, ang)
                if n <= 620:
                    rel, _ = relax_energy(start, target, n, first, second, maxiter=65)
                    start = rel
                out = pbd_repair(
                    start, target, n, first, second, rng,
                    iters=90 if n < 500 else 55,
                )
                if out is not None:
                    cand_arr = out[0]
        except Exception:
            cand_arr = None

        if cand_arr is not None:
            arr = quick_valid(n, cand_arr)
            if arr is not None:
                sd = layout_side(arr)
                if sd < best_side - 1e-9:
                    res = certify_candidate(n, arr)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side = res[0], res[1]
                        current_layout, current_side = best_layout.copy(), best_side
                        first, second = neighbor_pairs(best_layout, radius=OPT_RADIUS, max_pairs=40000)
                        fails = 0
                        delta = min(0.05, delta * 1.55)
                        continue
                if sd <= current_side * (1.003) and sd < best_side * 1.04:
                    current_layout, current_side = arr, sd
                    first, second = neighbor_pairs(current_layout, radius=OPT_RADIUS, max_pairs=40000)
                else:
                    fails += 1
                    delta *= 0.82
            else:
                fails += 1
                delta *= 0.80
        else:
            fails += 1
            delta *= 0.80
        if delta < 2e-6:
            delta = 0.004
        if fails > 65:
            current_layout = best_layout.copy()
            current_side = best_side
            first, second = neighbor_pairs(current_layout, radius=OPT_RADIUS, max_pairs=40000)
            fails = 0
            delta = 0.003 + 0.012 * float(rng.random())
            if time_left() < 0.9:
                break
    return best_layout, best_side


def load_inputs():
    puzzles = []
    try:
        loaded_puzzles = json.loads((ROOT / "puzzles.json").read_text())
        if isinstance(loaded_puzzles, list):
            puzzles = loaded_puzzles
    except Exception:
        puzzles = []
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
    return puzzles, cached


def write_output(key, layout, cached, n):
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
            raise ValueError("bad layout")
        er = evaluate_layout(n, arr.tolist())
        valid_new = bool(getattr(er, "valid", False))
        new_side = float(er.side_length) if valid_new else layout_side(arr)
    except Exception:
        arr = center_layout(grid_layout(n))
        valid_new = False
        new_side = layout_side(arr)

    merged = dict(cached)
    old = merged.get(key)
    old_ok = False
    old_side = float("inf")
    if old is not None:
        try:
            old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
            if len(old_arr) == n and np.all(np.isfinite(old_arr)):
                er_old = evaluate_layout(n, old_arr.tolist())
                old_ok = bool(getattr(er_old, "valid", False))
                if old_ok:
                    old_side = float(er_old.side_length)
        except Exception:
            old_ok = False
    if valid_new and (not old_ok or new_side <= old_side + 1e-9):
        merged[key] = arr.tolist()
    elif key not in merged:
        if not valid_new:
            arr = center_layout(grid_layout(n))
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
    out[key] = merged.get(key, arr.tolist())
    try:
        RESULT.write_text(json.dumps(out))
    except Exception:
        pass


def main():
    puzzles, cached = load_inputs()
    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None
    layouts = {kk: val for kk, val in cached.items() if isinstance(val, list)}
    rng = np.random.default_rng()

    if requested is None:
        out = {}
        merged = dict(cached)
        keys = puzzles if puzzles else sorted(layouts.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
        for n in keys:
            key = str(n)
            arr = None
            if key in layouts:
                res = certify_candidate(int(n), layouts[key])
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(int(n)))
            out[key] = arr.tolist()
            if key not in merged:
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

    best_layout = None
    best_side = float("inf")
    if key in layouts:
        res = certify_candidate(n, layouts[key])
        if res is not None:
            best_layout, best_side, _ = res

    if best_layout is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            best_layout, best_side, _ = res
        else:
            best_layout, best_side = g, layout_side(g)

    if n <= 1:
        if best_layout is None or len(best_layout) != n:
            best_layout = center_layout(grid_layout(n))
        write_output(key, best_layout, cached, n)
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, _ = res
        write_output(key, best_layout, cached, n)
        return

    deadline = START_TIME + TIME_LIMIT - 0.70

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, _ = res
    except Exception:
        pass

    seeds = []
    if n >= 5 and n <= 420 and time_left() > 4.0:
        try:
            mosaic_deadline = min(deadline, time.time() + (1.30 if n <= 220 else 0.90))
            seeds.extend(
                mosaic_candidates(
                    n, layouts, rng, mosaic_deadline,
                    max_candidates=22 if n <= 220 else 14,
                    beam=6 if n <= 220 else 5,
                )
            )
        except Exception:
            pass

    if n >= 2 and n <= 900 and time_left() > 3.0:
        try:
            seeds.extend(
                build_growth_seeds(
                    n, layouts, rng, deadline, best_side * 0.998,
                    budget=5 if n <= 220 else 3,
                )
            )
        except Exception:
            pass

    if n >= 5 and time_left() > 2.8:
        try:
            seeds.extend(build_central_seeds(n, layouts))
        except Exception:
            pass

    if n >= 6 and time_left() > 2.6:
        try:
            seeds.extend(build_composition_seeds(n, layouts, rng, deadline))
        except Exception:
            pass

    if n >= 6 and time_left() > 2.6:
        try:
            seeds.extend(
                build_block_seeds(
                    n, layouts, rng, deadline,
                    budget=3 if n <= 200 else 2,
                )
            )
        except Exception:
            pass

    if n >= 10 and time_left() > 2.2:
        try:
            seeds.extend(
                build_center_block_seeds(
                    n, layouts, rng, deadline, best_side * 0.998,
                    budget=6 if n <= 220 else 3,
                )
            )
        except Exception:
            pass

    clean = []
    for s in seeds:
        try:
            arr = np.asarray(s, dtype=float)
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n and np.all(np.isfinite(arr)):
            clean.append(center_layout(arr))
    clean.sort(key=layout_side)
    seeds = clean[:36]

    for idx, seed in enumerate(seeds[:42]):
        if time_left() < 1.1:
            break
        if layout_side(seed) >= best_side - 1e-9:
            continue
        if idx < 4:
            try:
                rot = best_global_rotation(seed, coarse=56, fine=16)
                if layout_side(rot) < layout_side(seed):
                    seed = rot
            except Exception:
                pass
        res = certify_candidate(n, seed)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side, _ = res

    start_layout, start_side = best_layout, best_side
    if seeds and time_left() > 2.1:
        seed = seeds[0]
        s_seed = layout_side(seed)
        if s_seed < best_side * 0.998 or (s_seed < best_side * 1.05 and rng.random() < 0.35):
            res = certify_candidate(n, seed)
            if res is not None:
                if res[1] < best_side - 1e-12:
                    best_layout, best_side, _ = res
                    start_layout, start_side = best_layout, best_side
                else:
                    start_layout, start_side = res[0], res[1]

    if n <= LOCAL_N_MAX and time_left() > 1.0:
        if time_left() > 1.3:
            try:
                sl, ss = improve_local(
                    n, start_layout, start_side, rng, deadline, layouts, seeds
                )
                if ss < best_side - 1e-12:
                    res = certify_candidate(n, sl)
                    if res is not None and res[1] < best_side - 1e-12:
                        best_layout, best_side, _ = res
            except Exception:
                pass
    elif n > LOCAL_N_MAX and time_left() > 1.0:
        try:
            sl, ss = search_large(n, best_layout, best_side, seeds, rng, deadline, layouts)
            if ss < best_side - 1e-12:
                res = certify_candidate(n, sl)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side, _ = res
        except Exception:
            pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    try:
        if time_left() > 0.42:
            rot = best_global_rotation(final, coarse=150, fine=52)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    final = center_layout(res[0])
                    best_side = res[1]
    except Exception:
        pass

    ok = False
    try:
        er = evaluate_layout(n, final.tolist())
        ok = bool(getattr(er, "valid", False))
    except Exception:
        ok = False
    if not ok:
        if best_layout is not None and len(best_layout) == n:
            try:
                er = evaluate_layout(n, np.asarray(best_layout, dtype=float).tolist())
                if bool(getattr(er, "valid", False)):
                    final = center_layout(np.asarray(best_layout, dtype=float))
                else:
                    final = center_layout(grid_layout(n))
            except Exception:
                final = center_layout(grid_layout(n))
        else:
            final = center_layout(grid_layout(n))

    write_output(key, final, cached, n)


if __name__ == "__main__":
    main()
