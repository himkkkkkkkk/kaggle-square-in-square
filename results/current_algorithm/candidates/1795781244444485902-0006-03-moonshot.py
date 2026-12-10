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
HERE = Path(__file__).resolve().parent
INC = HERE / "incumbents.json"
RES = HERE / "result.json"

# Leave a safety margin under the harness's hard 10s budget.
TIME_LIMIT = 8.3
START_TIME = time.time()
_ALL_INC = {}


def remaining():
    return TIME_LIMIT - (time.time() - START_TIME)


# ------------------------------------------------------------------
# Basic geometry
# ------------------------------------------------------------------

def _ext(theta):
    return 0.5 * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))


def _bounds(a):
    h = _ext(a[:, 2])
    return (float(np.min(a[:, 0] - h)), float(np.max(a[:, 0] + h)),
            float(np.min(a[:, 1] - h)), float(np.max(a[:, 1] + h)))


def side_of(a):
    if len(a) == 0:
        return 0.0
    x0, x1, y0, y1 = _bounds(a)
    return float(max(x1 - x0, y1 - y0))


def center(a):
    a = np.asarray(a, dtype=float).copy()
    if len(a) == 0:
        return a
    x0, x1, y0, y1 = _bounds(a)
    a[:, 0] -= 0.5 * (x0 + x1)
    a[:, 1] -= 0.5 * (y0 + y1)
    return a


def wrap_angles(a):
    a = np.asarray(a, dtype=float).copy()
    if len(a):
        a[:, 2] = (a[:, 2] + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
    return a


def _rotated_side(a, ang):
    c, s = math.cos(ang), math.sin(ang)
    xr = c * a[:, 0] - s * a[:, 1]
    yr = s * a[:, 0] + c * a[:, 1]
    th = a[:, 2] + ang
    h = _ext(th)
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def rotate_into(a, ang):
    if len(a) == 0 or abs(ang) <= 1e-15:
        return center(a)
    a = np.asarray(a, dtype=float).copy()
    c, s = math.cos(ang), math.sin(ang)
    x, y = a[:, 0].copy(), a[:, 1].copy()
    a[:, 0] = c * x - s * y
    a[:, 1] = s * x + c * y
    a[:, 2] += ang
    return center(wrap_angles(a))


def global_rotation_opt(a, coarse=64, fine=16):
    a = center(np.asarray(a, dtype=float))
    if len(a) <= 1:
        return a
    cn = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cn, endpoint=False)
    sides = np.array([_rotated_side(a, float(t)) for t in angles])
    order = np.argsort(sides)
    best_ang = float(angles[int(order[0])])
    best_sd = float(sides[int(order[0])])
    step = math.pi / (2.0 * cn)
    for idx in order[:6]:
        a0 = float(angles[int(idx)])
        try:
            r = minimize_scalar(
                lambda t: _rotated_side(a, float(t)),
                bounds=(a0 - step, a0 + step),
                method="bounded",
                options={"xatol": 1e-13, "maxiter": 40},
            )
            ar, sr = float(r.x), float(r.fun)
            if sr < best_sd - 1e-13:
                best_sd, best_ang = sr, ar
        except Exception:
            pass
    for t in np.linspace(best_ang - step, best_ang + step,
                         max(4, int(fine)), endpoint=True):
        sd = _rotated_side(a, float(t))
        if sd < best_sd - 1e-13:
            best_sd, best_ang = sd, float(t)
    return rotate_into(a, best_ang)


# ------------------------------------------------------------------
# OBB overlap test
# ------------------------------------------------------------------

def _pair_min_sep(xi, yi, ci, si, xj, yj, cj, sj):
    dui = np.stack((ci, si), axis=-1)
    dvi = np.stack((-si, ci), axis=-1)
    duj = np.stack((cj, sj), axis=-1)
    dvj = np.stack((-sj, cj), axis=-1)
    axes = np.stack((dui, dvi, duj, dvj), axis=-2)
    delta = np.stack((xi - xj, yi - yj), axis=-1)
    dot = np.sum(axes * delta[..., None, :], axis=-1)
    hi = 0.5 * (np.abs(np.sum(dui[..., None, :] * axes, axis=-1))
                + np.abs(np.sum(dvi[..., None, :] * axes, axis=-1)))
    hj = 0.5 * (np.abs(np.sum(duj[..., None, :] * axes, axis=-1))
                + np.abs(np.sum(dvj[..., None, :] * axes, axis=-1)))
    sep = hi + hj - np.abs(dot)
    return np.min(sep, axis=-1)


def _search_pairs(a, radius=2.8, cap=80000):
    n = len(a)
    if n <= 30:
        return np.triu_indices(n, 1)
    try:
        tree = cKDTree(np.ascontiguousarray(a[:, :2]))
        p = tree.query_pairs(r=radius, output_type="ndarray")
    except Exception:
        return np.array([], int), np.array([], int)
    if p is None or len(p) == 0:
        return np.array([], int), np.array([], int)
    p = np.asarray(p, dtype=int).reshape(-1, 2)
    if len(p) > cap:
        d = a[p[:, 0], :2] - a[p[:, 1], :2]
        dd = np.sum(d * d, axis=1)
        p = p[np.argsort(dd)[:cap]]
    return np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1])


def max_penetration(a, first=None, second=None):
    a = np.asarray(a, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    if first is None:
        first, second = _search_pairs(a)
    if len(first) == 0:
        return -1.0
    th = a[:, 2]
    sep = _pair_min_sep(a[first, 0], a[first, 1],
                        np.cos(th[first]), np.sin(th[first]),
                        a[second, 0], a[second, 1],
                        np.cos(th[second]), np.sin(th[second]))
    return float(np.max(sep))


def is_free(a, tol=1e-7):
    return max_penetration(a) <= tol


# ------------------------------------------------------------------
# Differentiable energies
# ------------------------------------------------------------------

def _pair_terms(x, y, c, s, first, second):
    ci, si = c[first], s[first]
    cj, sj = c[second], s[second]
    ui = np.stack((ci, si), axis=1)
    vi = np.stack((-si, ci), axis=1)
    uj = np.stack((cj, sj), axis=1)
    vj = np.stack((-sj, cj), axis=1)
    axes = np.stack((ui, vi, uj, vj), axis=1)
    delta = np.stack((x[first] - x[second], y[first] - y[second]), axis=1)
    dot_d = np.sum(axes * delta[:, None, :], axis=2)
    dui = np.sum(axes * ui[:, None, :], axis=2)
    dvi = np.sum(axes * vi[:, None, :], axis=2)
    duj = np.sum(axes * uj[:, None, :], axis=2)
    dvj = np.sum(axes * vj[:, None, :], axis=2)
    hi = 0.5 * (np.abs(dui) + np.abs(dvi))
    hj = 0.5 * (np.abs(duj) + np.abs(dvj))
    sep = hi + hj - np.abs(dot_d)
    return axes, delta, dui, dvi, duj, dvj, hi, hj, dot_d, sep


def _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, penalty, energy):
    axes, delta, dui, dvi, duj, dvj, hi, hj, dot_d, sep = _pair_terms(
        x, y, c, s, first, second)
    e = np.maximum(np.min(sep, axis=1), 0.0)
    energy += penalty * float(np.sum(e * e))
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
        ii = idx[owner_i]
        kk = k[owner_i]
        cf = coeff[owner_i]
        ss = sg[owner_i]
        dd = d[owner_i]
        duj_i, dvj_i = duj_s[owner_i], dvj_s[owner_i]
        c_i, s_i = c[first[ii]], s[first[ii]]
        c_j, s_j = c[second[ii]], s[second[ii]]
        apx = np.where(kk == 0, -s_i, -c_i)
        apy = np.where(kk == 0, c_i, -s_i)
        h_a = 0.5 * (np.sign(duj_i) * (apx * c_j + apy * s_j)
                     + np.sign(dvj_i) * (apx * (-s_j) + apy * c_j))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, first[ii], cf * (h_a - ss * ap_d))
        np.add.at(gth, second[ii], cf * 0.5 * (np.sign(duj_i) * dvj_i - np.sign(dvj_i) * duj_i))
    owner_j = ~owner_i
    if np.any(owner_j):
        jj = idx[owner_j]
        kk = k[owner_j]
        cf = coeff[owner_j]
        ss = sg[owner_j]
        dd = d[owner_j]
        du_i, dv_i = du[owner_j], dv[owner_j]
        c_j, s_j = c[second[jj]], s[second[jj]]
        c_i, s_i = c[first[jj]], s[first[jj]]
        apx = np.where(kk == 2, -s_j, -c_j)
        apy = np.where(kk == 2, c_j, -s_j)
        h_i = 0.5 * (np.sign(du_i) * (apx * c_i + apy * s_i)
                     + np.sign(dv_i) * (apx * (-s_i) + apy * c_i))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(gth, first[jj], cf * 0.5 * (np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
    return energy


def energy_grad(flat, n, first, second, half_side, pen):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    hp = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    bxp = np.maximum(np.abs(x) + h - half_side, 0.0)
    byp = np.maximum(np.abs(y) + h - half_side, 0.0)
    E = float(np.sum(bxp * bxp) + np.sum(byp * byp))
    gx = 2.0 * bxp * np.sign(x)
    gy = 2.0 * byp * np.sign(y)
    gth = 2.0 * (bxp + byp) * hp
    if len(first):
        E = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, float(pen), E)
    g = np.empty(3 * n)
    g[0::3] = gx
    g[1::3] = gy
    g[2::3] = gth
    return E, g


def direct_energy_grad(flat, n, first, second, pen):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    hp = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    xmin, xmax = x - h, x + h
    ymin, ymax = y - h, y + h
    ixmin, ixmax = int(np.argmin(xmin)), int(np.argmax(xmax))
    iymin, iymax = int(np.argmin(ymin)), int(np.argmax(ymax))
    wx = float(xmax[ixmax] - xmin[ixmin])
    wy = float(ymax[iymax] - ymin[iymin])
    gx = np.zeros(n)
    gy = np.zeros(n)
    gth = np.zeros(n)
    if wx >= wy:
        side = wx
        coeff = 2.0 * wx
        gx[ixmax] += coeff
        gx[ixmin] -= coeff
        gth[ixmax] += coeff * hp[ixmax]
        gth[ixmin] += coeff * hp[ixmin]
    else:
        side = wy
        coeff = 2.0 * wy
        gy[iymax] += coeff
        gy[iymin] -= coeff
        gth[iymax] += coeff * hp[iymax]
        gth[iymin] += coeff * hp[iymin]
    E = side * side
    if len(first):
        E = _add_overlap_grad(gx, gy, gth, x, y, c, s, first, second, float(pen), E)
    g = np.empty(3 * n)
    g[0::3] = gx
    g[1::3] = gy
    g[2::3] = gth
    return E, g


def relax_box(seed, t, n, first, second, iters=80, pen=5.0):
    seed = center(np.asarray(seed, dtype=float))
    half = 0.5 * max(float(t), 1e-9)
    x0 = seed.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        r = minimize(
            energy_grad, x0,
            args=(n, first, second, half, float(pen)),
            method="L-BFGS-B", jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(iters), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 26, "maxcor": 20},
        )
        return center(np.asarray(r.x, dtype=float).reshape(n, 3))
    except Exception:
        return seed


def direct_min(seed, n, first, second, iters=90, pen=100.0):
    seed = center(np.asarray(seed, dtype=float))
    if n <= 1:
        return seed
    lim = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = seed.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -lim, lim)
    x0[1::3] = np.clip(x0[1::3], -lim, lim)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        r = minimize(
            direct_energy_grad, x0,
            args=(n, first, second, float(pen)),
            method="L-BFGS-B", jac=True,
            bounds=[(-lim, lim), (-lim, lim), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(iters), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 30, "maxcor": 20},
        )
        return center(wrap_angles(np.asarray(r.x, dtype=float).reshape(n, 3)))
    except Exception:
        return seed


# ------------------------------------------------------------------
# Position-based repair (PBD)
# ------------------------------------------------------------------

def pbd_repair(layout, target, n, first, second, rng, iters=100,
               damp=0.72, shake=0.003):
    if n <= 1 or target <= 1e-9:
        return None
    arr = center(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target)
    if half <= 0.0:
        return None
    pf, ps = _search_pairs(arr)
    tol = 1e-9
    prev_max = float("inf")
    stuck = 0
    for _ in range(iters):
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo = -half + h
        hi = half - h
        if np.any(lo > hi + 1e-12):
            return None
        arr[:, 0] = np.clip(arr[:, 0], lo, hi)
        arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(pf) == 0:
            break
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
            arr[:, 0], arr[:, 1], c, s, pf, ps)
        min_sep = np.min(sep, axis=1)
        cur_max = float(np.max(min_sep))
        if cur_max <= tol:
            break
        if cur_max > prev_max - 1e-7:
            stuck += 1
        else:
            stuck = 0
            prev_max = cur_max
        if stuck > 14 and rng is not None:
            arr[:, :2] += rng.normal(0.0, shake, (n, 2))
            arr[:, 2] += rng.normal(0.0, 0.018, n)
            stuck = 0
            prev_max = float("inf")
            continue
        active = min_sep > tol
        if not np.any(active):
            break
        idx = np.where(active)[0]
        k = np.argmin(sep[idx], axis=1)
        a = axes[idx, k]
        sign_s = np.where(np.sum(a * delta[idx], axis=1) >= 0.0, 1.0, -1.0)
        push = (0.5 * damp * min_sep[idx])[:, None] * sign_s[:, None] * a
        np.add.at(arr[:, 0], pf[idx], push[:, 0])
        np.add.at(arr[:, 1], pf[idx], push[:, 1])
        np.add.at(arr[:, 0], ps[idx], -push[:, 0])
        np.add.at(arr[:, 1], ps[idx], -push[:, 1])
    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lo = -half + h
    hi = half - h
    if np.any(lo > hi + 1e-12):
        return None
    arr[:, 0] = np.clip(arr[:, 0], lo, hi)
    arr[:, 1] = np.clip(arr[:, 1], lo, hi)
    if max_penetration(arr) <= 2e-8:
        arr = center(arr)
        sd = side_of(arr)
        if sd <= target + 1e-6:
            return arr, sd
    return None


# ------------------------------------------------------------------
# Constructive seed generators
# ------------------------------------------------------------------

def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3))
    w = math.isqrt(n - 1) + 1
    arr = np.array([[float(i % w) + 0.5, float(i // w) + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center(arr)


def perturb(layout, rng, pos_sigma, ang_sigma, rotate_prob=0.0):
    arr = center(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    arr[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    arr[:, 2] += rng.normal(0.0, ang_sigma, n)
    if rotate_prob > 0.0 and n:
        mask = rng.random(n) < rotate_prob
        if np.any(mask):
            arr[mask, 2] += rng.choice(
                [-np.pi / 2.0, -np.pi / 4.0, np.pi / 4.0, np.pi / 2.0],
                size=int(np.sum(mask)))
    return wrap_angles(center(arr))


def seed_rows(n, kind, rng, target):
    if n <= 0:
        return np.zeros((0, 3))
    if n == 1:
        return np.array([[0.0, 0.0, 0.0]])
    rows = max(1, int(round(math.sqrt(n))))
    rows = min(rows, n)
    base = n // rows
    rem = n % rows
    counts = [base] * rows
    for r in range(rem):
        counts[r] += 1
    target = max(float(target), 1.0)
    maxc = max(counts)
    sx = target / maxc
    sy = target / rows
    arr = np.zeros((n, 3))
    idx = 0
    for r, c in enumerate(counts):
        y = -0.5 * target + (r + 0.5) * sy
        for j in range(c):
            x = -0.5 * c * sx + (j + 0.5) * sx
            arr[idx, 0] = x
            arr[idx, 1] = y
            idx += 1
    if kind == 0:
        arr[:, 2] = 0.0
    elif kind == 1:
        arr[:, 2] = np.where(np.arange(n) % 2 == 0, np.pi / 4.0, 0.0)
    elif kind == 2:
        arr[:, 2] = rng.choice([0.0, 0.0, 0.0, np.pi / 4, -np.pi / 4], size=n)
        arr[:, 2] += rng.normal(0.0, 0.03, n)
    elif kind == 3:
        r2 = arr[:, 0] ** 2 + arr[:, 1] ** 2
        med = float(np.median(r2))
        arr[:, 2] = np.where(r2 < med * 0.7, np.pi / 4.0, 0.0)
    elif kind == 4:
        arr[:, 2] = np.where(np.arange(n) % 3 == 0, np.pi / 4.0, 0.0)
    else:
        arr[:, 2] = rng.normal(0.0, 0.15, n)
    arr[:, :2] += rng.normal(0.0, 0.01 * target, (n, 2))
    return wrap_angles(center(arr))


def seed_random(n, t, rng):
    if n <= 0:
        return np.zeros((0, 3))
    t = max(float(t), 1.0)
    half = 0.5 * t
    th = rng.choice([0.0, np.pi / 4, -np.pi / 4, np.pi / 2], size=n)
    th = th + rng.normal(0.0, 0.05, n)
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lo = -half + h
    hi = half - h
    bad = lo > hi
    if np.any(bad):
        mid = 0.5 * (lo[bad] + hi[bad])
        lo[bad] = mid
        hi[bad] = mid
    arr = np.zeros((n, 3))
    arr[:, 0] = rng.uniform(lo, hi)
    arr[:, 1] = rng.uniform(lo, hi)
    arr[:, 2] = th
    return wrap_angles(center(arr))


def seed_macro(n, t, rng):
    if n <= 4:
        return seed_rows(n, int(rng.integers(0, 2)), rng, t)
    options = [m for m in
               (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 16, 17, 20, 25)
               if 1 <= m < n]
    if options:
        m = int(rng.choice(options))
    else:
        m = max(1, n // 2)
    if n > 40 and rng.random() < 0.30:
        lo = max(1, n // 8)
        hi = max(2, n // 2)
        if hi > lo:
            m = int(rng.integers(lo, hi + 1))
    m = min(m, n - 1)
    blk = _ALL_INC.get(m)
    if blk is None or len(blk) != m:
        blk = grid_layout(m)
    blk = center(np.asarray(blk, dtype=float)).copy()

    L = max(float(t), math.sqrt(max(1.0, n)) * 1.01, side_of(blk) + 0.5)
    place = int(rng.integers(0, 5))
    for _ in range(6):
        b = blk.copy()
        x0, x1, y0, y1 = _bounds(b)
        if place == 1:
            b[:, 0] += (-L / 2.0) - x0
            b[:, 1] += (-L / 2.0) - y0
        elif place == 2:
            b[:, 0] += (L / 2.0) - x1
            b[:, 1] += (-L / 2.0) - y0
        elif place == 3:
            b[:, 0] += (-L / 2.0) - x0
            b[:, 1] += (L / 2.0) - y1
        elif place == 4:
            b[:, 0] += (L / 2.0) - x1
            b[:, 1] += (L / 2.0) - y1
        else:
            b[:, 0] += -0.5 * (x0 + x1)
            b[:, 1] += -0.5 * (y0 + y1)
        need = n - m
        if need <= 0:
            return center(b)
        bx0, bx1, by0, by1 = _bounds(b)
        xs = np.arange(-L / 2.0 + 0.5, L / 2.0 - 0.5 + 1e-9, 1.0)
        ys = np.arange(-L / 2.0 + 0.5, L / 2.0 - 0.5 + 1e-9, 1.0)
        avail = []
        for yy in ys:
            for xx in xs:
                if (bx0 - 0.6 <= xx <= bx1 + 0.6 and
                        by0 - 0.6 <= yy <= by1 + 0.6):
                    continue
                avail.append((float(xx), float(yy)))
        if len(avail) < need:
            place = (place + 1) % 5
            L *= 1.08
            continue
        order = list(range(len(avail)))
        rng.shuffle(order)
        take = [avail[k] for k in order[:need]]
        fill = np.array([[x, y, 0.0] for x, y in take], dtype=float)
        out = np.vstack([b, fill])
        return wrap_angles(center(out))
    return seed_rows(n, 0, rng, t)


def repack(best, rng):
    arr = center(np.asarray(best, dtype=float)).copy()
    n = len(arr)
    if n <= 4:
        return perturb(arr, rng, 0.015, 0.08)
    sx = -1.0 if rng.random() < 0.5 else 1.0
    sy = -1.0 if rng.random() < 0.5 else 1.0
    score = sx * arr[:, 0] + sy * arr[:, 1]
    frac = 0.05 + 0.30 * rng.random()
    kr = max(1, min(n - 1, int(round(n * frac))))
    idx = np.argsort(score)[-kr:]
    old = arr[idx].copy()
    keep = np.delete(arr, idx, axis=0)
    x0, x1, y0, y1 = _bounds(old)
    w = max(1.0, x1 - x0 + 0.6)
    h = max(1.0, y1 - y0 + 0.6)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    new = np.zeros((kr, 3))
    new[:, 0] = rng.uniform(cx - 0.65 * w, cx + 0.65 * w, kr)
    new[:, 1] = rng.uniform(cy - 0.65 * h, cy + 0.65 * h, kr)
    if rng.random() < 0.55:
        new[:, 2] = rng.choice([0.0, np.pi / 4, -np.pi / 4], size=kr)
        new[:, 2] += rng.normal(0.0, 0.06, kr)
    else:
        new[:, 2] = old[:, 2] + rng.normal(0.0, 0.18, kr)
    return wrap_angles(center(np.vstack([keep, new])))


# ------------------------------------------------------------------
# Certification
# ------------------------------------------------------------------

def certify(n, layout):
    try:
        arr = center(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if not is_free(arr):
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not er.valid:
        return None
    return arr, float(er.side_length), er


# ------------------------------------------------------------------
# Global search loop
# ------------------------------------------------------------------

def search_main(n, best, best_side, rng, deadline):
    lower = math.sqrt(n)
    pool = [best.copy()]
    fails = 0
    if n <= 200:
        miter, piter = 85, 110
    elif n <= 600:
        miter, piter = 55, 70
    elif n <= 1200:
        miter, piter = 40, 50
    else:
        miter, piter = 26, 34

    while time.time() < deadline and remaining() > 0.55:
        if rng.random() < 0.28 or fails > 18:
            gap = max(1e-4, best_side / lower - 1.0)
            extra = min(0.10, gap + 0.04)
            t = lower * (1.0 + rng.uniform(1e-4, max(1.2e-4, extra)))
        else:
            shrink = 10.0 ** rng.uniform(-4.5, -1.4)
            t = best_side * (1.0 - shrink)
        t = max(lower * 1.00002, t)
        t = min(t, best_side * 0.9995)
        if t <= 0:
            continue

        r = rng.random()
        if r < 0.30:
            src = pool[int(rng.integers(len(pool)))]
            scale = max(0.35, t / lower)
            seed = perturb(
                src, rng,
                (0.002 + 0.03 * rng.random()) * scale,
                0.02 + 0.10 * rng.random(),
                rotate_prob=(0.05 if rng.random() < 0.3 else 0.0),
            )
        elif r < 0.55:
            seed = seed_rows(n, int(rng.integers(0, 6)), rng, t * 1.005)
        elif r < 0.75:
            seed = seed_macro(n, t * 1.005, rng)
        elif r < 0.90:
            seed = seed_random(n, t * 1.005, rng)
        else:
            seed = repack(best, rng)

        if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
            continue

        f, s = _search_pairs(seed)
        rel = relax_box(seed, t, n, f, s, iters=miter, pen=5.0)

        cands = []
        rep = pbd_repair(rel, t, n, f, s, rng, iters=piter)
        if rep is not None:
            cands.append(rep[0])
        if remaining() > 1.0:
            out = direct_min(rel, n, f, s, iters=max(28, miter - 22))
            if out is not None:
                cands.append(out)

        improved = False
        for c in cands:
            if c is None:
                continue
            arr = center(wrap_angles(np.asarray(c, dtype=float)))
            if len(arr) != n or not np.all(np.isfinite(arr)):
                continue
            if not is_free(arr):
                continue
            cs = side_of(arr)
            if cs < best_side - 1e-12:
                res = certify(n, arr)
                if res is not None and res[1] < best_side - 1e-12:
                    best, best_side = res[0], res[1]
                    pool.append(best.copy())
                    improved = True
            if cs < best_side * 1.08:
                pool.append(center(arr))

        if len(pool) > 10:
            pool.sort(key=lambda a: side_of(a))
            pool = pool[:10]

        if improved:
            fails = 0
            if n <= 500 and remaining() > 0.4 and time.time() < deadline:
                try:
                    rot = global_rotation_opt(best, coarse=40, fine=10)
                    if side_of(rot) < best_side - 1e-12:
                        res = certify(n, rot)
                        if res is not None and res[1] < best_side - 1e-12:
                            best, best_side = res[0], res[1]
                            pool.append(best.copy())
                except Exception:
                    pass
        else:
            fails += 1

        if fails > 60 and remaining() < 1.0:
            break

    return best, best_side


def final_polish(n, best, best_side, rng, deadline):
    best = center(np.asarray(best, dtype=float))
    if n <= 1:
        return best, best_side
    f, s = _search_pairs(best)
    delta = 0.002
    fails = 0
    it = 0
    while time.time() < deadline and remaining() > 0.35 and it < 180:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        improved = False

        rep = pbd_repair(best, target, n, f, s, rng,
                         iters=125 if n <= 200 else 70 if n <= 700 else 40)
        if rep is not None:
            arr = center(rep[0])
            if is_free(arr) and side_of(arr) < best_side - 1e-13:
                best, best_side = arr, side_of(arr)
                f, s = _search_pairs(best)
                improved = True

        if not improved and remaining() > 0.4:
            out = direct_min(best, n, f, s,
                             iters=90 if n <= 200 else 55 if n <= 700 else 32)
            if out is not None and is_free(out) and side_of(out) < best_side - 1e-13:
                best, best_side = center(out), side_of(out)
                f, s = _search_pairs(best)
                improved = True

        if improved:
            fails = 0
            delta = min(0.05, delta * 1.5)
        else:
            fails += 1
            delta *= 0.85
            if delta < 2e-6:
                delta = 0.002
            if fails > 35:
                break
    return best, best_side


# ------------------------------------------------------------------
# Incumbent IO
# ------------------------------------------------------------------

def _load_inc():
    global _ALL_INC
    try:
        data = json.loads(INC.read_text())
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    _ALL_INC = {}
    for k, v in data.items():
        try:
            m = int(k)
            a = np.asarray(v, dtype=float)
            if a.ndim == 2 and a.shape[1] == 3 and len(a) == m and np.all(np.isfinite(a)):
                a = center(wrap_angles(a))
                if is_free(a):
                    _ALL_INC[m] = a
        except Exception:
            pass


def _save(key, n, layout):
    a = center(wrap_angles(np.asarray(layout, dtype=float)))
    if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
        a = center(grid_layout(n))
    _ALL_INC[n] = a

    merged = {}
    try:
        if INC.exists():
            prev = json.loads(INC.read_text())
            if isinstance(prev, dict):
                for k, v in prev.items():
                    merged[k] = v
    except Exception:
        pass
    for m, arr in _ALL_INC.items():
        merged[str(m)] = arr.tolist()
    merged[key] = a.tolist()
    try:
        INC.write_text(json.dumps(merged))
    except Exception:
        pass

    out = {}
    try:
        if RES.exists():
            prev = json.loads(RES.read_text())
            if isinstance(prev, dict):
                out = prev
    except Exception:
        out = {}
    out[key] = a.tolist()
    try:
        RES.write_text(json.dumps(out))
    except Exception:
        pass


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main():
    try:
        puzzles = json.loads((ROOT / "puzzles.json").read_text())
    except Exception:
        puzzles = []
    _load_inc()

    requested = int(sys.argv[1]) if len(sys.argv) > 1 else None

    if requested is None:
        out = {}
        for n in puzzles:
            n = int(n)
            if n in _ALL_INC:
                out[str(n)] = _ALL_INC[n].tolist()
            else:
                out[str(n)] = center(grid_layout(n)).tolist()
        try:
            merged = {}
            if INC.exists():
                prev = json.loads(INC.read_text())
                if isinstance(prev, dict):
                    for k, v in prev.items():
                        merged[k] = v
            for m, a in _
