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

TIME_LIMIT = 7.25
START_TIME = time.time()

CHECK_RADIUS = 1.75
OPT_RADIUS = 2.8
EXTRA_BLOCKS = {}


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


# ---------------------------------------------------------------------------
# Geometry primitives (shared)
# ---------------------------------------------------------------------------
def bounds(arr):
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


def _pairs_for(arr, radius=OPT_RADIUS + 0.9, cap=40000):
    n = len(arr)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    f, s = neighbor_pairs(arr, radius=radius, max_pairs=cap)
    if len(f) == 0:
        f, s = np.triu_indices(n, 1)
        f = np.ascontiguousarray(f)
        s = np.ascontiguousarray(s)
    return f, s


def _repair_iters(n):
    if n <= 120:
        return 170
    if n <= 260:
        return 115
    if n <= 700:
        return 72
    return 46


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
    axes, delta, dui, dvi, duj, dvj, _, _, dot_d, sep = _pair_terms(
        x, y, cos, sin, first, second)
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
        np.add.at(gth, second[ii], cf * 0.5 * (
            np.sign(duj_i) * dvj_i - np.sign(dvj_i) * duj_i))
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
        np.add.at(gth, first[jj], cf * 0.5 * (
            np.sign(du_i) * dv_i - np.sign(dv_i) * du_i))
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
    if half <= 1e-9:
        return layout, None
    x0 = layout.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -half, half)
    x0[1::3] = np.clip(x0[1::3], -half, half)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            energy_grad, x0, args=(n, first, second, half), method="L-BFGS-B",
            jac=True,
            bounds=[(-half, half), (-half, half), (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 35, "maxcor": 20},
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
        energy = _add_overlap_grad(
            gx, gy, gth, x, y, c, s, first, second, penalty, energy)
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
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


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
# L1 / rotated-square metric helpers (used by compositional seeds)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Perturbation / scaling portfolio primitives
# ---------------------------------------------------------------------------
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
        if time_left() <= 0.45 or time.time() > deadline:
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
        f, s = _pairs_for(start, OPT_RADIUS + 0.9, 60000)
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
# Block library / compositional seeds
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


def build_central_seeds(n, layouts, rng, deadline):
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


def build_composition_seeds(n, layouts, rng, deadline, budget=48):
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
                    if time_left() < 1.0 or time.time() > deadline:
                        return seeds
                    cand = compose_corner(n, b, blk, corner=corner,
                                          mirror_x=mx, mirror_y=my)
                    if cand is not None and len(cand) == n and np.all(np.isfinite(cand)):
                        seeds.append(cand)
                        budget -= 1
    return seeds


# ---------------------------------------------------------------------------
# Corner-packing beam search over a block catalogue
# ---------------------------------------------------------------------------
def _normalise_block(arr):
    arr = wrap_angles(np.asarray(arr, dtype=float).copy())
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError
    minx, maxx, miny, maxy = bounds(arr)
    w, h = maxx - minx, maxy - miny
    if w <= 1e-12 or h <= 1e-12:
        raise ValueError
    arr[:, 0] -= minx
    arr[:, 1] -= miny
    return arr, float(w), float(h)


def _grid_block(m, cols):
    cols = max(1, int(cols))
    arr = np.zeros((m, 3), dtype=float)
    for idx in range(m):
        i = idx % cols
        j = idx // cols
        arr[idx, 0] = i + 0.5
        arr[idx, 1] = j + 0.5
    return arr


def _add_spec(specs, seen, m, arr, tag, n):
    if m <= 0 or m >= n:
        return
    try:
        arr, w, h = _normalise_block(arr)
    except Exception:
        return
    if len(arr) != m:
        return
    key = (int(m), int(round(w * 1e6)), int(round(h * 1e6)))
    if key in seen:
        return
    seen.add(key)
    specs.append({
        "m": int(m),
        "arr": arr,
        "w": float(w),
        "h": float(h),
        "id": str(tag),
        "tf": {},
    })


def _prune_specs(specs, max_specs):
    if len(specs) <= max_specs:
        return specs

    def score(sp):
        maxd = max(sp["w"], sp["h"])
        density = sp["m"] / (sp["w"] * sp["h"] + 1e-12)
        return (sp["m"] ** 0.5) / (maxd + 1.0) * (0.4 + 0.6 * min(1.0, density))

    selected = []
    ids = set()

    def add(sp):
        if sp["id"] not in ids:
            ids.add(sp["id"])
            selected.append(sp)

    for sp in sorted(specs, key=score, reverse=True)[: max_specs - 12]:
        add(sp)
    for sp in sorted(specs, key=lambda s: -s["m"])[:8]:
        add(sp)
    for sp in sorted(specs, key=lambda s: -(s["m"] / (s["w"] * s["h"] + 1e-12)))[:6]:
        add(sp)
    for sp in sorted(specs, key=lambda s: -s["m"])[:min(12, len(specs))]:
        add(sp)
    return selected[:max_specs]


def collect_block_specs(n, layouts, max_specs=38):
    specs = []
    seen = set()

    for key, val in layouts.items():
        try:
            m = int(key)
        except Exception:
            continue
        if m < 1 or m >= n:
            continue
        try:
            arr = np.asarray(val, dtype=float)
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and np.all(np.isfinite(arr)):
            _add_spec(specs, seen, m, arr, "c" + str(key), n)

    for m in range(1, min(96, n)):
        root = max(1, int(math.sqrt(m)))
        cols_set = {
            root,
            root + 1,
            max(1, int(math.ceil(m / max(1, root)))),
            max(1, int(math.ceil(m / max(1, root + 1)))),
        }
        for cols in cols_set:
            _add_spec(specs, seen, m, _grid_block(m, cols), "g%d_%d" % (m, cols), n)

    set_m = set()
    rmax = min(40, n - 1)
    for r in range(1, rmax + 1):
        set_m.add(n - r)

    rt = max(1, int(math.sqrt(n)))
    for p in range(max(1, rt - 6), rt + 1):
        for off in (-2, -1, 0, 1, 2):
            mm = p * p + off
            if 1 <= mm < n:
                set_m.add(mm)

    for div in (2, 3, 4, 5, 6, 8):
        mm = int(n / div)
        if 1 <= mm < n:
            set_m.add(mm)

    for m in set_m:
        if m < 1 or m >= n:
            continue
        root = max(1, int(math.sqrt(m)))
        cols_set = {
            root,
            root + 1,
            max(1, int(math.ceil(m / max(1, root)))),
            max(1, int(math.ceil(m / max(1, root + 1)))),
        }
        for extra in range(1, min(6, m) + 1):
            cols_set.add(extra)
        for cols in cols_set:
            _add_spec(specs, seen, m, _grid_block(m, cols), "H%d_%d" % (m, cols), n)

    return _prune_specs(specs, max_specs)


def _block_transform(sp, orient):
    orient = 1 if int(orient) % 2 else 0
    if orient in sp["tf"]:
        return sp["tf"][orient]
    arr = sp["arr"].copy()
    if orient:
        x = arr[:, 0].copy()
        y = arr[:, 1].copy()
        arr[:, 0] = -y
        arr[:, 1] = x
        arr[:, 2] += math.pi / 2.0
        arr = wrap_angles(arr)
    minx, maxx, miny, maxy = bounds(arr)
    w, h = maxx - minx, maxy - miny
    arr[:, 0] -= minx
    arr[:, 1] -= miny
    sp["tf"][orient] = (arr, float(w), float(h))
    return sp["tf"][orient]


def _dim_placements(dims, S):
    boxes = []
    eps = 1e-8
    for w, h, c in dims:
        if c == 0:
            x0, y0 = 0.0, 0.0
        elif c == 1:
            x0, y0 = S - w, 0.0
        elif c == 2:
            x0, y0 = 0.0, S - h
        else:
            x0, y0 = S - w, S - h
        if x0 < -eps or y0 < -eps or x0 + w > S + eps or y0 + h > S + eps:
            return None
        boxes.append((float(x0), float(y0), float(x0 + w), float(y0 + h)))
    return boxes


def _overlap_boxes(boxes):
    m = len(boxes)
    for i in range(m):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, m):
            bx0, by0, bx1, by1 = boxes[j]
            if min(ax1, bx1) - max(ax0, bx0) > 1e-9 and min(ay1, by1) - max(ay0, by0) > 1e-9:
                return True
    return False


def _subtract_rect(rects, bx):
    bx0, by0, bx1, by1 = bx
    out = []
    for r in rects:
        x0, y0, x1, y1 = r
        ix0, ix1 = max(x0, bx0), min(x1, bx1)
        iy0, iy1 = max(y0, by0), min(y1, by1)
        if ix1 <= ix0 + 1e-10 or iy1 <= iy0 + 1e-10:
            out.append(r)
            continue
        if x0 < ix0 - 1e-12:
            out.append((x0, y0, ix0, y1))
        if ix1 < x1 - 1e-12:
            out.append((ix1, y0, x1, y1))
        if y0 < iy0 - 1e-12:
            out.append((ix0, y0, ix1, iy0))
        if iy1 < y1 - 1e-12:
            out.append((ix0, iy1, ix1, y1))
    return out


def _free_rects(S, boxes):
    rects = [(0.0, 0.0, float(S), float(S))]
    for b in boxes:
        rects = _subtract_rect(rects, b)
    return [
        (x0, y0, x1, y1)
        for (x0, y0, x1, y1) in rects
        if x1 - x0 > 1e-9 and y1 - y0 > 1e-9
    ]


def _filler_count(rects):
    total = 0
    for x0, y0, x1, y1 in rects:
        nx = int(math.floor(x1 - x0 + 1e-8))
        ny = int(math.floor(y1 - y0 + 1e-8))
        if nx > 0 and ny > 0:
            total += nx * ny
    return total


def _state_min_side(assign, specs, n):
    if not assign:
        return float(math.ceil(math.sqrt(max(1, n))))
    dims = []
    sum_m = 0
    maxd = 0.0
    for si, orient, corner in assign:
        sp = specs[si]
        _, w, h = _block_transform(sp, orient)
        dims.append((w, h, corner))
        sum_m += sp["m"]
        maxd = max(maxd, w, h)
    if sum_m > n:
        return float("inf")
    g = n - sum_m

    by = {}
    for w, h, c in dims:
        by[c] = (w, h)

    L = maxd
    if 0 in by and 1 in by:
        L = max(L, by[0][0] + by[1][0])
    if 2 in by and 3 in by:
        L = max(L, by[2][0] + by[3][0])
    if 0 in by and 2 in by:
        L = max(L, by[0][1] + by[2][1])
    if 1 in by and 3 in by:
        L = max(L, by[1][1] + by[3][1])

    def feasible(S):
        boxes = _dim_placements(dims, S)
        if boxes is None:
            return False
        if _overlap_boxes(boxes):
            return False
        if g == 0:
            return True
        return _filler_count(_free_rects(S, boxes)) >= g

    if feasible(L):
        return float(L)

    U = max(L, math.ceil(math.sqrt(max(1, n))) + maxd + 2.0, 2.0)
    ok = False
    for _ in range(10):
        if feasible(U):
            ok = True
            break
        U = max(U * 1.8, U + 5.0)
    if not ok:
        return float("inf")

    lo, hi = L, U
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return float(hi)


def _build_assign_candidate(assign, specs, n, side_hint=None):
    if not assign:
        return None
    if side_hint is None or not np.isfinite(side_hint):
        side_hint = _state_min_side(assign, specs, n)
    if not np.isfinite(side_hint):
        return None
    S = float(side_hint) + 1e-7

    parts = []
    dims = []
    sum_m = 0
    for si, orient, corner in assign:
        sp = specs[si]
        arr, w, h = _block_transform(sp, orient)
        dims.append((w, h, corner))
        sum_m += sp["m"]
        if corner == 0:
            x0, y0 = 0.0, 0.0
        elif corner == 1:
            x0, y0 = S - w, 0.0
        elif corner == 2:
            x0, y0 = 0.0, S - h
        else:
            x0, y0 = S - w, S - h
        part = arr.copy()
        part[:, 0] += x0
        part[:, 1] += y0
        parts.append(part)

    g = n - sum_m
    if g < 0:
        return None

    boxes = _dim_placements(dims, S)
    if boxes is None or _overlap_boxes(boxes):
        return None

    cells = []
    if g > 0:
        free = _free_rects(S, boxes)
        free.sort(key=lambda r: -((r[2] - r[0]) * (r[3] - r[1])))
        for x0, y0, x1, y1 in free:
            if len(cells) >= g:
                break
            nx = int(math.floor(x1 - x0 + 1e-8))
            ny = int(math.floor(y1 - y0 + 1e-8))
            for j in range(ny):
                if len(cells) >= g:
                    break
                for i in range(nx):
                    if len(cells) >= g:
                        break
                    cells.append([x0 + i + 0.5, y0 + j + 0.5, 0.0])
    if len(cells) < g:
        return None

    if cells:
        parts.append(np.asarray(cells, dtype=float))
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return wrap_angles(center_layout(arr))


def corner_pack_candidates(n, layouts, rng, deadline):
    if n <= 1:
        return []
    if n <= 700:
        max_specs = 38
        beam = 8
    else:
        max_specs = 26
        beam = 5

    specs = collect_block_specs(n, layouts, max_specs=max_specs)
    if not specs:
        return []

    states = [((), 0)]
    built = set()
    raw = []

    for layer in range(4):
        if time.time() > deadline:
            break
        new = []
        for assign, sum_m in states:
            used = set(si for si, _, _ in assign)
            new.append((assign, sum_m))
            for si, sp in enumerate(specs):
                if si in used:
                    continue
                nm = sum_m + sp["m"]
                if nm > n:
                    continue
                for orient in (0, 1):
                    new.append((assign + ((si, orient, layer),), nm))

        uniq = {}
        for assign, sum_m in new:
            key = tuple(sorted(assign, key=lambda t: (t[2], t[0], t[1])))
            if key not in uniq:
                uniq[key] = (assign, sum_m)

        evals = []
        for key, (assign, sum_m) in uniq.items():
            if time.time() > deadline:
                break
            ms = _state_min_side(assign, specs, n)
            if np.isfinite(ms):
                evals.append((float(ms), -float(sum_m), key, assign, sum_m))

        if not evals:
            break

        evals.sort(key=lambda t: (t[0], t[1]))

        for ms, _, key, assign, sum_m in evals[:10]:
            if time.time() > deadline:
                break
            if not assign or key in built:
                continue
            built.add(key)
            cand = _build_assign_candidate(assign, specs, n, ms)
            if cand is not None and len(cand) == n:
                raw.append((layout_side(cand), cand))

        states = [(a, s) for _, _, _, a, s in evals[:beam]]

    raw.sort(key=lambda t: t[0])
    out = []
    seen_sides = []
    for side, cand in raw:
        if all(abs(side - s0) > 1e-8 for s0 in seen_sides):
            seen_sides.append(side)
            out.append(cand)
            if len(out) >= 24:
                break
    return out


# ---------------------------------------------------------------------------
# Unified basin-hopping search (portfolio of repair / relax / perturb moves)
# ---------------------------------------------------------------------------
def hybrid_search(n, start_arr, start_side, seeds, rng, deadline, state):
    pool = []

    def pool_add(a):
        try:
            a = center_layout(wrap_angles(np.asarray(a, dtype=float)))
        except Exception:
            return
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return
        if len(a) == 0:
            return
        if len(pool) < 8:
            pool.append(a)
            return
        sides = [layout_side(p) for p in pool]
        w = int(np.argmax(sides))
        if layout_side(a) < sides[w] - 1e-9:
            pool[w] = a

    pool_add(state["arr"])
    for s in seeds:
        if time_left() < 0.8:
            break
        pool_add(s)

    cur = center_layout(np.asarray(state["arr"], dtype=float)).copy()
    cur_side = float(state["side"])
    delta = 0.006
    fails = 0
    it = 0
    iters = _repair_iters(n)
    cap = 40000 if n <= 400 else 26000
    rad = OPT_RADIUS + (0.9 if n <= 400 else 0.25)
    heavy = n <= 320

    def try_improve(arr, force=False):
        try:
            a = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
        except Exception:
            return False
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return False
        s = layout_side(a)
        if s < state["side"] - 1e-12:
            if not force and time_left() < 0.22:
                return False
            res = certify_candidate(n, a)
            if res is not None and res[1] < state["side"] - 1e-12:
                state["arr"] = res[0]
                state["side"] = res[1]
                pool_add(res[0])
                return True
        return False

    while time_left() > 0.62 and time.time() < deadline:
        it += 1

        if ((fails > 5 and pool) or (rng.random() < 0.22)) and pool:
            base = center_layout(
                np.asarray(pool[int(rng.integers(0, len(pool)))], dtype=float)).copy()
        else:
            base = cur.copy()
        base_side = layout_side(base)
        if base_side <= 1e-9:
            base = center_layout(grid_layout(n))
            base_side = layout_side(base)
        if base_side <= 1e-9:
            break

        target = base_side * (1.0 - delta)
        lb = math.sqrt(max(1.0, float(n))) * 1.0005
        if target < lb:
            target = lb
        if target >= base_side:
            target = base_side * 0.996

        move = int(rng.integers(0, 100))
        st = None
        try:
            if move < 13:
                st = scale_for_target(base, target, int(rng.integers(0, 3)), rng)
            elif move < 25:
                st = base.copy()
            elif move < 36:
                st = scale_for_target(anisotropic(base, rng, 1.0), target, 0, rng)
            elif move < 45:
                st = scale_for_target(cluster_perturb(base, rng, 1.0),
                                      target, int(rng.integers(0, 3)), rng)
            elif move < 54:
                st = rotate_layout(base, float(rng.normal(0.0, 0.05)))
                st = scale_for_target(st, target, int(rng.integers(0, 3)), rng)
            elif move < 62:
                sigma = (0.002 + 0.010 / math.sqrt(n + 1.0)) * (0.6 + rng.random())
                st = perturb_layout(base, rng, sigma,
                                    0.02 + 0.04 * rng.random(), rotate_prob=0.03)
            elif move < 70:
                if n <= 500:
                    f0, s0 = _pairs_for(base, rad, cap)
                    try:
                        rel, _ = relax_energy(base, target, n, f0, s0,
                                              maxiter=70 if n <= 140 else 45)
                    except Exception:
                        rel = None
                    st = rel
            elif move < 78:
                if heavy:
                    f0, s0 = _pairs_for(base, rad, cap)
                    try:
                        pen = float(rng.choice([15.0, 60.0, 150.0, 400.0]))
                        rel, _, ov = direct_relax(base, n, f0, s0, penalty=pen,
                                                  maxiter=80 if n <= 140 else 55)
                        st = rel if ov <= 1e-8 else None
                    except Exception:
                        st = None
            elif move < 88:
                st = random_start_layout(n, max(target, lb * 1.01), rng)
            else:
                if pool and rng.random() < 0.6:
                    st = center_layout(
                        np.asarray(pool[int(rng.integers(0, len(pool)))], dtype=float)).copy()
                else:
                    st = rotate_layout(base, float(rng.normal(0.0, 0.08)))
                st = scale_for_target(st, target, int(rng.integers(0, 3)), rng)
        except Exception:
            st = None

        if st is not None:
            try:
                st = center_layout(wrap_angles(np.asarray(st, dtype=float)))
            except Exception:
                st = None

        if (st is not None and st.ndim == 2 and st.shape[1] == 3 and len(st) == n
                and np.all(np.isfinite(st))):
            f1, s1 = _pairs_for(st, rad, cap)
            res = pbd_repair(st, target, n, f1, s1, rng,
                             iters=iters, damp=0.74, shake=0.004)
            if res is None and heavy and time_left() > 1.0:
                try:
                    rel, rside, ov = direct_relax(
                        st, n, f1, s1,
                        penalty=float(rng.choice([30.0, 120.0])), maxiter=60)
                    if ov <= 1e-8:
                        res = (rel, rside)
                except Exception:
                    res = None
            if res is not None:
                try:
                    arr = center_layout(wrap_angles(np.asarray(res[0], dtype=float)))
                except Exception:
                    arr = None
                if arr is not None and len(arr) == n:
                    if try_improve(arr):
                        fails = 0
                        cur = state["arr"].copy()
                        cur_side = state["side"]
                        delta = min(0.06, delta * 1.35)
                    else:
                        s_new = layout_side(arr)
                        if s_new < cur_side - 1e-9:
                            cur, cur_side = arr, s_new
                            fails = max(0, fails - 1)
                            delta = min(0.05, delta * 1.12)
                        elif s_new <= cur_side * (1.0 + 0.004) and rng.random() < 0.5:
                            cur, cur_side = arr, s_new
                            fails += 1
                            delta *= 0.96
                        else:
                            fails += 1
                            delta *= 0.92
                else:
                    fails += 1
                    delta *= 0.9
            else:
                fails += 1
                delta *= 0.9
        else:
            fails += 1
            delta *= 0.9

        if delta < 1e-6:
            delta = 0.004

        if it % 17 == 0 and time_left() > 1.0:
            try:
                rot = best_global_rotation(cur, coarse=40, fine=12)
                try_improve(rot)
                rs = layout_side(rot)
                if rs < cur_side - 1e-9:
                    cur, cur_side = center_layout(rot), rs
            except Exception:
                pass

        if fails > 26:
            fails = 0
            if pool and rng.random() < 0.5:
                cur = center_layout(
                    np.asarray(pool[int(rng.integers(0, len(pool)))], dtype=float)).copy()
            else:
                cur = random_start_layout(
                    n, max(math.sqrt(n) * 1.001, state["side"] * 0.98), rng)
            cur_side = layout_side(cur)
            delta = 0.006 + 0.02 * rng.random()

    if time_left() > 0.55 and heavy:
        try:
            f2, s2 = _pairs_for(state["arr"], OPT_RADIUS + 0.5, cap)
            out, _, ov = direct_relax(state["arr"], n, f2, s2,
                                      penalty=130.0, maxiter=80)
            if ov <= 1e-8:
                res = certify_candidate(n, out)
                if res is not None and res[1] < state["side"] - 1e-12:
                    state["arr"], state["side"] = res[0], res[1]
        except Exception:
            pass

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
                        EXTRA_BLOCKS[str(kk)] = val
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
        if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n_val
                or not np.all(np.isfinite(arr)) or not is_overlap_free(arr)):
            arr = center_layout(grid_layout(n_val))

        valid_new = bool(is_overlap_free(arr))
        new_side = layout_side(arr)
        if valid_new and evaluate_layout is not None:
            try:
                er = evaluate_layout(n_val, arr.tolist())
                if getattr(er, "valid", False):
                    try:
                        new_side = float(er.side_length)
                    except Exception:
                        new_side = layout_side(arr)
                else:
                    valid_new = False
            except Exception:
                valid_new = False

        merged = dict(cached)
        old = merged.get(key)
        do_update = False
        if valid_new:
            if old is None:
                do_update = True
            else:
                try:
                    old_arr = center_layout(wrap_angles(np.asarray(old, dtype=float)))
                    if (old_arr.ndim != 2 or old_arr.shape[1] != 3
                            or len(old_arr) != n_val or not np.all(np.isfinite(old_arr))
                            or not is_overlap_free(old_arr)):
                        do_update = True
                    else:
                        do_update = new_side < layout_side(old_arr) - 1e-9
                except Exception:
                    do_update = True
        if do_update:
            merged[key] = arr.tolist()
            cached[key] = arr.tolist()

        if valid_new and do_update:
            selected = arr.tolist()
        else:
            selected = merged.get(key)
            if selected is None:
                selected = center_layout(grid_layout(n_val)).tolist()
            else:
                try:
                    chk = center_layout(wrap_angles(np.asarray(selected, dtype=float)))
                    if (len(chk) != n_val or not np.all(np.isfinite(chk))
                            or not is_overlap_free(chk)):
                        selected = center_layout(grid_layout(n_val)).tolist()
                except Exception:
                    selected = center_layout(grid_layout(n_val)).tolist()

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
            ks = str(nn)
            nv = int(nn)
            arr = None
            if ks in layouts:
                res = certify_candidate(nv, layouts[ks])
                if res is not None:
                    arr = res[0]
            if arr is None:
                arr = center_layout(grid_layout(nv))
            out[ks] = arr.tolist()
            if ks not in merged:
                merged[ks] = out[ks]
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

    state = {"arr": None, "side": float("inf")}
    if key in layouts:
        res = certify_candidate(n, layouts[key])
        if res is not None:
            state["arr"], state["side"] = res[0], res[1]
    if state["arr"] is None:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None:
            state["arr"], state["side"] = res[0], res[1]
        else:
            state["arr"], state["side"] = g, layout_side(g)

    if n <= 1:
        write_output(key, state["arr"] if len(state["arr"]) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n and n > 1:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < state["side"] - 1e-12:
            state["arr"], state["side"] = res[0], res[1]
        write_output(key, state["arr"])
        return

    deadline = START_TIME + TIME_LIMIT - 0.55

    def try_top(cand, force=False):
        try:
            a = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
        except Exception:
            return False
        if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
            return False
        s = layout_side(a)
        if s < state["side"] - 1e-12:
            if not force and time_left() < 0.22:
                return False
            res = certify_candidate(n, a)
            if res is not None and res[1] < state["side"] - 1e-12:
                state["arr"] = res[0]
                state["side"] = res[1]
                return True
        return False

    try:
        # Phase A: re-orient the incumbent into its tightest bounding frame.
        try:
            if time_left() > 1.3:
                rot = best_global_rotation(state["arr"], coarse=84, fine=26)
                try_top(rot)
        except Exception:
            pass

        seeds = []

        # Phase B1: scaled shrink continuations from the incumbent.
        if time_left() > 1.1:
            try:
                budget = min(0.75, max(0.25, time_left() * 0.11))
                dl = min(deadline - 0.30, time.time() + budget)
                for c in scaled_shrink_candidates(
                        n, state["arr"], state["side"], rng, dl,
                        count=10 if n <= 300 else 7):
                    seeds.append(c)
                    try_top(c)
            except Exception:
                pass

        # Phase B2: block-composition seeds (central ring / corner mosaic).
        if n >= 5 and time_left() > 1.2:
            try:
                dl = min(deadline - 0.30,
                         time.time() + min(0.7, max(0.25, time_left() * 0.10)))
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
                    if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == n
                            and np.all(np.isfinite(arr))):
                        clean.append(center_layout(arr))
                clean.sort(key=layout_side)
                for c in clean[:14]:
                    seeds.append(c)
                    try_top(c)
                seeds.extend(clean[:12])
            except Exception:
                pass

        # Phase B3: corner-packing beam search over the block catalogue.
        if n >= 5 and time_left() > 1.4:
            try:
                if n <= 700:
                    cbud = min(1.9, max(0.40, time_left() * 0.30))
                else:
                    cbud = min(1.2, max(0.35, time_left() * 0.22))
                cdl = min(deadline - 0.35, time.time() + cbud)
                pool_layouts = dict(layouts)
                for kk, val in EXTRA_BLOCKS.items():
                    pool_layouts.setdefault(kk, val)
                cps = corner_pack_candidates(n, pool_layouts, rng, cdl)
                cps.sort(key=layout_side)
                for c in cps[:18]:
                    if time_left() < 0.9:
                        break
                    seeds.append(c)
                    try_top(c)
                seeds.extend(cps[18:24])
            except Exception:
                pass

        # Deduplicate / trim seeds by side length.
        uniq = []
        for c in sorted(seeds, key=layout_side):
            if c is None:
                continue
            try:
                a = center_layout(wrap_angles(np.asarray(c, dtype=float)))
            except Exception:
                continue
            if a.ndim != 2 or a.shape[1] != 3 or len(a) != n or not np.all(np.isfinite(a)):
                continue
            s = layout_side(a)
            if all(abs(s - layout_side(u)) > 1e-9 for u in uniq):
                uniq.append(a)
            if len(uniq) >= 24:
                break
        seeds = uniq

        # Phase C: unified portfolio basin-hopping.
        if time_left() > 0.85:
            try:
                hybrid_search(n, state["arr"].copy(), state["side"],
                              seeds, rng, deadline, state)
            except Exception:
                pass

        # Phase D: final rotation polish.
        try:
            if time_left() > 0.80:
                rot = best_global_rotation(state["arr"], coarse=132, fine=40)
                try_top(rot, force=True)
        except Exception:
            pass
    finally:
        try:
            write_output(key, state["arr"])
        except Exception:
            try:
                write_output(key, grid_layout(n))
            except Exception:
                pass


if __name__ == "__main__":
    main()
