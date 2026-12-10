import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.sparse import coo_matrix, vstack
from scipy.spatial import cKDTree

from evaluator import evaluate_layout

INCUMBENTS = Path(__file__).with_name("incumbents.json")
RESULT = Path(__file__).with_name("result.json")

TIME_LIMIT = 7.55
START_TIME = time.time()

CHECK_RADIUS = 2.08
PAIR_RADIUS = 2.10
LP_RADIUS = 2.55
TOL = 1e-7


def time_left():
    return TIME_LIMIT - (time.time() - START_TIME)


def bounds(a):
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
    minx, maxx, miny, maxy = bounds(a)
    return float(max(maxx - minx, maxy - miny))


def center_layout(layout):
    a = np.asarray(layout, dtype=float).copy()
    if a.ndim != 2 or len(a) == 0:
        return a
    minx, maxx, miny, maxy = bounds(a)
    a[:, 0] -= 0.5 * (minx + maxx)
    a[:, 1] -= 0.5 * (miny + maxy)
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
    return float(max(np.max(xr + h) - np.min(xr - h),
                     np.max(yr + h) - np.min(yr - h)))


def best_global_rotation(layout, coarse=72, fine=18):
    arr = center_layout(np.asarray(layout, dtype=float))
    if len(arr) <= 1:
        return arr
    cnum = max(12, int(coarse))
    angles = np.linspace(0.0, math.pi / 2.0, cnum, endpoint=False)
    sides = np.array([rotated_side(arr, float(a)) for a in angles])
    order = np.argsort(sides)
    imin = int(order[0])
    minima = [
        i for i in range(cnum)
        if sides[i] <= sides[(i - 1) % cnum] + 1e-12
        and sides[i] <= sides[(i + 1) % cnum] + 1e-12
    ]
    minima = sorted(minima or [imin], key=lambda i: sides[i])
    span = math.pi / (2.0 * cnum)
    best_angle, best_side = float(angles[imin]), float(sides[imin])
    for idx in minima[:min(len(minima), 8)]:
        a0 = float(angles[idx])
        try:
            res = minimize_scalar(
                lambda aa: rotated_side(arr, float(aa)),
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
    for a_test in np.linspace(best_angle - span, best_angle + span,
                              max(4, int(fine)), endpoint=True):
        s_test = rotated_side(arr, float(a_test))
        if s_test < best_side - 1e-13:
            best_side, best_angle = s_test, float(a_test)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=CHECK_RADIUS, max_pairs=400000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 70:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        return np.triu_indices(n, 1)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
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


def max_overlap_layout(layout):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return -1.0
    if n <= 550:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=PAIR_RADIUS,
                                       max_pairs=450000)
    if len(first) == 0:
        return -1.0
    th = a[:, 2]
    sep = _pair_terms(a[:, 0], a[:, 1], np.cos(th), np.sin(th),
                      first, second)[-1]
    pair_ov = np.min(sep, axis=1)
    return float(np.max(pair_ov)) if len(pair_ov) else -1.0


def is_overlap_free(layout, tol=TOL):
    return max_overlap_layout(layout) <= tol


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
        return None
    if max_overlap_layout(arr) > TOL:
        return None
    try:
        er = evaluate_layout(n, arr.tolist())
    except Exception:
        return None
    if not getattr(er, "valid", False):
        return None
    return center_layout(arr), float(er.side_length)


def _add_overlap_grad(gx, gy, gth, x, y, cos, sin, first, second,
                      penalty, energy):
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
            np.sign(duj_i) * (apx * c_j + apy * s_j) +
            np.sign(dvj_i) * (apx * (-s_j) + apy * c_j)
        )
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, first[ii], cf * (h_a - ss * ap_d))
        np.add.at(
            gth, second[ii],
            cf * 0.5 * (np.sign(duj_i) * dvj_i -
                        np.sign(dvj_i) * duj_i)
        )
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
            np.sign(du_i) * (apx * c_i + apy * s_i) +
            np.sign(dv_i) * (apx * (-s_i) + apy * c_i)
        )
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, second[jj], cf * (h_i - ss * ap_d))
        np.add.at(
            gth, first[jj],
            cf * 0.5 * (np.sign(du_i) * dv_i -
                        np.sign(dv_i) * du_i)
        )
    return energy


def direct_energy_grad(flat, n, first, second, penalty):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    xmin, xmax, ymin, ymax = x - h, x + h, y - h, y + h
    ixmin, ixmax = int(np.argmin(xmin)), int(np.argmax(xmax))
    iymin, iymax = int(np.argmin(ymin)), int(np.argmax(ymax))
    wx = float(xmax[ixmax] - xmin[ixmin])
    wy = float(ymax[iymax] - ymin[iymin])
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
            gx, gy, gth, x, y, c, s, first, second,
            penalty, energy
        )
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def direct_relax(layout, n, first, second, penalty=160.0, maxiter=100):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 0:
        return arr, 0.0, -1.0
    if n <= 1:
        return arr, layout_side(arr), -1.0
    limit = max(5.0, math.sqrt(n) * 1.9 + 2.5)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            direct_energy_grad,
            x0,
            args=(n, first, second, float(penalty)),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-limit, limit), (-limit, limit),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15,
                     "gtol": 1e-10, "maxls": 32, "maxcor": 20},
        )
        out = wrap_angles(
            center_layout(np.asarray(res.x, dtype=float).reshape(n, 3))
        )
        ov = max_overlap_layout(out)
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def box_energy_grad(flat, n, first, second, target, overlap_penalty,
                    wall_penalty):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    half = 0.5 * float(target)
    vxm = np.maximum(x + h - half, 0.0)
    vxp = np.maximum(-half - x + h, 0.0)
    vym = np.maximum(y + h - half, 0.0)
    vyp = np.maximum(-half - y + h, 0.0)
    wp = float(wall_penalty)
    gx = wp * 2.0 * (vxm - vxp)
    gy = wp * 2.0 * (vym - vyp)
    gth = wp * 2.0 * (vxm + vxp + vym + vyp) * h_prime
    energy = wp * float(np.sum(vxm * vxm + vxp * vxp +
                               vym * vym + vyp * vyp))
    if n > 1 and len(first):
        energy = _add_overlap_grad(
            gx, gy, gth, x, y, c, s, first, second,
            float(overlap_penalty), energy
        )
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def shrink_optimize(layout, target, n, first, second, maxiter=72):
    if n <= 1 or target <= 1e-9:
        return None
    arr = center_layout(np.asarray(layout, dtype=float))
    if arr.ndim != 2 or len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    limit = max(5.0, math.sqrt(float(n)) * 1.9 + 2.5,
                0.5 * float(target) + 3.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            box_energy_grad,
            x0,
            args=(n, first, second, float(target), 260.0, 3200.0),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-limit, limit), (-limit, limit),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-14,
                     "gtol": 1e-9, "maxls": 28, "maxcor": 20},
        )
        out = wrap_angles(
            center_layout(np.asarray(res.x, dtype=float).reshape(n, 3))
        )
    except Exception:
        return None
    if not np.all(np.isfinite(out)):
        return None
    if max_overlap_layout(out) > 2e-8:
        return None
    if layout_side(out) > float(target) + 1e-6:
        return None
    return out


def pbd_repair(layout, target, n, rng, iters=110, damp=0.72):
    if n <= 1 or target <= 1e-9:
        return None
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    half = 0.5 * float(target)
    if half <= 0.0:
        return None
    tol = 1e-9
    prev_max = float("inf")
    stuck = 0
    first = second = None
    for it in range(int(iters)):
        if time_left() < 0.015:
            return None
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if np.any(lo > hi + 1e-12):
            return None
        arr[:, 0] = np.clip(arr[:, 0], lo, hi)
        arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if n <= 1:
            break
        if first is None or it % 4 == 0:
            first, second = neighbor_pairs(arr, radius=CHECK_RADIUS,
                                           max_pairs=420000)
        if len(first) == 0:
            break
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        axes, delta, _, _, _, _, _, _, dot_d, sep = _pair_terms(
            arr[:, 0], arr[:, 1], c, s, first, second
        )
        pair_ov = np.min(sep, axis=1)
        cur_max = float(np.max(pair_ov))
        if cur_max <= tol:
            break
        if cur_max > prev_max - 1e-7:
            stuck += 1
        else:
            stuck, prev_max = 0, cur_max
        if stuck > 12:
            arr[:, :2] += rng.normal(0.0, 0.006, (n, 2))
            arr[:, 2] += rng.normal(0.0, 0.035, n)
            arr = wrap_angles(arr)
            stuck, prev_max = 0, float("inf")
            first = second = None
            continue
        active = pair_ov > tol
        if not np.any(active):
            break
        idx = np.where(active)[0]
        k = np.argmin(sep[idx], axis=1)
        a = axes[idx, k]
        sign_s = np.where(
            np.sum(a * delta[idx], axis=1) >= 0.0, 1.0, -1.0
        )
        push = (0.5 * damp * pair_ov[idx])[:, None] * sign_s[:, None] * a
        disp = np.zeros((n, 2), dtype=float)
        np.add.at(disp[:, 0], first[idx], push[:, 0])
        np.add.at(disp[:, 1], first[idx], push[:, 1])
        np.add.at(disp[:, 0], second[idx], -push[:, 0])
        np.add.at(disp[:, 1], second[idx], -push[:, 1])
        deg = (np.bincount(first[idx], minlength=n) +
               np.bincount(second[idx], minlength=n))
        arr[:, :2] += disp / np.maximum(deg, 1)[:, None]

    th = arr[:, 2]
    h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
    lo, hi = -half + h, half - h
    if np.any(lo > hi + 1e-12):
        return None
    arr[:, 0] = np.clip(arr[:, 0], lo, hi)
    arr[:, 1] = np.clip(arr[:, 1], lo, hi)
    if max_overlap_layout(arr) <= 2e-8:
        arr = center_layout(wrap_angles(arr))
        side = layout_side(arr)
        if side <= target + 1e-6:
            return arr, side
    return None


def perturb_layout(layout, rng, pos_sigma=0.004, ang_sigma=0.04,
                   frac=0.18):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n == 0:
        return a
    k = max(1, min(n, int(math.ceil(frac * n))))
    idx = rng.choice(n, size=k, replace=False)
    a[idx, 0] += rng.normal(0.0, pos_sigma, size=k)
    a[idx, 1] += rng.normal(0.0, pos_sigma, size=k)
    a[idx, 2] += rng.normal(0.0, ang_sigma, size=k)
    if rng.random() < 0.34:
        j = int(rng.integers(0, n))
        a[j, 2] = float(rng.choice([0.0, math.pi / 4.0, -math.pi / 4.0,
                                    rng.uniform(-math.pi / 4, math.pi / 4)]))
    return wrap_angles(center_layout(a))


def lattice_seed(n, side, rng):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    cells = [(r, c) for r in range(w) for c in range(w)]
    rng.shuffle(cells)
    spacing = float(side) / float(w)
    arr = np.zeros((n, 3), dtype=float)
    for i, (r, c) in enumerate(cells[:n]):
        arr[i, 0] = (c + 0.5) * spacing - 0.5 * side
        arr[i, 1] = (r + 0.5) * spacing - 0.5 * side
        u = rng.random()
        if u < 0.56:
            arr[i, 2] = 0.0
        elif u < 0.78:
            arr[i, 2] = math.pi / 4.0
        elif u < 0.90:
            arr[i, 2] = -math.pi / 4.0
        else:
            arr[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
    return center_layout(wrap_angles(arr))


def shelf_seed(n, rng, ref_side=None):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if n == 1:
        return np.array([[0.0, 0.0, 0.0]], dtype=float)
    root = int(round(math.sqrt(float(n))))
    if ref_side is not None and ref_side > 1e-9:
        root = int(round(n / float(ref_side)))
    root = max(1, min(n, root))
    lo = max(1, int(math.floor(root * 0.72)))
    hi = min(n, int(math.ceil(root * 1.32)) + 1)
    rows = int(rng.integers(lo, hi + 1)) if hi > lo else root
    counts = [n // rows] * rows
    rem = n - rows * (n // rows)
    for i in range(rem):
        counts[i] += 1
    if rows > 1 and rng.random() < 0.55:
        counts = [counts[int(i)] for i in rng.permutation(rows)]
    while counts and counts[-1] == 0:
        counts.pop()
    rows = len(counts)
    mode = int(rng.integers(0, 7))
    shifts = np.zeros(rows, dtype=float)
    if rows > 1:
        if mode == 0:
            shifts = rng.uniform(-0.45, 0.45) * np.arange(rows)
        elif mode == 1:
            shifts = 0.5 * (np.arange(rows) % 2)
        elif mode == 2:
            shifts = 0.5 * (float(max(counts)) - np.asarray(counts))
        elif mode == 3:
            shifts = rng.uniform(0.0, 0.55, rows)
        elif mode == 4:
            shifts = np.linspace(-0.5, 0.5, rows) * rng.uniform(0.35, 1.0)
        elif mode == 5:
            ph = rng.uniform(0.0, 2.0 * math.pi)
            shifts = 0.42 * np.sin(np.arange(rows) * rng.uniform(0.25, 1.1) + ph)
    arr = np.zeros((n, 3), dtype=float)
    idx = 0
    for i, cnt in enumerate(counts):
        for j in range(int(cnt)):
            arr[idx, 0] = shifts[i] + j
            arr[idx, 1] = i
            arr[idx, 2] = 0.0
            idx += 1
    arr = center_layout(arr)
    try:
        arr = best_global_rotation(arr, coarse=28, fine=7)
    except Exception:
        pass
    if n >= 3 and rng.random() < 0.55:
        k = max(1, min(n, int(0.18 * n) + 1))
        idxs = rng.choice(n, size=k, replace=False)
        for i in idxs:
            u = rng.random()
            if u < 0.45:
                arr[i, 2] = 0.0
            elif u < 0.78:
                arr[i, 2] = math.pi / 4.0
            else:
                arr[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
        arr = wrap_angles(center_layout(arr))
    return arr


def shell_seed(n, rng, target, mode=0):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    if n == 1:
        return np.array([[0.0, 0.0, 0.0]], dtype=float)
    L = float(target)
    if L <= 1e-9:
        return grid_layout(n)
    m = math.isqrt(n)
    if m < 1:
        m = 1
    r = n - m * m
    if r < 0:
        r = 0
    # Base m x m core, centred inside the target box.
    off = 0.5 * (L - m)
    pts = []
    for j in range(m):
        for i in range(m):
            pts.append([off + i + 0.5, off + j + 0.5, 0.0])
    # Occasionally distort/rotate the boundary of the core.
    if mode > 0 and len(pts) > 0:
        for idx in range(len(pts)):
            x, y, _ = pts[idx]
            if (x < off + 1.0 or x > off + m - 1.0 or
                    y < off + 1.0 or y > off + m - 1.0):
                if rng.random() < 0.38:
                    pts[idx][2] = (math.pi / 4.0 if rng.random() < 0.5
                                   else rng.uniform(-math.pi / 4.0,
                                                    math.pi / 4.0))
                    pts[idx][0] += rng.normal(0.0, 0.012)
                    pts[idx][1] += rng.normal(0.0, 0.012)
    if mode > 0 and pts and rng.random() < 0.35:
        k = min(len(pts), max(1, r + 2))
        boundary = []
        for idx, p in enumerate(pts):
            x, y, _ = p
            if (x < off + 1.0 or x > off + m - 1.0 or
                    y < off + 1.0 or y > off + m - 1.0):
                boundary.append(idx)
        if boundary:
            rng.shuffle(boundary)
            keep = [p for i, p in enumerate(pts) if i not in set(boundary[:k])]
            pts = keep
    need = n - len(pts)
    if need < 0:
        pts = pts[:n]
        need = 0
    # Add the required number of shell squares.
    for t in range(need):
        corner_mode = (t < 4 and rng.random() < 0.82)
        if corner_mode:
            cx = 0 if rng.random() < 0.5 else 1
            cy = 0 if rng.random() < 0.5 else 1
            if rng.random() < 0.72:
                ang = math.pi / 4.0
            else:
                ang = float(rng.choice([0.0, -math.pi / 4.0,
                                        rng.uniform(-math.pi / 4.0,
                                                    math.pi / 4.0)]))
            h = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
            x = h if cx == 0 else L - h
            y = h if cy == 0 else L - h
        else:
            side = int(rng.integers(0, 4))
            u = rng.random()
            if u < 0.55:
                ang = math.pi / 4.0
            elif u < 0.72:
                ang = 0.0
            elif u < 0.86:
                ang = -math.pi / 4.0
            else:
                ang = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
            h = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
            lo = h + 1e-7
            hi = max(lo, L - h - 1e-7)
            if side == 0:
                x = rng.uniform(lo, hi)
                y = L - h
            elif side == 1:
                x = rng.uniform(lo, hi)
                y = h
            elif side == 2:
                x = L - h
                y = rng.uniform(lo, hi)
            else:
                x = h
                y = rng.uniform(lo, hi)
        pts.append([x, y, ang])
    arr = np.asarray(pts[:n], dtype=float)
    return center_layout(wrap_angles(arr))


def notch_seed(n, rng, target):
    return shell_seed(n, rng, target, mode=1)


def rotate_subset(layout, rng):
    a = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    n = len(a)
    if n < 3:
        return perturb_layout(a, rng, 0.004, 0.03)
    k = max(2, min(n, int(rng.integers(2, max(3, min(n, int(0.55 * n)) + 1)))))
    seed = int(rng.integers(0, n))
    dx = a[:, 0] - a[seed, 0]
    dy = a[:, 1] - a[seed, 1]
    order = np.argsort(dx * dx + dy * dy)
    idx = order[:k]
    center = np.mean(a[idx, :2], axis=0)
    if rng.random() < 0.55:
        ang = float(rng.normal(0.0, 0.22))
    else:
        ang = float(rng.choice([-math.pi / 2.0, math.pi / 2.0,
                                math.pi / 4.0, -math.pi / 4.0]))
    c, s = math.cos(ang), math.sin(ang)
    rel = a[idx, :2] - center
    x = rel[:, 0].copy()
    y = rel[:, 1].copy()
    a[idx, 0] = center[0] + c * x - s * y
    a[idx, 1] = center[1] + s * x + c * y
    a[idx, 2] += ang
    a[idx, :2] += rng.normal(0.0, 0.015, (len(idx), 2))
    return wrap_angles(center_layout(a))


def hinge_candidate(layout, rng):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(a)
    if n < 3:
        return perturb_layout(a, rng, 0.005, 0.04)
    first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                   max_pairs=150000)
    if len(first) == 0:
        return perturb_layout(a, rng, 0.005, 0.04)
    th = a[:, 2]
    sep = _pair_terms(a[:, 0], a[:, 1], np.cos(th), np.sin(th),
                      first, second)[-1]
    pair_gap = np.min(sep, axis=1)
    contact = np.where(pair_gap < 0.28)[0]
    if len(contact) == 0:
        contact = np.argsort(pair_gap)[:min(10, len(pair_gap))]
    pick = int(contact[int(rng.integers(0, len(contact)))])
    i, j = int(first[pick]), int(second[pick])
    p_i, p_j = a[i, :2], a[j, :2]
    d = p_j - p_i
    norm = float(math.hypot(d[0], d[1]))
    if norm < 1e-9:
        return perturb_layout(a, rng, 0.005, 0.04)
    normal = d / norm
    mid = 0.5 * (p_i + p_j)
    proj = (a[:, :2] - mid) @ normal
    mask = proj >= 0.0
    if int(np.sum(mask)) < 2 or int(np.sum(mask)) > n - 2:
        mask = np.zeros(n, dtype=bool)
        mask[i] = True
    ang = float(rng.normal(0.0, 0.30))
    if abs(ang) < 0.03:
        ang = 0.07 * (1.0 if rng.random() < 0.5 else -1.0)
    c, s = math.cos(ang), math.sin(ang)
    rel = a[mask, :2] - mid
    a[mask, 0] = mid[0] + c * rel[:, 0] - s * rel[:, 1]
    a[mask, 1] = mid[1] + s * rel[:, 0] + c * rel[:, 1]
    a[mask, 2] += ang
    a[mask, :2] += rng.normal(0.0, 0.012, (int(np.sum(mask)), 2))
    return wrap_angles(center_layout(a))


def repair_to_target(n, seed, target, rng, effort=0):
    if time_left() < 0.10:
        return None
    try:
        arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    except Exception:
        return None
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    if target is not None and target > 1e-9:
        th = arr[:, 2]
        h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
        if np.any(h > 0.5 * float(target) + 1e-12):
            return None
    if is_overlap_free(arr, 5e-7):
        side = layout_side(arr)
        if target is None or side <= float(target) + 1e-6:
            return center_layout(arr), side

    for attempt in range(1 + int(effort)):
        if time_left() < 0.12:
            return None
        iters = (115 if n <= 220 else (85 if n <= 520 else 58))
        out = pbd_repair(arr, float(target), n, rng, iters=iters,
                         damp=0.68 + 0.14 * rng.random())
        if out is not None:
            return out
        if attempt < effort:
            arr = perturb_layout(arr, rng,
                                 pos_sigma=0.004 + 0.006 * rng.random(),
                                 ang_sigma=0.03 + 0.08 * rng.random(),
                                 frac=0.25)

    if time_left() < 0.14:
        return None
    first, second = neighbor_pairs(arr, radius=PAIR_RADIUS,
                                   max_pairs=420000)
    pen = 240.0 if n <= 140 else (170.0 if n <= 320 else 115.0)
    maxiter = 125 if n <= 160 else (90 if n <= 360 else 54)
    out, _, ov = direct_relax(arr, n, first, second,
                              penalty=pen, maxiter=maxiter)
    if ov > 8e-8 or not is_overlap_free(out, 5e-7):
        return None
    out = center_layout(wrap_angles(out))
    if target is None or layout_side(out) <= float(target) + 1e-6:
        return out, layout_side(out)
    first2, second2 = neighbor_pairs(out, radius=PAIR_RADIUS,
                                     max_pairs=420000)
    so = shrink_optimize(out, float(target), n, first2, second2,
                         maxiter=(78 if n <= 220 else (54 if n <= 500 else 38)))
    if so is not None and is_overlap_free(so, 5e-7):
        return center_layout(wrap_angles(so)), layout_side(so)
    p = pbd_repair(out, float(target), n, rng,
                   iters=(105 if n <= 300 else 60))
    if p is not None:
        return p
    return out, layout_side(out)


def direct_candidate(n, seed, rng, target=None, effort=0):
    if time_left() < 0.10:
        return None
    try:
        arr = center_layout(wrap_angles(np.asarray(seed, dtype=float)))
    except Exception:
        return None
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    first, second = neighbor_pairs(arr, radius=PAIR_RADIUS,
                                   max_pairs=420000)
    pen = 250.0 if n <= 140 else (180.0 if n <= 330 else 120.0)
    maxiter = 135 if n <= 170 else (95 if n <= 380 else 55)
    out, _, ov = direct_relax(arr, n, first, second,
                              penalty=pen, maxiter=maxiter)
    if ov > 8e-8 or not is_overlap_free(out, 5e-7):
        if effort > 0:
            t = (float(target) if target is not None
                 else max(1.0, layout_side(out) * 1.005))
            p = pbd_repair(out, t, n, rng,
                           iters=(90 if n <= 300 else 55))
            if p is None:
                return None
            out = p[0]
        else:
            return None
    out = center_layout(wrap_angles(out))
    if target is not None and target > 1e-9:
        if layout_side(out) > float(target) + 1e-6:
            first2, second2 = neighbor_pairs(out, radius=PAIR_RADIUS,
                                             max_pairs=420000)
            so = shrink_optimize(
                out, float(target), n, first2, second2,
                maxiter=(75 if n <= 220 else (52 if n <= 500 else 36))
            )
            if so is not None and is_overlap_free(so, 5e-7):
                out = center_layout(wrap_angles(so))
            else:
                p = pbd_repair(out, float(target), n, rng,
                               iters=(95 if n <= 300 else 55))
                if p is not None:
                    out = p[0]
    if is_overlap_free(out, 5e-7):
        return center_layout(wrap_angles(out))
    return None


def lp_solve(arr, n, rng, randomize=0.0):
    if time_left() < 0.04:
        return None
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if n <= 230:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=LP_RADIUS,
                                       max_pairs=380000)
        if len(first) == 0:
            return None
    P = len(first)
    if P == 0:
        return center_layout(a), layout_side(a)
    th = a[:, 2]
    c, s = np.cos(th), np.sin(th)
    axes, _, _, _, _, _, hi, hj, dot_d, sep = _pair_terms(
        a[:, 0], a[:, 1], c, s, first, second
    )
    sval = -sep
    valid = sval >= -1e-7
    if randomize > 0.0 and rng is not None and rng.random() < randomize:
        scores = rng.random(sval.shape)
        scores[~valid] = -1.0e9
        k = np.argmax(scores, axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sval[all_invalid], axis=1)
    else:
        sval_valid = np.where(valid, sval, np.inf)
        k = np.argmin(sval_valid, axis=1)
        all_invalid = ~np.any(valid, axis=1)
        if np.any(all_invalid):
            k[all_invalid] = np.argmax(sval[all_invalid], axis=1)

    idx = np.arange(P)
    a_sel = axes[idx, k]
    H_sel = (hi + hj)[idx, k]
    d_sel = dot_d[idx, k]
    sgn = np.where(d_sel >= 0.0, 1.0, -1.0)

    data = np.concatenate([
        -sgn * a_sel[:, 0],
        -sgn * a_sel[:, 1],
        sgn * a_sel[:, 0],
        sgn * a_sel[:, 1],
    ])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)),
                        shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)

    h = 0.5 * (np.abs(c) + np.abs(s))
    C = 4 * n
    data_c = np.empty(8 * n, dtype=float)
    row_c = np.empty(8 * n, dtype=int)
    col_c = np.empty(8 * n, dtype=int)
    b_c = np.empty(C, dtype=float)
    p = 0
    for i in range(n):
        hi_i = h[i]
        base = 4 * i
        # 2*x - S <= -2*h
        data_c[p] = 2.0
        row_c[p] = base
        col_c[p] = i
        p += 1
        data_c[p] = -1.0
        row_c[p] = base
        col_c[p] = 2 * n
        p += 1
        b_c[base] = -2.0 * hi_i

        # -2*x - S <= -2*h
        data_c[p] = -2.0
        row_c[p] = base + 1
        col_c[p] = i
        p += 1
        data_c[p] = -1.0
        row_c[p] = base + 1
        col_c[p] = 2 * n
        p += 1
        b_c[base + 1] = -2.0 * hi_i

        # 2*y - S <= -2*h
        data_c[p] = 2.0
        row_c[p] = base + 2
        col_c[p] = n + i
        p += 1
        data_c[p] = -1.0
        row_c[p] = base + 2
        col_c[p] = 2 * n
        p += 1
        b_c[base + 2] = -2.0 * hi_i

        # -2*y - S <= -2*h
        data_c[p] = -2.0
        row_c[p] = base + 3
        col_c[p] = n + i
        p += 1
        data_c[p] = -1.0
        row_c[p] = base + 3
        col_c[p] = 2 * n
        p += 1
        b_c[base + 3] = -2.0 * hi_i

    A_cont = coo_matrix((data_c, (row_c, col_c)),
                        shape=(C, 2 * n + 1))
    A = vstack([A_pair, A_cont]).tocsr()
    b = np.concatenate([b_pair, b_c])

    c_obj = np.zeros(2 * n + 1)
    c_obj[2 * n] = 1.0
    bounds_list = [(None, None)] * (2 * n) + [(0.0, None)]
    try:
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list,
                      method="highs")
    except Exception:
        return None
    if not res.success:
        return None

    new_arr = a.copy()
    new_arr[:, 0] = res.x[:n]
    new_arr[:, 1] = res.x[n:2 * n]
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


def lp_compact(arr, n, rng, rounds=2, randomize=0.0):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last = None
    for _ in range(int(rounds)):
        if time_left() < 0.10:
            break
        res = lp_solve(cur, n, rng, randomize=randomize)
        if res is None:
            break
        new, side = res
        last = new
        if is_overlap_free(new, 5e-7):
            return new, layout_side(new)
        cur = new
        randomize = 0.0
    if last is not None and is_overlap_free(last, 1e-6):
        return last, layout_side(last)
    return None


def write_output(nv, layout):
    key = str(nv)
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float)))
    except Exception:
        arr = center_layout(grid_layout(nv))

    res = certify_candidate(nv, arr)
    if res is None:
        g = center_layout(grid_layout(nv))
        res = certify_candidate(nv, g)
        if res is not None:
            arr = res[0]
        else:
            arr = g
    else:
        arr = res[0]

    merged = {}
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                merged = loaded
    except Exception:
        merged = {}

    if res is not None:
        side = res[1]
        old = merged.get(key)
        better = True
        if isinstance(old, list):
            old_res = certify_candidate(nv, old)
            if old_res is not None and old_res[1] <= side + 1e-12:
                better = False
        if better:
            merged[key] = arr.tolist()
    elif key not in merged:
        merged[key] = center_layout(grid_layout(nv)).tolist()

    try:
        INCUMBENTS.write_text(json.dumps(merged))
    except Exception:
        pass

    try:
        out = dict(merged)
        out[key] = center_layout(arr).tolist()
        RESULT.write_text(json.dumps(out))
    except Exception:
        try:
            RESULT.write_text(json.dumps({key: center_layout(arr).tolist()}))
        except Exception:
            pass


def main():
    if len(sys.argv) <= 1:
        return
    n = int(sys.argv[1])
    key = str(n)

    cached = {}
    if INCUMBENTS.exists():
        try:
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                cached = loaded
        except Exception:
            cached = {}

    rng = np.random.default_rng()
    best_layout = None
    best_side = float("inf")

    if key in cached:
        res = certify_candidate(n, cached[key])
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
        write_output(n, best_layout if len(best_layout) == n
                     else grid_layout(n))
        return

    m = math.isqrt(n)
    r = n - m * m
    if r == 0 and m * m == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    try:
        write_output(n, best_layout)
    except Exception:
        pass

    deadline = START_TIME + TIME_LIMIT - 0.52
    lower = math.sqrt(float(n))

    def accept(cand):
        nonlocal best_layout, best_side
        if cand is None or time_left() < 0.02:
            return False
        res = certify_candidate(n, cand)
        if res is None:
            return False
        arr, side = res
        improved = False
        if side < best_side - 1e-12:
            if time_left() > 0.14 and n <= 700:
                try:
                    rot = best_global_rotation(
                        arr, coarse=(48 if n <= 420 else 32),
                        fine=(12 if n <= 420 else 7)
                    )
                    r2 = certify_candidate(n, rot)
                    if r2 is not None and r2[1] < side - 1e-12:
                        arr, side = r2
                except Exception:
                    pass
            best_layout, best_side = arr, side
            improved = True
        return improved

    try:
        if time_left() > 0.60:
            rot = best_global_rotation(
                best_layout,
                coarse=(90 if n <= 420 else 56),
                fine=(26 if n <= 420 else 14)
            )
            accept(rot)
    except Exception:
        pass

    seeds = [best_layout.copy()]

    # Structural near-square shell/notch search.
    if r > 0 and m >= 2 and time_left() > 4.80:
        targets = []
        for d in (0.16, 0.25, 0.34, 0.414, 0.52, 0.65, 0.82,
                  1.00, 1.22, 1.46):
            L = m + d
            if L > lower - 0.02:
                targets.append(L)
        for f in (0.008, 0.015, 0.025, 0.040):
            targets.append(max(lower + 1e-5, best_side * (1.0 - f)))
        if best_side > lower + 1e-6:
            targets.append(lower + 0.28 * (best_side - lower))
        targets = sorted(set(round(float(x), 7) for x in targets
                             if x > 0.0 and x < best_side + 0.90))

        max_trials = (3 if n <= 180 else (2 if n <= 520 else 1))
        shell_end = min(deadline, time.time() + (2.35 if n <= 520 else 1.70))
        for L in targets:
            if time_left() < 4.55 or time.time() > shell_end:
                break
            for trial in range(max_trials):
                if time_left() < 4.40 or time.time() > shell_end:
                    break
                try:
                    if (trial % 2 == 1) or (n >= 90 and trial == 2):
                        seed = notch_seed(n, rng, L)
                    else:
                        seed = shell_seed(n, rng, L, mode=(trial > 0))
                except Exception:
                    seed = grid_layout(n)
                if len(seed) != n:
                    continue
                seeds.append(seed)
                res = repair_to_target(n, seed, L, rng,
                                       effort=(1 if n <= 240 else 0))
                if res is not None:
                    accept(res[0])
                if time_left() < 4.20 or time.time() > shell_end:
                    break
                if L < best_side * 1.04:
                    cand = direct_candidate(n, seed, rng, target=L * 0.997,
                                            effort=0)
                    if cand is not None:
                        accept(cand)
                if n <= 340 and time_left() > 4.30:
                    lpr = lp_compact(seed, n, rng, rounds=1,
                                     randomize=0.28)
                    if lpr is not None:
                        accept(lpr[0])

    # A few shelf/random seeds early.
    if time_left() > 3.90:
        for _ in range(5 if n <= 420 else 3):
            if time_left() < 3.70:
                break
            try:
                start = shelf_seed(n, rng, ref_side=best_side)
            except Exception:
                continue
            seeds.append(start)
            res = repair_to_target(n, start,
                                   max(lower + 1e-5, best_side * 0.998),
                                   rng, effort=0)
            if res is not None:
                accept(res[0])
            if time_left() < 3.55:
                break
            try:
                start = lattice_seed(n, max(lower * 1.01,
                                            best_side * 1.005), rng)
            except Exception:
                continue
            seeds.append(start)
            cand = direct_candidate(n, start, rng,
                                    target=max(lower + 1e-5,
                                               best_side * 0.995),
                                    effort=0)
            if cand is not None:
                accept(cand)

    if n <= 380 and time_left() > 2.95:
        try:
            lpr = lp_compact(best_layout, n, rng, rounds=2,
                             randomize=0.0)
            if lpr is not None:
                accept(lpr[0])
        except Exception:
            pass

    current = best_layout.copy()
    current_side = best_side
    step = 0.008
    fails = 0
    attempt = 0
    max_attempts = 340 if n <= 220 else (250 if n <= 580 else 170)

    while (time_left() > 0.58 and time.time() < deadline
           and attempt < max_attempts):
        attempt += 1
        if attempt % 7 == 0:
            gap = max(1e-7, best_side - lower)
            fracs = (0.018, 0.040, 0.080, 0.150, 0.270, 0.430, 0.620)
            target = best_side - gap * fracs[attempt % len(fracs)]
        else:
            target = current_side * (1.0 - step)
        target = max(lower + 1e-6, target)
        if target >= current_side:
            target = current_side * (1.0 - 1e-4)
        if target <= 1e-8:
            target = lower + 1e-6

        mode = int(rng.integers(0, 100))
        cand = None
        try:
            if mode < 18:
                start = perturb_layout(
                    current, rng,
                    pos_sigma=(0.002 + 0.010 / math.sqrt(n + 1.0)) *
                    (0.5 + rng.random()),
                    ang_sigma=0.018 + 0.080 * rng.random(),
                    frac=0.10 + 0.22 * rng.random()
                )
                cand = direct_candidate(n, start, rng, target=target,
                                        effort=0)
            elif mode < 38:
                start = perturb_layout(
                    current, rng,
                    pos_sigma=0.0015 + 0.009 * rng.random(),
                    ang_sigma=0.015 + 0.090 * rng.random(),
                    frac=0.08 + 0.30 * rng.random()
                )
                res = repair_to_target(n, start, target, rng, effort=1)
                if res is not None:
                    cand = res[0]
            elif mode < 52:
                first, second = neighbor_pairs(current,
                                               radius=PAIR_RADIUS,
                                               max_pairs=420000)
                out = shrink_optimize(
                    current, target, n, first, second,
                    maxiter=(80 if n <= 220 else (55 if n <= 520 else 38))
                )
                if out is not None:
                    cand = out
            elif mode < 66:
                start = shelf_seed(n, rng, ref_side=best_side)
                res = repair_to_target(n, start, target, rng, effort=0)
                if res is not None:
                    cand = res[0]
                else:
                    cand = direct_candidate(n, start, rng, target=target,
                                            effort=0)
            elif mode < 78:
                L = max(m + 0.12, min(best_side * 1.02,
                                      target * (1.004 + 0.012 * rng.random())))
                start = (notch_seed(n, rng, L) if (rng.random() < 0.55)
                         else shell_seed(n, rng, L, mode=1))
                res = repair_to_target(n, start, L, rng, effort=0)
                if res is not None:
                    cand = res[0]
            elif mode < 88:
                start = (rotate_subset(current, rng)
                         if rng.random() < 0.52
                         else hinge_candidate(current, rng))
                res = repair_to_target(n, start, target, rng, effort=0)
                if res is not None:
                    cand = res[0]
                else:
                    cand = direct_candidate(n, start, rng, target=target,
                                            effort=0)
            elif mode < 95 and n <= 430 and time_left() > 1.00:
                lpr = lp_compact(current, n, rng, rounds=2,
                                 randomize=0.18)
                if lpr is not None:
                    cand0 = lpr[0]
                    if layout_side(cand0) > target + 1e-6:
                        first2, second2 = neighbor_pairs(
                            cand0, radius=PAIR_RADIUS, max_pairs=420000
                        )
                        so = shrink_optimize(
                            cand0, target, n, first2, second2,
                            maxiter=(64 if n <= 240 else 42)
                        )
                        if so is not None and is_overlap_free(so, 5e-7):
                            cand0 = so
                    cand = cand0
            else:
                side_hint = max(lower * 1.012, current_side * 1.003)
                if rng.random() < 0.55:
                    start = shelf_seed(n, rng, ref_side=side_hint)
                else:
                    start = lattice_seed(n, side_hint, rng)
                res = repair_to_target(n, start, target, rng, effort=0)
                if res is not None:
                    cand = res[0]
                else:
                    cand = direct_candidate(n, start, rng, target=target,
                                            effort=0)
        except Exception:
            cand = None

        if cand is not None:
            if (n <= 280 and time_left() > 0.90
                    and rng.random() < 0.10):
                try:
                    lpr = lp_compact(cand, n, rng, rounds=1,
                                     randomize=0.0)
                    if lpr is not None:
                        cand = lpr[0]
                except Exception:
                    pass
            res = certify_candidate(n, cand)
            if res is not None:
                arr, side = res
                if side < best_side - 1e-12:
                    accept(arr)
                    current = best_layout.copy()
                    current_side = best_side
                    seeds.append(current.copy())
                    step = min(0.050, max(0.004, step * 1.28))
                    fails = 0
                else:
                    if (side <= current_side * (1.0 + 0.0025)
                            and side < best_side * 1.045):
                        current = arr.copy()
                        current_side = side
                        step = min(0.050, max(0.003, step))
                    else:
                        fails += 1
                        step *= 0.935
            else:
                fails += 1
                step *= 0.90
        else:
            fails += 1
            step *= 0.88

        if step < 1e-6:
            step = 0.004
        if fails > 30:
            if rng.random() < 0.55 and r > 0:
                L = max(m + 0.14,
                        best_side * (0.996 + 0.010 * rng.random()))
                current = (notch_seed(n, rng, L) if rng.random() < 0.5
                           else shell_seed(n, rng, L, mode=1))
            elif rng.random() < 0.55:
                current = shelf_seed(n, rng, ref_side=best_side)
            else:
                current = perturb_layout(best_layout, rng,
                                         pos_sigma=0.005,
                                         ang_sigma=0.04,
                                         frac=0.20)
            current_side = layout_side(current)
            step = 0.004 + 0.012 * rng.random()
            fails = 0

    # Final polishing.
    polish_deadline = START_TIME + TIME_LIMIT - 0.22
    for _ in range(3):
        if time_left() < 0.34 or time.time() > polish_deadline:
            break
        before = best_side
        try:
            rot = best_global_rotation(
                best_layout,
                coarse=(72 if n <= 420 else 48),
                fine=(18 if n <= 420 else 10)
            )
            accept(rot)
        except Exception:
            pass
        if n <= 420 and time_left() > 0.48:
            try:
                lpr = lp_compact(best_layout, n, rng, rounds=2,
                                 randomize=0.0)
                if lpr is not None:
                    accept(lpr[0])
            except Exception:
                pass
        if time_left() > 0.44:
            target = max(lower + 1e-6, best_side * (1.0 - 0.0015))
            try:
                first, second = neighbor_pairs(best_layout,
                                               radius=PAIR_RADIUS,
                                               max_pairs=420000)
                out = shrink_optimize(
                    best_layout, target, n, first, second,
                    maxiter=(75 if n <= 220 else (52 if n <= 520 else 36))
                )
                if out is not None:
                    accept(out)
            except Exception:
                pass
        if best_side >= before - 1e-12:
            break

    try:
        if time_left() > 0.18:
            rot = best_global_rotation(
                best_layout,
                coarse=(110 if n <= 360 else 64),
                fine=(28 if n <= 360 else 15)
            )
            accept(rot)
    except Exception:
        pass

    final = center_layout(wrap_angles(np.asarray(best_layout, dtype=float)))
    res = certify_candidate(n, final)
    if res is not None:
        final = center_layout(res[0])

    write_output(n, final)


if __name__ == "__main__":
    main()
