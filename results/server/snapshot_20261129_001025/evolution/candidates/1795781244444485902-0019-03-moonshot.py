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

TIME_LIMIT = 8.05
START_TIME = time.time()

CHECK_RADIUS = 1.80
OPT_RADIUS = 2.80

LAYOUTS = {}
SIDE_CACHE = {}
LAYOUT_CACHE = {}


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


def best_global_rotation(layout, coarse=96, fine=24):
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
    for a in np.linspace(best_angle - span, best_angle + span,
                         max(4, int(fine)), endpoint=True):
        s = rotated_side(arr, float(a))
        if s < best_side - 1e-13:
            best_side, best_angle = s, float(a)
    return rotate_layout(arr, best_angle)


def grid_layout(n):
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    w = math.isqrt(n - 1) + 1
    arr = np.array([[i % w + 0.5, i // w + 0.5, 0.0]
                    for i in range(n)], dtype=float)
    return center_layout(arr)


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=70000):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    if n <= 24:
        return np.triu_indices(n, 1)
    try:
        pairs = cKDTree(np.ascontiguousarray(a[:, :2])).query_pairs(
            r=float(radius), output_type="ndarray"
        )
    except Exception:
        return np.array([], dtype=int), np.array([], dtype=int)
    if pairs is None or len(pairs) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    if len(pairs) > max_pairs:
        d = a[pairs[:, 0], :2] - a[pairs[:, 1], :2]
        dd = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        pairs = pairs[np.argsort(dd)[:max_pairs]]
    return (np.ascontiguousarray(pairs[:, 0]),
            np.ascontiguousarray(pairs[:, 1]))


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


def max_overlap(layout, first=None, second=None):
    a = np.asarray(layout, dtype=float)
    if len(a) <= 1:
        return -1.0
    if first is None or second is None:
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                       max_pairs=90000)
    if len(first) == 0:
        return -1.0
    th = a[:, 2]
    sep = _pair_terms(a[:, 0], a[:, 1], np.cos(th), np.sin(th),
                      first, second)[-1]
    return float(np.max(np.min(sep, axis=1)))


def is_overlap_free(layout, radius=CHECK_RADIUS, tol=1e-7):
    a = np.asarray(layout, dtype=float)
    n = len(a)
    if n <= 1:
        return True
    f, s = neighbor_pairs(a, radius=radius, max_pairs=90000)
    if len(f) == 0:
        return True
    return bool(max_overlap(a, f, s) <= tol)


def certify_candidate(n, cand):
    try:
        arr = center_layout(wrap_angles(np.asarray(cand, dtype=float)))
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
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


def lp_solve(arr, n, rng, randomize=0.0, all_pairs=None):
    a = np.asarray(arr, dtype=float)
    if len(a) != n or not np.all(np.isfinite(a)):
        return None
    if n <= 1:
        return center_layout(a), layout_side(a)
    if time_left() <= 0.24:
        return None
    if all_pairs is None:
        all_pairs = (n <= 320)
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS,
                                       max_pairs=80000)
        if len(first) == 0:
            if n <= 420:
                first, second = np.triu_indices(n, 1)
            else:
                return None
    P = len(first)
    if P == 0:
        return center_layout(a), layout_side(a)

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
    sep = np.abs(dot_d) - H
    valid = sep >= -1e-7

    if randomize > 0.0 and rng is not None and rng.random() < randomize:
        scores = rng.random(sep.shape)
        scores[~valid] = -1e9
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

    data = np.concatenate([
        -sgn * a_sel[:, 0],
        -sgn * a_sel[:, 1],
        sgn * a_sel[:, 0],
        sgn * a_sel[:, 1],
    ])
    row_idx = np.tile(np.arange(P), 4)
    col_idx = np.concatenate([first, first + n, second, second + n])
    A_pair = coo_matrix((data, (row_idx, col_idx)), shape=(P, 2 * n + 1))
    b_pair = -(H_sel + 1e-8)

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
    if time_left() <= 0.18:
        return None
    try:
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list,
                      method="highs")
    except Exception:
        return None
    if not res.success:
        return None

    new_x = res.x[:n]
    new_y = res.x[n:2 * n]
    new_arr = a.copy()
    new_arr[:, 0] = new_x
    new_arr[:, 1] = new_y
    new_arr = center_layout(wrap_angles(new_arr))
    return new_arr, layout_side(new_arr)


def lp_compact(arr, n, rng, randomize=0.0, max_outer=2):
    cur = center_layout(wrap_angles(np.asarray(arr, dtype=float)))
    if len(cur) != n or not np.all(np.isfinite(cur)):
        return None
    last_valid = None
    for _ in range(max_outer):
        if time_left() < 0.16:
            break
        res = lp_solve(cur, n, rng, randomize=randomize,
                       all_pairs=(n <= 320))
        if res is None:
            break
        new, side = res
        if is_overlap_free(new, tol=1e-7):
            return new, side
        cur = new
        last_valid = new
    if last_valid is not None and is_overlap_free(last_valid, tol=1e-7):
        return last_valid, layout_side(last_valid)
    return None


def perturb_layout(layout, rng, pos_sigma, ang_sigma):
    a = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(a)
    a[:, :2] += rng.normal(0.0, pos_sigma, (n, 2))
    a[:, 2] += rng.normal(0.0, ang_sigma, n)
    return wrap_angles(center_layout(a))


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
        h_a = 0.5 * (np.sign(duj_i) * (apx * c_j + apy * s_j) +
                     np.sign(dvj_i) * (apx * (-s_j) + apy * c_j))
        ap_d = apx * dd[:, 0] + apy * dd[:, 1]
        np.add.at(gth, first[ii], cf * (h_a - ss * ap_d))
        np.add.at(gth, second[ii],
                  cf * 0.5 * (np.sign(duj_i) * dvj_i -
                              np.sign(dvj_i) * duj_i))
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
        np.add.at(gth, first[jj],
                  cf * 0.5 * (np.sign(du_i) * dv_i -
                              np.sign(dv_i) * du_i))
    return energy


def direct_energy_grad(flat, n, first, second, penalty):
    sq = flat.reshape(n, 3)
    x, y, th = sq[:, 0], sq[:, 1], sq[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    h_prime = 0.5 * (-np.sign(c) * s + np.sign(s) * c)
    xmin, xmax = x - h, x + h
    ymin, ymax = y - h, y + h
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
        energy = _add_overlap_grad(gx, gy, gth, x, y, c, s,
                                   first, second, penalty, energy)
    grad = np.empty(3 * n)
    grad[0::3], grad[1::3], grad[2::3] = gx, gy, gth
    return energy, grad


def direct_relax(layout, n, first, second, penalty=80.0, maxiter=140):
    arr = center_layout(np.asarray(layout, dtype=float))
    if n <= 0:
        return arr, 0.0, -1.0
    if n <= 1:
        return arr, layout_side(arr), -1.0
    if time_left() <= 0.05:
        return arr, layout_side(arr), 1.0
    if n > 1500:
        maxiter = min(int(maxiter), 30)
    elif n > 900:
        maxiter = min(int(maxiter), 50)
    limit = max(5.0, math.sqrt(n) * 1.8 + 2.0)
    x0 = arr.ravel().copy()
    x0[0::3] = np.clip(x0[0::3], -limit, limit)
    x0[1::3] = np.clip(x0[1::3], -limit, limit)
    x0[2::3] = np.clip(x0[2::3], -np.pi / 4.0, np.pi / 4.0)
    try:
        res = minimize(
            direct_energy_grad, x0, args=(n, first, second, float(penalty)),
            method="L-BFGS-B", jac=True,
            bounds=[(-limit, limit), (-limit, limit),
                    (-np.pi / 4.0, np.pi / 4.0)] * n,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10,
                     "maxls": 40, "maxcor": 20},
        )
        out = wrap_angles(center_layout(
            np.asarray(res.x, dtype=float).reshape(n, 3)
        ))
        ov = max_overlap(out, first, second) if (n > 1 and len(first)) else -1.0
        return out, layout_side(out), float(ov)
    except Exception:
        return arr, layout_side(arr), 1.0


def pbd_repair(layout, target_side, n, first, second, rng=None,
               iters=120, damp=0.72, shake=0.003, soft=False):
    if n <= 1 or target_side <= 1e-9:
        return None
    if time_left() <= 0.05:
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
    for it_no in range(int(iters)):
        if (it_no & 3) == 0 and time_left() <= 0.06:
            return None
        th = arr[:, 2]
        c, s = np.cos(th), np.sin(th)
        h = 0.5 * (np.abs(c) + np.abs(s))
        lo, hi = -half + h, half - h
        if soft:
            mid = 0.5 * (lo + hi)
            wid = np.maximum(0.5 * (hi - lo), 0.0)
            arr[:, 0] = np.clip(arr[:, 0], mid - wid, mid + wid)
            arr[:, 1] = np.clip(arr[:, 1], mid - wid, mid + wid)
        else:
            if np.any(lo > hi + 1e-12):
                return None
            arr[:, 0] = np.clip(arr[:, 0], lo, hi)
            arr[:, 1] = np.clip(arr[:, 1], lo, hi)
        if len(first) == 0:
            break
        axes, delta, _, _, _, _, _, _, _, sep = _pair_terms(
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
            if n > 24 and time_left() > 0.25:
                f_new, s_new = neighbor_pairs(arr, radius=OPT_RADIUS,
                                              max_pairs=60000)
                if len(f_new):
                    first, second = f_new, s_new
            if n <= 120 and rng.random() < 0.32:
                kk = max(1, min(n, int(0.08 * n) + 1))
                pick = rng.choice(n, size=kk, replace=False)
                arr[pick, 2] += rng.choice(
                    [-math.pi / 2.0, -math.pi / 4.0,
                     math.pi / 4.0, math.pi / 2.0], size=kk
                )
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
    if soft:
        return wrap_angles(center_layout(arr))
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


def repair_chain(layout, target_side, n, first, second, rng, iters=130):
    out = pbd_repair(layout, target_side, n, first, second, rng, iters=iters)
    if out is not None:
        return out
    if time_left() <= 0.10:
        return None
    soft = pbd_repair(layout, target_side, n, first, second, rng,
                      iters=max(32, iters // 2), soft=True)
    if soft is None:
        return None
    f2, s2 = neighbor_pairs(soft, radius=OPT_RADIUS + 0.4, max_pairs=60000)
    if len(f2) == 0 and n > 1:
        f2, s2 = np.triu_indices(n, 1)
    return pbd_repair(soft, target_side, n, f2, s2, rng,
                      iters=max(55, iters // 2))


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


def cluster_perturb(layout, rng, strength=1.0):
    arr = center_layout(np.asarray(layout, dtype=float)).copy()
    n = len(arr)
    if n <= 1:
        return arr
    k = int(rng.integers(2, max(3, n // 3) + 1))
    idx = rng.choice(n, size=min(n, k), replace=False)
    ang = float(rng.choice([-math.pi / 2.0, -math.pi / 4.0,
                            math.pi / 4.0, math.pi / 2.0]))
    ang += float(rng.normal(0.0, 0.05))
    piv = arr[idx, :2].mean(axis=0)
    c, s = math.cos(ang), math.sin(ang)
    x = arr[idx, 0] - piv[0]
    y = arr[idx, 1] - piv[1]
    arr[idx, 0] = c * x - s * y + piv[0]
    arr[idx, 1] = s * x + c * y + piv[1]
    arr[idx, 2] += ang
    arr[idx, :2] += rng.normal(0.0, 0.012 * strength, (len(idx), 2))
    arr[idx, 2] += rng.normal(0.0, 0.025 * strength, len(idx))
    return wrap_angles(center_layout(arr))


def _staggered_row_indices(R, cnt, mode, rng):
    if cnt <= 0 or R <= 0:
        return []
    cnt = min(int(cnt), int(R))
    if mode == 0:
        return list(range(cnt))
    if mode == 1:
        return list(range(R - cnt, R))
    if mode == 2:
        idx = sorted(set(min(R - 1, int((i + 0.5) * R / cnt))
                          for i in range(cnt)))
        if len(idx) < cnt:
            for i in range(R):
                if i not in idx:
                    idx.append(i)
                    if len(idx) == cnt:
                        break
        return sorted(idx)
    if mode == 3:
        start = max(0, (R - cnt) // 2)
        return list(range(start, min(R, start + cnt)))
    if rng is None:
        return list(range(cnt))
    return sorted(int(v) for v in rng.choice(R, size=cnt, replace=False))


def staggered_seed(n, mode=0, rng=None, R=None):
    if n <= 1:
        return None
    if R is not None:
        R = int(R)
        if R < 1 or R > n:
            return None
        base = n // R
        extra = n % R
        if base < 1:
            return None
        rows = [base] * R
        if extra > 0:
            idx = _staggered_row_indices(R, extra, mode, rng)
            for i in idx:
                rows[i] += 1
    else:
        k = math.isqrt(n)
        if k * k == n:
            return None
        r = n - k * k
        if r <= k:
            R, base, add = k, k, r
        else:
            K = k + 1
            q = K * K - n
            if q <= 0 or q > K:
                return None
            R, base, add = K, K, -q
        rows = [base] * R
        if add > 0:
            idx = _staggered_row_indices(R, add, mode, rng)
            for i in idx:
                rows[i] += 1
        elif add < 0:
            idx = _staggered_row_indices(R, -add, mode, rng)
            for i in idx:
                rows[i] -= 1
    if sum(rows) != n or any(L <= 0 for L in rows):
        return None
    W = max(rows)
    H = R
    parts = []
    for i, L in enumerate(rows):
        if mode == 1:
            off = -0.5 * (W - 1)
        elif mode == 2:
            off = 0.5 * (W - 1) - (L - 1)
        elif mode == 3:
            if i % 2 == 0:
                off = -0.5 * (W - 1)
            else:
                off = 0.5 * (W - 1) - (L - 1)
        else:
            span = max(0.0, float(W - L))
            off = -0.5 * (L - 1)
            if mode == 4:
                if rng is not None and span > 1e-12:
                    off += float(rng.uniform(-0.45, 0.45)) * span
            elif mode == 5:
                if span > 1e-12:
                    off += (0.35 if i % 2 == 0 else -0.35) * span
        y = i + 0.5 - 0.5 * H
        xs = off + np.arange(L, dtype=float)
        block = np.zeros((L, 3), dtype=float)
        block[:, 0] = xs
        block[:, 1] = y
        parts.append(block)
    if not parts:
        return None
    arr = center_layout(np.vstack(parts))
    if len(arr) != n or not np.all(np.isfinite(arr)):
        return None
    return wrap_angles(arr)


def staggered_repack(n, rng, target_side=None, mode=0, maxiter=100):
    if time_left() <= 0.08:
        return None
    seed = staggered_seed(n, mode, rng)
    if seed is None or len(seed) != n or not np.all(np.isfinite(seed)):
        return None
    seed = center_layout(wrap_angles(seed))
    if not is_overlap_free(seed, tol=1e-8):
        return None
    side0 = layout_side(seed)
    if side0 <= 1e-9:
        return None
    best = None
    f0, s0 = neighbor_pairs(seed, radius=OPT_RADIUS + 0.8, max_pairs=90000)
    if n > 1 and len(f0) == 0:
        f0, s0 = neighbor_pairs(seed, radius=OPT_RADIUS + 1.8,
                                max_pairs=90000)
    if time_left() > 0.10:
        try:
            out, sd, ov = direct_relax(seed, n, f0, s0, penalty=210.0,
                                       maxiter=max(45, int(maxiter)))
        except Exception:
            out, sd, ov = None, float("inf"), 1.0
        if out is not None and ov <= 1e-7 and is_overlap_free(out):
            best = (center_layout(wrap_angles(out)), float(layout_side(out)))
    if target_side is not None and target_side > 1e-9 and time_left() > 0.12:
        goal = float(target_side)
        if goal < side0 * 0.9995:
            scale = goal / side0
            b = seed.copy()
            b[:, 0] *= scale
            b[:, 1] *= scale
            b = center_layout(wrap_angles(b))
            f1, s1 = neighbor_pairs(b, radius=OPT_RADIUS + 0.9,
                                    max_pairs=90000)
            if n > 1 and len(f1) == 0:
                f1, s1 = f0, s0
            if time_left() > 0.12:
                try:
                    cand = repair_chain(b, goal, n, f1, s1, rng,
                                        iters=min(165, max(60, int(maxiter) + 25)))
                except Exception:
                    cand = None
                if cand is not None and is_overlap_free(cand[0]):
                    sd = layout_side(cand[0])
                    if best is None or sd < best[1] - 1e-12:
                        best = (center_layout(wrap_angles(cand[0])), float(sd))
            if time_left() > 0.12:
                try:
                    out, sd, ov = direct_relax(b, n, f1, s1, penalty=190.0,
                                               maxiter=max(45, int(maxiter)))
                except Exception:
                    out, sd, ov = None, float("inf"), 1.0
                if out is not None and ov <= 1e-7 and is_overlap_free(out):
                    sd = layout_side(out)
                    if best is None or sd < best[1] - 1e-12:
                        best = (center_layout(wrap_angles(out)), float(sd))
    if best is not None and target_side is not None and time_left() > 0.15:
        goal = min(float(target_side), best[1] * 0.997)
        if goal < best[1] - 1e-9:
            f2, s2 = neighbor_pairs(best[0], radius=OPT_RADIUS + 0.5,
                                    max_pairs=90000)
            if n > 1 and len(f2) == 0:
                f2, s2 = f0, s0
            try:
                cand = repair_chain(best[0], goal, n, f2, s2, rng, iters=115)
            except Exception:
                cand = None
            if cand is not None and is_overlap_free(cand[0]):
                sd = layout_side(cand[0])
                if sd < best[1] - 1e-12:
                    best = (center_layout(wrap_angles(cand[0])), float(sd))
    return best


def _deflate_removal(k, q, rng, mode):
    allcells = [(r, c) for r in range(k) for c in range(k)]
    if q <= 0:
        return set()
    if q >= k * k:
        return set(allcells)
    if mode == 0:
        best = None
        for w in range(1, k + 1):
            h = (q + w - 1) // w
            if h <= k and w * h >= q:
                score = (w * h - q) + 0.02 * abs(w - h)
                if best is None or score < best[0]:
                    best = (score, w, h)
        if best is None:
            return set(allcells[:q])
        _, w, h = best
        r0 = max(0, (k - h) // 2)
        c0 = max(0, (k - w) // 2)
        rect = [(r, c) for r in range(r0, min(k, r0 + h))
                for c in range(c0, min(k, c0 + w))]
        rect.sort(key=lambda rc: (abs(rc[0] - (k - 1) / 2.0) +
                                  abs(rc[1] - (k - 1) / 2.0)))
        return set(rect[:q])
    if mode == 1:
        best = None
        for w in range(1, k + 1):
            h = (q + w - 1) // w
            if h <= k and w * h >= q:
                score = (w * h - q) + 0.02 * abs(w - h)
                if best is None or score < best[0]:
                    best = (score, w, h)
        if best is None:
            return set(allcells[:q])
        _, w, h = best
        corner = int(rng.integers(0, 4))
        r0 = 0 if corner < 2 else k - h
        c0 = 0 if corner % 2 == 0 else k - w
        rect = [(r, c) for r in range(r0, min(k, r0 + h))
                for c in range(c0, min(k, c0 + w))]
        rect.sort(key=lambda rc: ((rc[0] - r0) ** 2 + (rc[1] - c0) ** 2))
        return set(rect[:q])
    if mode == 2:
        rem = set()
        row = int(rng.integers(0, k))
        for c in range(k):
            rem.add((row, c))
        if q > k:
            row2 = (row + 1) % k
            need = q - k
            cols = list(rng.permutation(k)[:min(k, need)])
            for c in cols:
                rem.add((row2, int(c)))
        if len(rem) > q:
            rem = set(list(rem)[:q])
        while len(rem) < q:
            rem.add(allcells[int(rng.integers(0, len(allcells)))])
        return rem
    if mode == 3:
        rem = set()
        start = (int(rng.integers(0, k)), int(rng.integers(0, k)))
        frontier = [start]
        while len(rem) < q and frontier:
            idx = int(rng.integers(0, len(frontier)))
            cur = frontier.pop(idx)
            if cur in rem:
                continue
            rem.add(cur)
            r, c = cur
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if (0 <= rr < k and 0 <= cc < k and
                        (rr, cc) not in rem and (rr, cc) not in frontier):
                    frontier.append((rr, cc))
        while len(rem) < q:
            rem.add(allcells[int(rng.integers(0, len(allcells)))])
        return rem
    cells = allcells[:]
    if rng.random() < 0.5:
        cells.sort(key=lambda rc: abs((rc[0] - rc[1]) - (k - 1) / 2.0))
    else:
        rng.shuffle(cells)
    return set(cells[:q])


def deflate_repack(n, rng, target_side=None, mode=None, maxiter=100):
    if n <= 1:
        return None
    k = math.isqrt(n - 1) + 1
    if k * k == n:
        return None
    q = k * k - n
    if q <= 0 or q >= k * k:
        return None
    if mode is None:
        mode = int(rng.integers(0, 5))
    rem = _deflate_removal(k, q, rng, int(mode))
    if len(rem) != q:
        return None
    cells = [(r, c) for r in range(k) for c in range(k) if (r, c) not in rem]
    if len(cells) != n:
        return None
    arr = np.array([[c + 0.5, r + 0.5, 0.0] for r, c in cells], dtype=float)
    arr = center_layout(arr)
    if n <= 140:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(arr, radius=4.6, max_pairs=90000)
    if len(first) == 0:
        return None
    out, sd, ov = direct_relax(arr, n, first, second, penalty=190.0,
                               maxiter=max(60, int(maxiter)))
    if not np.all(np.isfinite(out)):
        return None
    best = None
    if ov <= 1e-7 and is_overlap_free(out):
        best = (center_layout(wrap_angles(out)), float(layout_side(out)))
        if target_side is not None and best[1] <= float(target_side) + 1e-9:
            return best
    if n <= 650 and time_left() > 0.28:
        lp = lp_compact(out, n, rng, randomize=0.0, max_outer=1)
        if lp is not None and is_overlap_free(lp[0]):
            if best is None or lp[1] < best[1] - 1e-12:
                best = (center_layout(wrap_angles(lp[0])), float(lp[1]))
    goals = []
    if target_side is not None and target_side > 1e-9:
        goals.append(float(target_side))
    if best is not None:
        goals.append(max(1e-9, best[1] * 0.997))
        goals.append(max(1e-9, best[1] * 0.985))
    goals.append(max(1e-9, k * 0.985))
    goals = sorted(set(goals))
    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=90000)
    if len(f2) == 0:
        return best
    for goal in goals:
        if time_left() < 0.30:
            break
        if best is not None and best[1] <= goal + 1e-9:
            continue
        cand = repair_chain(out, goal, n, f2, s2, rng,
                            iters=min(150, max(50, int(maxiter))))
        if cand is not None and is_overlap_free(cand[0]):
            if best is None or cand[1] < best[1] - 1e-12:
                best = (center_layout(wrap_angles(cand[0])), float(cand[1]))
    return best


def _norm_block(arr, m):
    arr = wrap_angles(np.asarray(arr, dtype=float).copy())
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != m or
            not np.all(np.isfinite(arr))):
        return None
    minx, maxx, miny, maxy = bounds(arr)
    w, h = maxx - minx, maxy - miny
    if w <= 1e-12 or h <= 1e-12:
        return None
    arr[:, 0] -= minx
    arr[:, 1] -= miny
    return arr, float(w), float(h)


def _grid_block(m, cols):
    cols = max(1, int(cols))
    arr = np.zeros((m, 3), dtype=float)
    for idx in range(m):
        arr[idx, 0] = idx % cols + 0.5
        arr[idx, 1] = idx // cols + 0.5
    return arr


def collect_blocks(n, layouts, max_blocks=240):
    entries = []
    seen = set()

    def add(m, arr, tag):
        if m <= 0 or m >= n:
            return
        res = _norm_block(arr, m)
        if res is None:
            return
        arr2, w, h = res
        key = (int(m), int(round(w * 1e6)), int(round(h * 1e6)))
        if key in seen:
            return
        seen.add(key)
        entries.append((int(m), arr2, float(w), float(h), str(tag)))

    for key, val in layouts.items():
        try:
            m = int(key)
        except Exception:
            continue
        if 1 <= m < n:
            add(m, val, "c" + str(m))

    mset = set()
    for m in range(1, min(n - 1, 64) + 1):
        mset.add(m)
    for q in range(1, min(34, n - 1) + 1):
        mset.add(n - q)
    for d in range(2, 13):
        for mm in (n // d, (n + d - 1) // d):
            if 1 <= mm < n:
                mset.add(mm)
    p = 2
    while p * p < n:
        mset.add(p * p)
        p += 1
    for q in range(1, min(8, n - 1) + 1):
        mset.add(n - q)

    for m in mset:
        if m <= 0 or m >= n:
            continue
        root = max(1, int(math.isqrt(m)))
        cols_set = {
            root, root + 1, max(1, root - 1),
            max(1, int(math.ceil(m / max(1, root + 1)))),
            max(1, int(math.ceil(m / max(1, root)))), 1,
            min(m, max(1, root + 2)),
        }
        for cols in list(cols_set)[:6]:
            add(m, _grid_block(m, cols), "g%d_%d" % (m, cols))

    if len(entries) > max_blocks:
        scored = []
        for e in entries:
            m, arr, w, h, tag = e
            density = m / (w * h + 1e-12)
            size = math.sqrt(m)
            score = density * (0.35 + 0.65 * min(1.0, m / max(1.0, n / 3.0)))
            score += 0.20 * size / math.sqrt(max(1, n))
            scored.append((score, e))
        scored.sort(key=lambda x: -x[0])
        keep = []
        seen_tags = set()
        for score, e in scored[:int(0.72 * max_blocks)]:
            keep.append(e)
            seen_tags.add(e[4])
        for e in sorted(entries, key=lambda x: -x[0])[:40]:
            if e[4] not in seen_tags:
                keep.append(e)
                seen_tags.add(e[4])
        for e in sorted(entries,
                        key=lambda x: -(x[0] / (x[2] * x[3] + 1e-12)))[:30]:
            if e[4] not in seen_tags:
                keep.append(e)
                seen_tags.add(e[4])
        entries = keep[:max_blocks]

    blocks = []
    for m, arr, w, h, tag in entries:
        rot = arr.copy()
        x, y = rot[:, 0].copy(), rot[:, 1].copy()
        rot[:, 0] = -y
        rot[:, 1] = x
        rot[:, 2] += math.pi / 2.0
        rot = wrap_angles(rot)
        minx, maxx, miny, maxy = bounds(rot)
        rot[:, 0] -= minx
        rot[:, 1] -= miny
        rw, rh = maxx - minx, maxy - miny
        blocks.append({
            "m": int(m), "arr": arr, "w": float(w), "h": float(h),
            "rot": rot, "rw": float(rw), "rh": float(rh), "tag": tag,
        })
    return blocks


def guillotine_pack(n, S, blocks, rng, deadline, restarts=8):
    if not blocks or n <= 0 or S <= 0:
        return None
    m_arr = np.array([b["m"] for b in blocks], dtype=float)
    w0 = np.array([b["w"] for b in blocks], dtype=float)
    h0 = np.array([b["h"] for b in blocks], dtype=float)
    w1 = np.array([b["rw"] for b in blocks], dtype=float)
    h1 = np.array([b["rh"] for b in blocks], dtype=float)
    best_arr = None
    best_side = float("inf")
    eps = 1e-8

    for _restart in range(int(restarts)):
        if time_left() < 0.15 or time.time() > deadline:
            break
        free = [(0.0, 0.0, float(S), float(S))]
        placed = []
        remaining = int(n)
        fail = False
        steps = 0

        while remaining > 0 and steps < 220:
            steps += 1
            if time_left() < 0.12 or time.time() > deadline:
                fail = True
                break
            free = [rc for rc in free
                    if rc[2] - rc[0] > eps and rc[3] - rc[1] > eps]
            if not free:
                fail = True
                break

            fillable = 0
            for x0, y0, x1, y1 in free:
                w, h = x1 - x0, y1 - y0
                if w >= 1.0 - eps and h >= 1.0 - eps:
                    fillable += (int(math.floor(w + 1e-8)) *
                                 int(math.floor(h + 1e-8)))

            if fillable >= remaining and (remaining <= 8 or rng.random() < 0.62):
                break

            areas = np.array([(rc[2] - rc[0]) * (rc[3] - rc[1])
                              for rc in free])
            if rng.random() < 0.66:
                topn = min(len(free), 5)
                ridx = int(rng.choice(np.argsort(-areas)[:topn]))
            else:
                ridx = int(rng.integers(0, len(free)))
            rect = free[ridx]
            x0, y0, x1, y1 = rect
            rw, rh = x1 - x0, y1 - y0

            fit0 = (w0 <= rw + eps) & (h0 <= rh + eps) & (m_arr <= remaining)
            fit1 = (w1 <= rw + eps) & (h1 <= rh + eps) & (m_arr <= remaining)
            idx0 = np.where(fit0)[0]
            idx1 = np.where(fit1)[0]
            if len(idx0) + len(idx1) == 0:
                if fillable >= remaining:
                    break
                fail = True
                break

            scores0 = np.zeros(len(idx0), dtype=float)
            if len(idx0):
                scores0 = (
                    m_arr[idx0] / (rw * rh + 1e-9)
                    + 0.15 * (m_arr[idx0] / remaining)
                    - 0.05 * ((rw - w0[idx0]) / max(rw, 1e-9)
                              + (rh - h0[idx0]) / max(rh, 1e-9))
                    + rng.normal(0.0, 0.02, len(idx0))
                )
            scores1 = np.zeros(len(idx1), dtype=float)
            if len(idx1):
                scores1 = (
                    m_arr[idx1] / (rw * rh + 1e-9)
                    + 0.15 * (m_arr[idx1] / remaining)
                    - 0.05 * ((rw - w1[idx1]) / max(rw, 1e-9)
                              + (rh - h1[idx1]) / max(rh, 1e-9))
                    + rng.normal(0.0, 0.02, len(idx1))
                )
            all_scores = np.concatenate([scores0, scores1])
            all_idx = np.concatenate([idx0, idx1])
            all_or = np.concatenate([
                np.zeros(len(idx0), dtype=int),
                np.ones(len(idx1), dtype=int),
            ])
            if len(all_scores) == 0:
                if fillable >= remaining:
                    break
                fail = True
                break

            topn = min(len(all_scores), 7)
            if len(all_scores) > topn:
                top_idx = np.argpartition(-all_scores, topn - 1)[:topn]
            else:
                top_idx = np.arange(len(all_scores))
            top_idx = top_idx[np.argsort(-all_scores[top_idx])]
            if rng.random() < 0.55:
                sel = int(top_idx[0])
            else:
                sel = int(top_idx[int(rng.integers(0, len(top_idx)))])
            bi = int(all_idx[sel])
            orient = int(all_or[sel])
            mm = int(m_arr[bi])
            w = (w1[bi] if orient else w0[bi])
            h = (h1[bi] if orient else h0[bi])

            free.pop(ridx)
            split_vertical = (rw - w) >= (rh - h)
            if rng.random() < 0.35:
                split_vertical = not split_vertical
            if split_vertical:
                if x1 - (x0 + w) > eps:
                    free.append((x0 + w, y0, x1, y1))
                if y1 - (y0 + h) > eps:
                    free.append((x0, y0 + h, x0 + w, y1))
            else:
                if x1 - (x0 + w) > eps:
                    free.append((x0 + w, y0, x1, y0 + h))
                if y1 - (y0 + h) > eps:
                    free.append((x0, y0 + h, x1, y1))
            placed.append((bi, orient, x0, y0))
            remaining -= mm

        if fail:
            continue

        fillers = []
        if remaining > 0:
            free.sort(key=lambda rc: -((rc[2] - rc[0]) * (rc[3] - rc[1])))
            for x0, y0, x1, y1 in free:
                if remaining <= 0:
                    break
                w, h = x1 - x0, y1 - y0
                if w < 1.0 - eps or h < 1.0 - eps:
                    continue
                nx = int(math.floor(w + 1e-8))
                ny = int(math.floor(h + 1e-8))
                for j in range(ny):
                    if remaining <= 0:
                        break
                    for i in range(nx):
                        if remaining <= 0:
                            break
                        fillers.append([x0 + i + 0.5, y0 + j + 0.5, 0.0])
                        remaining -= 1
        if remaining != 0:
            continue

        parts = []
        for bi, orient, x, y in placed:
            arr = blocks[bi]["rot"] if orient else blocks[bi]["arr"]
            part = arr.copy()
            part[:, 0] += x
            part[:, 1] += y
            parts.append(part)
        if fillers:
            parts.append(np.asarray(fillers, dtype=float))
        if not parts:
            continue
        arr = np.vstack(parts)
        if len(arr) != n or not np.all(np.isfinite(arr)):
            continue
        arr = center_layout(wrap_angles(arr))
        if not is_overlap_free(arr):
            continue
        side = layout_side(arr)
        if side < best_side - 1e-9:
            best_side = side
            best_arr = arr.copy()

    if best_arr is not None:
        return best_arr, best_side
    return None


def _single_square_worst_overlap(cx, cy, ang, arr, keep):
    m = len(keep)
    if m == 0:
        return -1.0
    x = np.empty(m + 1, dtype=float)
    y = np.empty(m + 1, dtype=float)
    th = np.empty(m + 1, dtype=float)
    x[0] = float(cx)
    y[0] = float(cy)
    th[0] = float(ang)
    x[1:] = arr[keep, 0]
    y[1:] = arr[keep, 1]
    th[1:] = arr[keep, 2]
    first = np.zeros(m, dtype=int)
    second = np.arange(1, m + 1, dtype=int)
    sep = _pair_terms(x, y, np.cos(th), np.sin(th), first, second)[-1]
    return float(np.max(np.min(sep, axis=1)))


def _pocket_best_positions(arr_ctx, half, ang, rng, samples=32, topk=4):
    hp = 0.5 * (abs(math.cos(float(ang))) + abs(math.sin(float(ang))))
    lim = float(half - hp)
    if lim < -1e-9:
        return []
    if lim < 0.0:
        lim = 0.0
    pts = []
    cnt = max(12, int(samples))
    if lim > 1e-12:
        for _ in range(cnt):
            pts.append((float(rng.uniform(-lim, lim)),
                        float(rng.uniform(-lim, lim))))
        grid = np.linspace(-lim, lim, 5)
        for gx in grid:
            for gy in grid:
                pts.append((float(gx), float(gy)))
    else:
        pts.append((0.0, 0.0))
    pts.append((0.0, 0.0))
    keep = np.arange(len(arr_ctx), dtype=int)
    scored = []
    seen = set()
    for x, y in pts:
        key = (round(x, 8), round(y, 8))
        if key in seen:
            continue
        seen.add(key)
        ov = _single_square_worst_overlap(x, y, ang, arr_ctx, keep)
        scored.append((ov, x, y, float(ang)))
    scored.sort(key=lambda z: z[0])
    return scored[:max(1, int(topk))]


def pocket_reinsert(layout, side, n, rng, target_side=None, tries=3,
                    deadline=None):
    if n < 5 or time_left() <= 0.12:
        return None
    try:
        arr = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    except Exception:
        return None
    if (arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != n or
            not np.all(np.isfinite(arr))):
        return None
    base = float(side)
    if not np.isfinite(base) or base <= 1e-9:
        base = layout_side(arr)
    if base <= 1e-9:
        return None

    th = arr[:, 2]
    c, s = np.cos(th), np.sin(th)
    h = 0.5 * (np.abs(c) + np.abs(s))
    xlo, xhi = arr[:, 0] - h, arr[:, 0] + h
    ylo, yhi = arr[:, 1] - h, arr[:, 1] + h
    ext_pool = set()
    for vals in (xhi, -xlo, yhi, -ylo):
        order = np.argsort(-vals)
        take = min(n, max(4, int(round(0.14 * n)) + 4))
        for j in order[:take]:
            ext_pool.add(int(j))
    if len(ext_pool) < 2:
        ext_pool = set(range(n))

    shrink_seq = (0.002, 0.005, 0.009, 0.014)
    best = None
    for tr in range(int(max(1, tries))):
        if time_left() <= 0.14:
            break
        if deadline is not None and time.time() > float(deadline):
            break
        if target_side is not None:
            goal = float(target_side)
        else:
            goal = base * (1.0 - shrink_seq[tr % len(shrink_seq)])
        goal = min(goal, base - 1e-7)
        if goal <= 1e-9:
            continue
        half = 0.5 * goal
        k_hi = min(7, n - 1)
        if k_hi < 2:
            continue
        k = int(rng.integers(2, k_hi + 1))
        pool = list(ext_pool)
        if len(pool) < k:
            for j in range(n):
                if j not in pool:
                    pool.append(j)
        order = rng.permutation(len(pool))
        chosen = []
        for oi in order:
            iv = int(pool[int(oi)])
            if iv not in chosen:
                chosen.append(iv)
            if len(chosen) >= k:
                break
        while len(chosen) < k:
            iv = int(rng.integers(0, n))
            if iv not in chosen:
                chosen.append(iv)
        chosen_set = set(chosen)
        keep = np.array([i for i in range(n) if i not in chosen_set], dtype=int)
        if len(keep) == 0:
            continue

        remain = arr[keep].copy()
        minx, maxx, miny, maxy = bounds(remain)
        span = max(maxx - minx, maxy - miny, 1e-12)
        if span > goal * 1.001:
            fac = max(0.58, min(1.0, goal / span))
            remain[:, 0] *= fac
            remain[:, 1] *= fac
        remain = center_layout(wrap_angles(remain))
        ctx = remain.copy()
        placed = []
        ok = True
        for oi in chosen:
            ang0 = float(arr[int(oi), 2])
            angle_opts = [
                ang0, 0.0, math.pi / 4.0, -math.pi / 4.0,
                float(ang0 + rng.normal(0.0, 0.45)),
            ]
            bestpos = None
            for ang in angle_opts:
                for ov, cx, cy, aa in _pocket_best_positions(
                        ctx, half, float(ang), rng, samples=26, topk=4):
                    if bestpos is None or ov < bestpos[0] - 1e-12:
                        bestpos = (ov, cx, cy, aa)
                if bestpos is not None and bestpos[0] < -1e-7:
                    break
            if bestpos is None:
                ok = False
                break
            _, cx, cy, aa = bestpos
            placed.append([float(cx), float(cy), float(aa)])
            ctx = np.vstack([ctx, np.array([[cx, cy, aa]], dtype=float)])
            ctx = center_layout(wrap_angles(ctx))
        if not ok or len(placed) != len(chosen):
            continue

        seed = np.vstack([remain, np.asarray(placed, dtype=float)])
        if len(seed) != n or not np.all(np.isfinite(seed)):
            continue
        seed = center_layout(wrap_angles(seed))
        f, s2 = neighbor_pairs(seed, radius=OPT_RADIUS + 1.4,
                               max_pairs=150000)
        if n > 1 and len(f) == 0:
            if n <= 280:
                f, s2 = np.triu_indices(n, 1)
            else:
                continue

        try:
            out = repair_chain(seed, goal, n, f, s2, rng,
                               iters=(125 if n <= 280 else 85))
        except Exception:
            out = None
        if out is not None:
            cand, sd = out
            if is_overlap_free(cand) and sd < base - 1e-10:
                if best is None or sd < best[1] - 1e-12:
                    best = (center_layout(wrap_angles(cand)), float(sd))

        if time_left() > 0.22 and (best is None or best[1] > goal * 0.998):
            try:
                o2, sd2, ov2 = direct_relax(seed, n, f, s2,
                                            penalty=205.0, maxiter=70)
            except Exception:
                o2, ov2 = None, 1.0
            if o2 is not None and ov2 <= 1e-7 and is_overlap_free(o2):
                sd2 = layout_side(o2)
                if sd2 < base - 1e-10 and (best is None or
                                           sd2 < best[1] - 1e-12):
                    best = (center_layout(wrap_angles(o2)), float(sd2))
    return best


def frame_feasible(a, b, c, d, s):
    if s < -1e-12:
        return None
    s = max(0.0, float(s))
    lower = max(a + b, a + c, a + d, b + c, b + d, c + d,
                a, b, c, d, s)
    start = int(math.ceil(lower - 1e-9))
    for S_int in range(start, start + 90):
        S = float(S_int)
        if S < s - 1e-9:
            continue
        hi = S - s
        xs = [0.0, a, b, c, d,
              S - a - s, S - b - s, S - c - s, S - d - s, S - s]
        ys = [0.0, a, b, c, d,
              S - a - s, S - b - s, S - c - s, S - d - s, S - s]
        xs = [x for x in xs if x >= -1e-9 and x <= hi + 1e-9]
        ys = [y for y in ys if y >= -1e-9 and y <= hi + 1e-9]
        for x in xs:
            for y in ys:
                ok = True
                if x < a - 1e-9 and y < a - 1e-9:
                    ok = False
                if x + s > S - b + 1e-9 and y < b - 1e-9:
                    ok = False
                if x < c - 1e-9 and y + s > S - c + 1e-9:
                    ok = False
                if x + s > S - d + 1e-9 and y + s > S - d + 1e-9:
                    ok = False
                if ok:
                    return S, x, y
    return None


def get_side(m):
    if m == 0:
        return 0.0
    if m in SIDE_CACHE:
        return SIDE_CACHE[m]
    if str(m) in LAYOUTS:
        arr = np.asarray(LAYOUTS[str(m)], dtype=float)
        if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and
                np.all(np.isfinite(arr))):
            s = layout_side(center_layout(wrap_angles(arr)))
        else:
            s = float(math.ceil(math.sqrt(m)))
    else:
        s = float(math.ceil(math.sqrt(m)))
    SIDE_CACHE[m] = s
    return s


def get_layout(m):
    if m == 0:
        return np.zeros((0, 3), dtype=float)
    if m in LAYOUT_CACHE:
        return LAYOUT_CACHE[m].copy()
    if str(m) in LAYOUTS:
        arr = np.asarray(LAYOUTS[str(m)], dtype=float)
        if (arr.ndim == 2 and arr.shape[1] == 3 and len(arr) == m and
                np.all(np.isfinite(arr))):
            arr = center_layout(wrap_angles(arr))
        else:
            arr = grid_layout(m)
    else:
        arr = grid_layout(m)
    LAYOUT_CACHE[m] = arr.copy()
    return arr


def five_block_candidates(n, rng, deadline, max_candidates=48):
    candidates = []

    def eval_part(m1, m2, m3, m4, m5):
        if m1 + m2 + m3 + m4 + m5 != n:
            return
        if any(m < 0 for m in (m1, m2, m3, m4, m5)):
            return
        s1 = get_side(m1)
        s2 = get_side(m2)
        s3 = get_side(m3)
        s4 = get_side(m4)
        s5 = get_side(m5)
        res = frame_feasible(s1, s2, s3, s4, s5)
        if res is not None:
            S, x, y = res
            if len(candidates) < 600:
                candidates.append((S, m1, m2, m3, m4, m5, x, y))

    for k in range(1, n // 4 + 1):
        if time_left() < 0.3 or time.time() > deadline:
            break
        eval_part(k, k, k, k, n - 4 * k)

    extra = set()
    for d in (2, 3, 4, 5, 6, 8, 10):
        mm = n // d
        for delta in range(-3, 4):
            if 1 <= mm + delta < n:
                extra.add(mm + delta)
    for m1 in range(1, min(n, 220)):
        if time_left() < 0.3 or time.time() > deadline:
            break
        eval_part(m1, 0, 0, 0, n - m1)
    for m1 in extra:
        if time_left() < 0.3 or time.time() > deadline:
            break
        eval_part(m1, 0, 0, 0, n - m1)

    for _ in range(400):
        if time_left() < 0.3 or time.time() > deadline:
            break
        m1 = int(rng.integers(0, n + 1))
        m2 = int(rng.integers(0, n + 1 - m1))
        m5 = n - m1 - m2
        eval_part(m1, m2, 0, 0, m5)
        eval_part(0, m1, m2, 0, m5)
        eval_part(m1, 0, m2, 0, m5)

    for _ in range(400):
        if time_left() < 0.3 or time.time() > deadline:
            break
        m1 = int(rng.integers(0, n + 1))
        m2 = int(rng.integers(0, n + 1 - m1))
        m3 = int(rng.integers(0, n + 1 - m1 - m2))
        m5 = n - m1 - m2 - m3
        eval_part(m1, m2, m3, 0, m5)
        eval_part(m1, m2, 0, m3, m5)

    for _ in range(800):
        if time_left() < 0.3 or time.time() > deadline:
            break
        cuts = sorted(int(x) for x in rng.integers(0, n + 1, 4))
        m1 = cuts[0]
        m2 = cuts[1] - cuts[0]
        m3 = cuts[2] - cuts[1]
        m4 = cuts[3] - cuts[2]
        m5 = n - cuts[3]
        eval_part(m1, m2, m3, m4, m5)

    candidates.sort(key=lambda t: t[0])
    uniq = []
    seen = set()
    for S, m1, m2, m3, m4, m5, x, y in candidates:
        key = (round(S, 8), m1, m2, m3, m4, m5)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((S, m1, m2, m3, m4, m5, x, y))
        if len(uniq) >= max_candidates:
            break
    return uniq


def build_five_block(n, m1, m2, m3, m4, m5, x, y, S):
    parts = []
    for i, m in enumerate((m1, m2, m3, m4)):
        if m == 0:
            continue
        arr = get_layout(m).copy()
        s = layout_side(arr)
        if i == 0:
            x0, y0 = 0.0, 0.0
        elif i == 1:
            x0, y0 = S - s, 0.0
        elif i == 2:
            x0, y0 = 0.0, S - s
        else:
            x0, y0 = S - s, S - s
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x0 - minx
        arr[:, 1] += y0 - miny
        parts.append(arr)
    if m5 > 0:
        arr = get_layout(m5).copy()
        minx, maxx, miny, maxy = bounds(arr)
        arr[:, 0] += x - minx
        arr[:, 1] += y - miny
        parts.append(arr)
    if not parts:
        return None
    arr = np.vstack(parts)
    if len(arr) != n:
        return None
    return wrap_angles(center_layout(arr))


def compress_layout(layout, side, n, rng, deadline, trials=8):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    if n <= 1:
        return best_layout, best_side
    for t in range(int(trials)):
        if time_left() < 0.20 or time.time() > deadline:
            break
        if t == 0:
            delta = 0.002
        elif t == 1:
            delta = 0.005
        elif t == 2:
            delta = 0.010
        else:
            delta = float(rng.uniform(0.001, 0.030))
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        base = best_layout.copy()
        mode = t % 5
        try:
            if mode == 0:
                scale = target / max(1e-12, layout_side(base))
                b = base.copy()
                b[:, 0] *= scale
                b[:, 1] *= scale
                b = center_layout(wrap_angles(b))
            elif mode == 1:
                b = base.copy()
                minx, maxx, miny, maxy = bounds(b)
                w, h = maxx - minx, maxy - miny
                if w > 1e-12:
                    b[:, 0] *= target / w
                if h > 1e-12:
                    b[:, 1] *= target / h
                b = center_layout(wrap_angles(b))
            elif mode == 2:
                scale = target / max(1e-12, layout_side(base))
                b = base.copy()
                b[:, 0] *= scale
                b[:, 1] *= scale
                b[:, 2] += rng.normal(0.0, 0.012, n)
                b = center_layout(wrap_angles(b))
            elif mode == 3:
                b = base.copy()
                k = max(1, min(n, int(0.22 * n) + 1))
                idx = rng.choice(n, size=k, replace=False)
                b[idx, 2] += rng.choice(
                    [-math.pi / 2.0, math.pi / 2.0,
                     -math.pi / 4.0, math.pi / 4.0], size=k
                )
                b[:, :2] += rng.normal(0.0, 0.010, (n, 2))
                scale = target / max(1e-12, layout_side(b))
                b[:, 0] *= scale
                b[:, 1] *= scale
                b = center_layout(wrap_angles(b))
            else:
                b = base.copy()
                piv = np.mean(b[:, :2], axis=0)
                ang = float(rng.normal(0.0, 0.02))
                c, s = math.cos(ang), math.sin(ang)
                x = b[:, 0] - piv[0]
                y = b[:, 1] - piv[1]
                b[:, 0] = c * x - s * y + piv[0]
                b[:, 1] = s * x + c * y + piv[1]
                b[:, 2] += ang
                b = center_layout(wrap_angles(b))
                scale = target / max(1e-12, layout_side(b))
                b[:, 0] *= scale
                b[:, 1] *= scale
                b = center_layout(wrap_angles(b))
        except Exception:
            continue

        f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6, max_pairs=70000)
        if len(f) == 0 and n > 1:
            f, s2 = np.triu_indices(n, 1)
        ri = 145 if n <= 320 else (105 if n <= 800 else 70)
        try:
            cand = repair_chain(b, target, n, f, s2, rng, iters=ri)
        except Exception:
            cand = None
        if cand is not None and is_overlap_free(cand[0]):
            arr, sd = cand
            if sd < best_side - 1e-12:
                if time_left() > 0.20 and time.time() < deadline:
                    out, sd2, ov = direct_relax(arr, n, f, s2,
                                                penalty=115.0, maxiter=100)
                    if ov <= 1e-7 and is_overlap_free(out):
                        sd3 = layout_side(out)
                        if sd3 < best_side - 1e-12:
                            best_layout = center_layout(wrap_angles(out))
                            best_side = float(sd3)
                    else:
                        best_layout = center_layout(wrap_angles(arr))
                        best_side = float(sd)
                else:
                    best_layout = center_layout(wrap_angles(arr))
                    best_side = float(sd)

        if time_left() > 0.25 and time.time() < deadline:
            try:
                out, sd, ov = direct_relax(b, n, f, s2,
                                           penalty=155.0, maxiter=105)
            except Exception:
                out, sd, ov = None, float("inf"), 1.0
            if out is not None and ov <= 1e-7 and is_overlap_free(out):
                if sd < best_side - 1e-12:
                    best_layout = center_layout(wrap_angles(out))
                    best_side = float(sd)
                    f2, s3 = neighbor_pairs(best_layout, radius=OPT_RADIUS,
                                            max_pairs=70000)
                    if len(f2):
                        cand2 = repair_chain(best_layout, target, n, f2, s3,
                                             rng, iters=105)
                        if cand2 is not None and cand2[1] < best_side - 1e-12:
                            best_layout = center_layout(wrap_angles(cand2[0]))
                            best_side = float(cand2[1])
    return best_layout, best_side


def local_search(n, layout, side, rng, deadline):
    best_layout = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    cur_layout = best_layout.copy()
    cur_side = best_side
    first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)
    delta = 0.004
    fails = 0
    it = 0
    max_it = 380 if n <= 700 else 170
    base_ri = 145 if n <= 320 else (105 if n <= 800 else 70)
    while time_left() > 0.36 and time.time() < deadline and it < max_it:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 11))
        cand = None
        try:
            if move == 0:
                b = perturb_layout(cur_layout, rng, 0.005, 0.010)
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = repair_chain(b, target, n, f, s2, rng, iters=base_ri)
                cand = None if out is None else out[0]
            elif move == 1:
                b = cur_layout.copy()
                b[:, :2] += rng.normal(0.0, 0.010, (n, 2))
                b[:, 2] += rng.normal(0.0, 0.020, n)
                b = center_layout(wrap_angles(b))
                out, sd, ov = direct_relax(b, n, first, second,
                                           penalty=120.0, maxiter=105)
                if ov <= 1e-7:
                    cand = out
            elif move == 2:
                res = compress_layout(cur_layout, cur_side, n, rng,
                                      min(deadline, time.time() + 0.55),
                                      trials=1)
                if res is not None:
                    cand = res[0]
            elif move == 3:
                b = cur_layout.copy()
                k = max(2, min(n, int(math.sqrt(n)) + 3))
                idx = rng.choice(n, size=k, replace=False)
                ang = float(rng.choice([-math.pi / 2.0, math.pi / 2.0,
                                        -math.pi / 4.0, math.pi / 4.0]))
                piv = b[idx, :2].mean(axis=0)
                c, s = math.cos(ang), math.sin(ang)
                rel = b[idx, :2] - piv
                b[idx, 0] = c * rel[:, 0] - s * rel[:, 1] + piv[0]
                b[idx, 1] = s * rel[:, 0] + c * rel[:, 1] + piv[1]
                b[idx, 2] += ang
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.7,
                                       max_pairs=70000)
                out = repair_chain(b, target, n, f, s2, rng,
                                   iters=max(55, base_ri - 10))
                cand = None if out is None else out[0]
            elif move == 4:
                b = perturb_layout(cur_layout, rng, 0.002, 0.006)
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS, max_pairs=70000)
                out = repair_chain(b, target, n, f, s2, rng,
                                   iters=min(155, base_ri + 10))
                cand = None if out is None else out[0]
            elif move == 5:
                b = cur_layout.copy()
                k = max(1, min(n, int(0.12 * n) + 1))
                idx = rng.choice(n, size=k, replace=False)
                b[idx, 2] += rng.choice(
                    [-math.pi / 2.0, math.pi / 2.0,
                     -math.pi / 4.0, math.pi / 4.0], size=k
                )
                b[:, :2] += rng.normal(0.0, 0.006, (n, 2))
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = repair_chain(b, target, n, f, s2, rng,
                                   iters=max(60, base_ri - 10))
                cand = None if out is None else out[0]
            elif move == 6:
                got = deflate_repack(n, rng, target_side=target,
                                     mode=int(rng.integers(0, 5)),
                                     maxiter=(95 if n <= 600 else 65))
                if got is not None:
                    cand = got[0]
            elif move == 7:
                got = pocket_reinsert(
                    cur_layout, cur_side, n, rng, target_side=target,
                    tries=1, deadline=min(deadline, time.time() + 0.50)
                )
                cand = None if got is None else got[0]
            elif move == 8:
                b = cluster_perturb(cur_layout, rng, 1.0)
                b = scale_for_target(b, target,
                                     int(rng.integers(0, 4)), rng)
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.8,
                                       max_pairs=70000)
                out = repair_chain(b, target, n, f, s2, rng,
                                   iters=max(60, base_ri - 5))
                cand = None if out is None else out[0]
            elif move == 9:
                b = cluster_perturb(cur_layout, rng, 0.55)
                b[:, 2] += rng.normal(0.0, 0.02, n)
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.8,
                                       max_pairs=70000)
                out = repair_chain(b, target, n, f, s2, rng,
                                   iters=max(55, base_ri - 10))
                cand = None if out is None else out[0]
            else:
                if n <= 700 and time_left() > 0.65:
                    if rng.random() < 0.55:
                        b = cluster_perturb(cur_layout, rng, 0.7)
                    else:
                        b = perturb_layout(cur_layout, rng, 0.004, 0.012)
                    res = lp_compact(
                        b, n, rng,
                        randomize=(0.35 if rng.random() < 0.45 else 0.0),
                        max_outer=1
                    )
                    if res is not None and is_overlap_free(res[0]):
                        cand = res[0]
                else:
                    b = cluster_perturb(cur_layout, rng, 1.0)
                    b = scale_for_target(b, target,
                                         int(rng.integers(0, 4)), rng)
                    f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.8,
                                           max_pairs=70000)
                    out = repair_chain(b, target, n, f, s2, rng,
                                       iters=max(55, base_ri - 15))
                    cand = None if out is None else out[0]
        except Exception:
            cand = None

        if cand is not None and is_overlap_free(cand):
            sd = layout_side(cand)
            if sd < best_side - 1e-12:
                res = certify_candidate(n, cand)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
                    cur_layout = best_layout.copy()
                    cur_side = best_side
                    first, second = neighbor_pairs(cur_layout,
                                                   radius=OPT_RADIUS)
                    fails = 0
                    delta = min(0.050, delta * 1.5)
                    continue
            if sd < cur_side - 1e-12 and sd <= best_side * 1.020:
                cur_layout = center_layout(wrap_angles(cand))
                cur_side = float(sd)
                first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)
                fails = max(0, fails - 1)
            else:
                fails += 1
        else:
            fails += 1

        delta *= 0.80
        if delta < 2e-5:
            delta = 0.004
        if fails > 55:
            cur_layout = best_layout.copy()
            cur_side = best_side
            first, second = neighbor_pairs(cur_layout, radius=OPT_RADIUS)
            fails = 0
            delta = 0.004

    try:
        if time_left() > 0.12:
            rot = best_global_rotation(best_layout, coarse=120, fine=40)
            res = certify_candidate(n, rot)
            if res is not None and res[1] < best_side - 1e-12:
                best_layout, best_side = res[0], res[1]
    except Exception:
        pass
    return best_layout, best_side


def angle_space_search(n, layout, side, rng, deadline):
    try:
        best = center_layout(wrap_angles(np.asarray(layout, dtype=float))).copy()
    except Exception:
        return center_layout(np.asarray(layout, dtype=float)), float(side)
    best_side = float(side)
    if len(best) != n or not np.all(np.isfinite(best)):
        return best, best_side
    cur = best.copy()
    cur_side = best_side
    if n <= 40:
        maxit = 260
    elif n <= 100:
        maxit = 180
    elif n <= 220:
        maxit = 105
    elif n <= 420:
        maxit = 55
    else:
        maxit = 18
    it = 0
    while (it < maxit and time_left() > 0.26 and time.time() < deadline):
        it += 1
        base = best if rng.random() < 0.66 else cur
        a = base.copy()
        typ = int(rng.integers(0, 7))
        if typ == 0:
            k = min(n, max(1, int(rng.integers(1, 5))))
            idx = rng.choice(n, size=k, replace=False)
            a[idx, 2] += rng.choice(
                [-math.pi / 2.0, -math.pi / 4.0,
                 math.pi / 4.0, math.pi / 2.0], size=k
            )
            a[idx, 2] += rng.normal(0.0, 0.03, k)
        elif typ == 1:
            k = min(n, max(1, int(0.18 * n) + 1))
            idx = rng.choice(n, size=k, replace=False)
            a[idx, 2] += rng.normal(0.0, 0.35, k)
        elif typ == 2:
            if rng.random() < 0.34:
                a[:, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0, n)
            else:
                a[:, 2] += rng.normal(0.0, 0.018, n)
        elif typ == 3:
            a = cluster_perturb(base, rng, 0.75)
            a[:, 2] += rng.normal(0.0, 0.04, n)
        elif typ == 4:
            th = a[:, 2]
            h = 0.5 * (np.abs(np.cos(th)) + np.abs(np.sin(th)))
            reach = np.abs(a[:, 0]) + np.abs(a[:, 1]) + h
            k = min(n, max(1, n // 8))
            ext = np.argsort(-reach)[:k]
            a[ext, 2] += rng.choice(
                [-math.pi / 4.0, math.pi / 4.0,
                 -math.pi / 2.0, math.pi / 2.0], size=len(ext)
            )
            a[ext, 2] += rng.normal(0.0, 0.04, len(ext))
        elif typ == 5:
            k = min(n, max(1, int(0.35 * n) + 1))
            idx = rng.choice(n, size=k, replace=False)
            a[idx, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0, k)
            a[idx, :2] += rng.normal(0.0, 0.006, (k, 2))
        else:
            a[:, 2] += rng.normal(0.0, 0.015, n)
            sig = max(1e-5, 0.0035 * best_side / math.sqrt(max(1, n)))
            a[:, :2] += rng.normal(0.0, sig, (n, 2))
        a = wrap_angles(center_layout(a))
        sd = float("inf")
        if n <= 240 and time_left() > 0.45 and (typ in (0, 1, 3) or rng.random() < 0.35):
            try:
                f, s2 = neighbor_pairs(a, radius=OPT_RADIUS + 0.6,
                                       max_pairs=50000)
                if len(f) == 0 and n <= 240:
                    f, s2 = np.triu_indices(n, 1)
                out, sd0, ov = direct_relax(
                    a, n, f, s2, penalty=185.0,
                    maxiter=(72 if n <= 120 else 46)
                )
                if ov <= 1e-7 and is_overlap_free(out):
                    a = center_layout(wrap_angles(out))
                    sd = float(layout_side(a))
            except Exception:
                pass
        if time_left() > 0.30:
            try:
                res = lp_compact(
                    a, n, rng,
                    randomize=(0.23 if rng.random() < 0.34 else 0.0),
                    max_outer=(2 if n <= 260 else 1)
                )
            except Exception:
                res = None
            if res is not None and is_overlap_free(res[0]):
                a = center_layout(wrap_angles(res[0]))
                sd = float(res[1])
        if not np.isfinite(sd) or not is_overlap_free(a):
            sd = float("inf")
        if sd < best_side - 1e-10:
            cer = certify_candidate(n, a)
            if cer is not None and cer[1] < best_side - 1e-12:
                best = center_layout(cer[0])
                best_side = float(cer[1])
                cur = best.copy()
                cur_side = best_side
                continue
        if sd < cur_side - 1e-10 and sd <= best_side * 1.025:
            cur = center_layout(wrap_angles(a))
            cur_side = float(sd)
        elif rng.random() < 0.22:
            cur = best.copy()
            cur_side = best_side
    return best, best_side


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

    merged = {}
    try:
        if INCUMBENTS.exists():
            loaded = json.loads(INCUMBENTS.read_text())
            if isinstance(loaded, dict):
                merged = loaded
    except Exception:
        merged = {}

    if res is not None:
        arr, side, _ = res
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

    out = {}
    try:
        if RESULT.exists():
            prev = json.loads(RESULT.read_text())
            if isinstance(prev, dict):
                out = prev
    except Exception:
        out = {}
    if key in merged:
        out[key] = merged[key]
    elif res is not None:
        out[key] = center_layout(res[0]).tolist()
    else:
        out[key] = center_layout(grid_layout(nv)).tolist()
    try:
        RESULT.write_text(json.dumps(out))
    except Exception:
        pass


def main():
    global LAYOUTS, SIDE_CACHE, LAYOUT_CACHE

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

    layouts = {str(k): v for k, v in cached.items() if isinstance(v, list)}
    LAYOUTS = layouts
    SIDE_CACHE.clear()
    LAYOUT_CACHE.clear()
    rng = np.random.default_rng()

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
        write_output(n, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and (not np.isfinite(best_side) or
                                res[1] < best_side - 1e-12):
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.58

    def accept(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    try:
        if time_left() > 1.2:
            rot = best_global_rotation(best_layout, coarse=96, fine=30)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
    except Exception:
        pass

    if n <= 700 and time_left() > 2.25:
        try:
            res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if res is not None and is_overlap_free(res[0]):
                accept(res[0])
        except Exception:
            pass

    if n <= 140 and time_left() > 2.10:
        try:
            dl = min(deadline - 1.15, time.time() + 0.95)
            best_layout, best_side = angle_space_search(
                n, best_layout, best_side, rng, dl
            )
        except Exception:
            pass

    if time_left() > 1.85:
        try:
            modes = [0, 3, 1, 4, 2, 5]
            stag_deadline = min(deadline - 1.05, time.time() + 0.85)
            for mi, mode in enumerate(modes):
                if time_left() < 1.55 or time.time() > stag_deadline:
                    break
                shrink = 0.004 if mi < 3 else 0.012
                target = best_side * (1.0 - shrink)
                if target <= 1e-9:
                    continue
                got = staggered_repack(n, rng, target_side=target, mode=mode,
                                       maxiter=(100 if n <= 320 else 72))
                if got is not None:
                    accept(got[0])
        except Exception:
            pass

    if time_left() > 1.55:
        try:
            def_deadline = min(deadline - 0.90, time.time() + 0.65)
            for mode in range(5):
                if time_left() < 1.30 or time.time() > def_deadline:
                    break
                target = best_side * (0.998 if mode < 3 else 0.990)
                got = deflate_repack(n, rng, target_side=target,
                                     mode=mode,
                                     maxiter=(105 if n <= 500 else 76))
                if got is not None:
                    accept(got[0])
        except Exception:
            pass

    if time_left() > 1.35 and n >= 6:
        try:
            f_deadline = min(deadline - 0.85, time.time() + 0.38)
            fc = five_block_candidates(n, rng, f_deadline, max_candidates=18)
            for S, m1, m2, m3, m4, m5, x, y in fc[:12]:
                if time_left() < 1.05 or time.time() > f_deadline + 0.12:
                    break
                arr = build_five_block(n, m1, m2, m3, m4, m5, x, y, S)
                if arr is None:
                    continue
                if time_left() > 0.95:
                    try:
                        rot = best_global_rotation(arr, coarse=24, fine=8)
                        if layout_side(rot) < layout_side(arr):
                            arr = rot
                    except Exception:
                        pass
                accept(arr)
        except Exception:
            pass

    blocks = []
    if time_left() > 1.30:
        try:
            blocks = collect_blocks(n, layouts)
        except Exception:
            blocks = []

    if blocks and time_left() > 1.25:
        try:
            local_deadline = min(deadline - 0.70, time.time() + 0.62)
            deltas = [0.0, 0.003, 0.008, 0.015, 0.025, 0.040]
            for delta in deltas:
                if time_left() < 1.00 or time.time() > local_deadline:
                    break
                S = max(math.sqrt(n) * 1.0001,
                        best_side * (1.0 + delta))
                if S <= 1e-9:
                    continue
                got = guillotine_pack(
                    n, S, blocks, rng, local_deadline,
                    restarts=(5 if n <= 650 else 3)
                )
                if got is not None:
                    accept(got[0])
        except Exception:
            pass

    if n <= 420 and time_left() > 0.95:
        try:
            dl = min(deadline - 0.55,
                     time.time() + max(0.75, time_left() * 0.50))
            best_layout, best_side = angle_space_search(
                n, best_layout, best_side, rng, dl
            )
        except Exception:
            pass

    if time_left() > 0.80:
        try:
            comp = compress_layout(best_layout, best_side, n, rng,
                                   min(deadline - 0.48,
                                       time.time() + 0.48),
                                   trials=6)
            if comp is not None:
                accept(comp[0])
        except Exception:
            pass

    if time_left() > 0.45:
        try:
            best_layout, best_side = local_search(
                n, best_layout, best_side, rng, deadline - 0.38
            )
        except Exception:
            pass

    try:
        if time_left() > 0.28:
            rot = best_global_rotation(best_layout, coarse=132, fine=44)
            if layout_side(rot) < best_side - 1e-12:
                res = certify_candidate(n, rot)
                if res is not None and res[1] < best_side - 1e-12:
                    best_layout, best_side = res[0], res[1]
    except Exception:
        pass

    final = center_layout(np.asarray(best_layout, dtype=float))
    res = certify_candidate(n, final)
    if res is None:
        res = certify_candidate(n, best_layout)
    if res is None:
        final = center_layout(grid_layout(n))
    else:
        final = center_layout(res[0])

    write_output(n, final)


if __name__ == "__main__":
    main()
