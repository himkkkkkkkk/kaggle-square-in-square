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

TIME_LIMIT = 7.75
START_TIME = time.time()

CHECK_RADIUS = 2.05
OPT_RADIUS = 2.8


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


def neighbor_pairs(layout, radius=OPT_RADIUS, max_pairs=80000):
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
    a = np.asarray(layout, dtype=float)
    if len(a) <= 1 or len(first) == 0:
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
    if all_pairs is None:
        all_pairs = (n <= 320)
    if all_pairs:
        first, second = np.triu_indices(n, 1)
    else:
        first, second = neighbor_pairs(a, radius=CHECK_RADIUS, max_pairs=80000)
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
    try:
        res = linprog(c_obj, A_ub=A, b_ub=b, bounds=bounds_list, method="highs")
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
        if time_left() < 0.05:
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
        out = wrap_angles(center_layout(np.asarray(res.x, dtype=float).reshape(n, 3)))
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
                     -math.pi / 4.0, math.pi / 4.0],
                    size=k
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
        try:
            cand = pbd_repair(b, target, n, f, s2, rng, iters=145)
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
                        cand2 = pbd_repair(best_layout, target, n, f2, s3,
                                           rng, iters=105)
                        if cand2 is not None and cand2[1] < best_side - 1e-12:
                            best_layout = center_layout(wrap_angles(cand2[0]))
                            best_side = float(cand2[1])
    return best_layout, best_side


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


def deflate_repack(n, rng, target_side=None, mode=None, maxiter=80):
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
        first, second = neighbor_pairs(arr, radius=4.6, max_pairs=60000)
    if len(first) == 0:
        return None
    out, sd, ov = direct_relax(arr, n, first, second, penalty=190.0,
                               maxiter=max(60, int(maxiter)))
    if out is None or not np.all(np.isfinite(out)):
        return None
    best = None
    if ov <= 1e-7 and is_overlap_free(out):
        best = (center_layout(wrap_angles(out)), float(layout_side(out)))
        if target_side is not None and best[1] <= float(target_side) + 1e-9:
            return best
    if n <= 650 and time_left() > 0.25:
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
    f2, s2 = neighbor_pairs(out, radius=OPT_RADIUS, max_pairs=60000)
    if len(f2):
        for goal in sorted(set(goals)):
            if time_left() < 0.35:
                break
            if best is not None and best[1] <= goal + 1e-9:
                continue
            cand = pbd_repair(out, goal, n, f2, s2, rng,
                              iters=min(120, max(45, int(maxiter))))
            if cand is not None and is_overlap_free(cand[0]):
                if best is None or cand[1] < best[1] - 1e-12:
                    best = (center_layout(wrap_angles(cand[0])),
                            float(cand[1]))
    return best


def hybrid_local_search(n, layout, side, rng, deadline):
    best = center_layout(np.asarray(layout, dtype=float)).copy()
    best_side = float(side)
    cur = best.copy()
    cur_side = best_side
    first, second = neighbor_pairs(cur, radius=OPT_RADIUS, max_pairs=70000)
    delta = 0.006
    fails = 0
    it = 0
    while time_left() > 0.55 and time.time() < deadline and it < 90:
        it += 1
        target = best_side * (1.0 - delta)
        if target <= 1e-9:
            break
        move = int(rng.integers(0, 8))
        cand = None
        try:
            if move == 0:
                b = perturb_layout(cur, rng, 0.005, 0.012)
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                if len(f) == 0 and n > 1:
                    f, s2 = first, second
                out = pbd_repair(b, target, n, f, s2, rng, iters=135)
                cand = None if out is None else out[0]
            elif move == 1:
                b = cur.copy()
                b[:, :2] += rng.normal(0.0, 0.012, (n, 2))
                b[:, 2] += rng.normal(0.0, 0.020, n)
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                if len(f) == 0 and n > 1:
                    f, s2 = first, second
                out, sd, ov = direct_relax(b, n, f, s2,
                                           penalty=120.0, maxiter=100)
                if ov <= 1e-7:
                    cand = out
            elif move == 2:
                res = compress_layout(cur, cur_side, n, rng,
                                      min(deadline, time.time() + 0.45),
                                      trials=1)
                if res is not None:
                    cand = res[0]
            elif move == 3:
                b = cur.copy()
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
                out = pbd_repair(b, target, n, f, s2, rng, iters=125)
                cand = None if out is None else out[0]
            elif move == 4:
                b = cur.copy()
                k = max(1, min(n, int(0.15 * n) + 1))
                idx = rng.choice(n, size=k, replace=False)
                b[idx, 2] += rng.normal(0.0, 0.10, k)
                b[:, :2] += rng.normal(0.0, 0.008, (n, 2))
                b = center_layout(wrap_angles(b))
                if n <= 650:
                    res = lp_compact(b, n, rng,
                                     randomize=(0.30 if rng.random() < 0.4 else 0.0),
                                     max_outer=1)
                    if res is not None and is_overlap_free(res[0]):
                        cand = res[0]
            elif move == 5:
                got = deflate_repack(n, rng, target_side=target,
                                     mode=int(rng.integers(0, 5)),
                                     maxiter=75)
                if got is not None:
                    cand = got[0]
            elif move == 6:
                b = cur.copy()
                y = b[:, 1]
                q = float(rng.uniform(0.18, 0.42))
                if rng.random() < 0.5:
                    mask = y >= np.quantile(y, 1.0 - q)
                else:
                    mask = y <= np.quantile(y, q)
                if np.count_nonzero(mask) < 1:
                    mask = np.ones(n, dtype=bool)
                dx = float(rng.normal(0.0, 0.07))
                b[mask, 0] += dx
                b[mask, 2] += rng.normal(0.0, 0.012, np.count_nonzero(mask))
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=130)
                cand = None if out is None else out[0]
            else:
                b = cur.copy()
                cx, cy = np.median(b[:, 0]), np.median(b[:, 1])
                qx = -1.0 if rng.random() < 0.5 else 1.0
                qy = -1.0 if rng.random() < 0.5 else 1.0
                mask = ((b[:, 0] - cx) * qx >= 0.0) & ((b[:, 1] - cy) * qy >= 0.0)
                if np.count_nonzero(mask) < 2:
                    mask = np.ones(n, dtype=bool)
                piv = b[mask, :2].mean(axis=0)
                ang = float(rng.normal(0.0, 0.05))
                c, s = math.cos(ang), math.sin(ang)
                rel = b[mask, :2] - piv
                b[mask, 0] = c * rel[:, 0] - s * rel[:, 1] + piv[0]
                b[mask, 1] = s * rel[:, 0] + c * rel[:, 1] + piv[1]
                b[mask, 2] += ang
                b = center_layout(wrap_angles(b))
                f, s2 = neighbor_pairs(b, radius=OPT_RADIUS + 0.6,
                                       max_pairs=70000)
                out = pbd_repair(b, target, n, f, s2, rng, iters=130)
                cand = None if out is None else out[0]
        except Exception:
            cand = None

        if cand is not None and is_overlap_free(cand):
            res = certify_candidate(n, cand)
            if res is not None:
                sd = res[1]
                if sd < best_side - 1e-12:
                    best, best_side = res[0], sd
                    cur = best.copy()
                    cur_side = best_side
                    first, second = neighbor_pairs(cur, radius=OPT_RADIUS,
                                                   max_pairs=70000)
                    fails = 0
                    delta = min(0.060, delta * 1.5)
                    continue
                if sd < cur_side - 1e-12 and sd <= best_side * 1.020:
                    cur = center_layout(res[0])
                    cur_side = float(sd)
                    first, second = neighbor_pairs(cur, radius=OPT_RADIUS,
                                                   max_pairs=70000)
                    fails = max(0, fails - 1)
                else:
                    fails += 1
            else:
                fails += 1
        else:
            fails += 1

        delta *= 0.82
        if delta < 2e-5:
            delta = 0.006
        if fails > 18:
            cur = best.copy()
            cur_side = best_side
            first, second = neighbor_pairs(cur, radius=OPT_RADIUS,
                                           max_pairs=70000)
            fails = 0
            delta = 0.006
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
        write_output(n, best_layout if len(best_layout) == n else grid_layout(n))
        return

    root = math.isqrt(n)
    if root * root == n:
        g = center_layout(grid_layout(n))
        res = certify_candidate(n, g)
        if res is not None and (not np.isfinite(best_side) or
                                res[1] <= best_side + 1e-12):
            best_layout, best_side = res[0], res[1]
        write_output(n, best_layout)
        return

    deadline = START_TIME + TIME_LIMIT - 0.75

    def accept(cand):
        nonlocal best_layout, best_side
        res = certify_candidate(n, cand)
        if res is not None and res[1] < best_side - 1e-12:
            best_layout, best_side = res[0], res[1]
            return True
        return False

    if time_left() > 1.1:
        try:
            rot = best_global_rotation(best_layout, coarse=72, fine=24)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
        except Exception:
            pass

    if n <= 700 and time_left() > 1.2:
        try:
            res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if res is not None and is_overlap_free(res[0]):
                accept(res[0])
        except Exception:
            pass

    if n > 1 and time_left() > 1.55 and time.time() < deadline - 1.00:
        try:
            budget = min(1.25, max(0.40, time_left() - 1.15))
            shrink_deadline = min(deadline - 0.95, time.time() + budget)
            if n <= 90:
                shrink_trials = 12
            elif n <= 260:
                shrink_trials = 8
            elif n <= 600:
                shrink_trials = 5
            else:
                shrink_trials = 3
            shrunk = compress_layout(best_layout, best_side, n, rng,
                                     shrink_deadline, trials=shrink_trials)
            if shrunk is not None and shrunk[1] < best_side - 1e-12:
                accept(shrunk[0])
        except Exception:
            pass

    near_square = min(n - root * root, (root + 1) * (root + 1) - n) <= 8

    if near_square and n >= 4 and n <= 900 and time_left() > 1.8:
        try:
            base_R = math.isqrt(n)
            modes = [(0, 0), (3, 0), (1, 1), (2, 0), (4, -1), (5, 1)]
            for mi, (mode, roff) in enumerate(modes):
                if time_left() < 1.30 or time.time() > deadline - 0.90:
                    break
                seed = staggered_seed(n, mode, rng, R=base_R + roff)
                if seed is None:
                    continue
                target = best_side * (1.0 - (0.006 if mi < 3 else 0.015))
                improved = False
                if n <= 650 and time_left() > 0.75:
                    res = lp_compact(seed, n, rng,
                                     randomize=(0.25 if mi % 2 else 0.0),
                                     max_outer=1)
                    if res is not None and is_overlap_free(res[0]):
                        improved = accept(res[0])
                if not improved and n > 500 and time_left() > 0.75:
                    f, s2 = neighbor_pairs(seed, radius=OPT_RADIUS + 0.6,
                                           max_pairs=60000)
                    if len(f):
                        cand = pbd_repair(seed, target, n, f, s2, rng,
                                          iters=90)
                        if cand is not None and is_overlap_free(cand[0]):
                            accept(cand[0])
        except Exception:
            pass

    if n >= 5 and time_left() > 1.1 and time.time() < deadline - 0.70:
        try:
            start_mode = int(rng.integers(0, 5))
            k_try = 3 if n < 400 else 2
            for j in range(k_try):
                if time_left() < 0.95 or time.time() > deadline - 0.50:
                    break
                mode = (start_mode + j) % 5
                target = best_side * (0.996 if j == 0 else 0.985)
                got = deflate_repack(n, rng, target_side=target, mode=mode,
                                     maxiter=85 if n <= 500 else 60)
                if got is not None:
                    accept(got[0])
        except Exception:
            pass

    if n <= 250:
        max_iter = 140
    elif n <= 400:
        max_iter = 70
    elif n <= 650:
        max_iter = 35
    else:
        max_iter = 14

    iter_count = 0
    while (time_left() > 0.85 and time.time() < deadline - 0.55 and
           iter_count < max_iter):
        iter_count += 1

        if rng.random() < 0.40:
            m = math.isqrt(n - 1) + 1
            spacing = 1.60
            cells = [(r, c) for r in range(m) for c in range(m)]
            rng.shuffle(cells)
            chosen = cells[:n]
            seed = np.zeros((n, 3), dtype=float)
            for i, (r, c) in enumerate(chosen):
                seed[i, 0] = c * spacing
                seed[i, 1] = r * spacing
                if rng.random() < 0.55:
                    seed[i, 2] = rng.choice(
                        [0.0, math.pi / 4.0, -math.pi / 4.0,
                         math.pi / 2.0, -math.pi / 2.0]
                    )
                else:
                    seed[i, 2] = rng.uniform(-math.pi / 4.0, math.pi / 4.0)
            seed = center_layout(wrap_angles(seed))
        else:
            seed = best_layout.copy()
            k = int(rng.integers(1, min(n, 14) + 1))
            idx = rng.choice(n, size=k, replace=False)
            for i in idx:
                if rng.random() < 0.65:
                    seed[i, 2] += rng.normal(0.0, 0.18)
                else:
                    seed[i, 2] = rng.choice(
                        [0.0, math.pi / 4.0, -math.pi / 4.0,
                         math.pi / 2.0, -math.pi / 2.0]
                    ) + rng.normal(0.0, 0.06)
            if rng.random() < 0.35:
                seed[:, :2] += rng.normal(0.0, 0.020, (n, 2))
            seed = center_layout(wrap_angles(seed))

        if n <= 700:
            randomize = 0.55 if rng.random() < 0.55 else 0.0
            max_outer = 2 if n <= 320 else 1
            res = lp_compact(seed, n, rng, randomize=randomize,
                             max_outer=max_outer)
            if res is not None and is_overlap_free(res[0]):
                accept(res[0])

        if iter_count % 8 == 0 and time_left() > 0.90 and n <= 650:
            res = lp_compact(best_layout, n, rng, randomize=0.0, max_outer=2)
            if res is not None and is_overlap_free(res[0]):
                accept(res[0])

    if time_left() > 0.75 and time.time() < deadline - 0.35:
        try:
            best_layout, best_side = hybrid_local_search(
                n, best_layout, best_side, rng, deadline - 0.30
            )
        except Exception:
            pass

    try:
        if time_left() > 0.35:
            rot = best_global_rotation(best_layout, coarse=120, fine=40)
            if layout_side(rot) < best_side - 1e-12:
                accept(rot)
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
